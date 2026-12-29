"""The raw results of a run in one file, ``output_raw/rolls.arrows``: the solves add to it, the output stage reads it.

Every solve (roll) puts its tables into a :class:`RollBlock` (:meth:`RollStore.begin`): the variables, the realized
parameter and set slices, the reports.  :meth:`RollStore.finish` ends the block.  The results of the rolls are never all
in memory, nor are those of one large solve: a table goes to the file in batches of at most :data:`BATCH_VALUES` values.

**The file** is a sequence of parts.  Each has a header (:data:`_HEAD`) with its lengths and a checksum, a few facts in
JSON (the id of the run, the solve, the number of the block) and its data, one Arrow stream (zstd).  The parts of a block
follow each other, and the last one, without data, says how many they are.  So the reader knows a file that was cut off,
damaged, or lost a solve.  After a crash all complete blocks can be read.  The file is closed after each write, so no
handle is open between the solves (Windows).  The order of the blocks is the order of the solves.

**The data of the tables** have the columns ``kind, name, axis, keys, labels, values``, the same for every table:

* ``LEVEL``: a level of a row axis: *name*, the text of its rows in *labels*, their type in *keys*.  Tables of a block
  with the same rows share the axis.
* ``TABLE``: a table over the rows of *axis*, the names of its column levels in *keys*, its form (and the types of its
  column levels) in *labels*.  Its ``COLUMN`` rows follow it.  A large table has several, each with some of the columns.
* ``COLUMN``: a column: its key, one text per column level, in *keys*, its cells in *values*.

A set is a table without columns: its rows are the set.  No name is ever parsed from text.  A **report** is a long polars
table with its own columns: it is a part of its own, with its own Arrow schema.

**Per-roll files to look at** (``--csv-dump``): :meth:`RollStore.finish` also writes each table of the block to
``output_raw/<table>__<roll>.parquet`` and the solve to ``_solve_order.txt``.  They are made from the block as it is in
the file, so they show what the results are made of.
"""
from __future__ import annotations

import io
import json
import struct
import uuid
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from itertools import islice
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

from flextool._atomic_write import retry_sharing
from flextool.lean_parquet import write_result_table
from flextool.process_outputs._solve_tables import Cells, SolveTable
from flextool.result_table import TOTAL, ResultTable

STORE_FILE = "rolls.arrows"
ORDER_FILE = "_solve_order.txt"
#: What to do to see the raw results of a run: the end of the messages about the file.
HOW_TO_LOOK_INSIDE = "To look at the results of single solves, repeat the run with --csv-dump (GUI: Debug: Full)."

#: Write the per-roll files in every run, not only with ``--csv-dump``.  For the tests that read them.
FILES_IN_EVERY_RUN = False

#: The runs whose stores this process made.
_RUNS: set[str] = set()

#: The most values (of 8 bytes) of one part of the file, unless a single column has more.
BATCH_VALUES = 4_000_000

#: The header of a part: the mark of the file with its version, the kind of the part, the lengths of its facts and of
#: its data, and the checksum (crc32) of all of these and of the facts and the data.
_HEAD = struct.Struct("<4sBIQI")
_MARK = b"FTR1"
TABLES, REPORT, END = range(3)

LEVEL, TABLE, COLUMN = range(3)
#: The forms of a table.  A variable's column that a solve lacks is 0 there, a parameter's is empty.
VARIABLE, FRAME, SERIES, SET = "variable", "frame", "series", "set"
#: Suffix of a form: the columns are a MultiIndex, also with one level.
_MULTI = "+"
#: The type of names of which there are none.
_NO_TYPE = "none"
_SET_MARKER = "__set_marker__"

_TEXTS = pa.list_(pa.string())
_SCHEMA = pa.schema([("kind", pa.int8()), ("name", pa.string()), ("axis", pa.int32()), ("keys", _TEXTS),
                     ("labels", _TEXTS), ("values", pa.list_(pa.float64()))])
_NAMES, _VALUES = [0, 1, 2, 3, 4], [5]


class RollStoreError(RuntimeError):
    """The file of a run's raw results cannot be written or read as the results of one run."""


# ---------------------------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------------------------


def _as_text(values: Sequence, where: str) -> tuple[list, str]:
    """*values* as text (None for an empty one) and their type: ``str``, ``int`` or, without any, ``none``."""
    if values and {type(v) for v in values} == {str}:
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
    return out, kinds.pop() if kinds else _NO_TYPE


class RollBlock:
    """The results of the solve *solve*, the *position*-th of its run that has results (0: reports beside the results).
    Made by :meth:`RollStore.begin`; the tables go to the file as they come, :meth:`RollStore.finish` ends it."""

    def __init__(self, store: "RollStore", solve: str, position: int) -> None:
        self.solve = solve
        self.position = position
        self.names: list[str] = []
        self.number = 0                     # among the blocks of the file, from 1; 0 before the first part
        self.start = 0                      # where the block begins in the file
        self.parts = 0
        self._store = store
        self._axes: dict[tuple, int] = {}
        self._clear()

    def _clear(self) -> None:
        self._rows: list[tuple] = []        # (kind, name, axis, keys, labels) ...
        self._counts: list[int] = []        # ... and their number of values
        self._values: list[np.ndarray] = []
        self._held = 0

    def _row(self, kind: int, name: "str | None", axis: int, keys: "list | None" = None,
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
        return self._add_axis(levels)

    def _add_axis(self, levels: list[tuple]) -> int:
        """The number of the row axis with *levels* ``(name, type, texts)``, new or known."""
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

    def _table(self, name: str, frame: pd.DataFrame, form: str) -> None:
        self._new(name)
        columns = frame.columns
        if not columns.is_unique:
            twice = list(columns[columns.duplicated()].unique()[:3])
            raise ValueError(f"solve {self.solve}: the table {name!r} has the columns {twice} more than once")
        by_level = [_as_text(columns.get_level_values(i).tolist(), f"{name}, columns") for i in range(columns.nlevels)]
        self._cells(name, form + (_MULTI if isinstance(columns, pd.MultiIndex) else ""), self._axis(frame.index, name),
                    list(columns.names), [kind for _, kind in by_level], list(zip(*(texts for texts, _ in by_level))),
                    frame.to_numpy(dtype=float).T)

    def parameter(self, table: SolveTable, cells: Cells) -> None:
        """The realized part *cells* of the parameter *table*: empty in the solves that lack one of its columns."""
        self._placed(table.name, FRAME if table.columns else SERIES, ["solve", *(name for _, name in table.rows)],
                     [name for _, name in table.columns] or [None], cells)

    def variable_cells(self, name: str, row_names: Sequence[str], column_names: Sequence[str], cells: Cells) -> None:
        """The realized part *cells* of a variable or dual, as :meth:`variable` without a pandas frame; *row_names* with
        the solve first."""
        self._placed(name, VARIABLE, row_names, column_names, cells)

    def _placed(self, name: str, form: str, row_names: Sequence[str], column_names: Sequence[str], cells: Cells) -> None:
        self._new(name)
        height = cells.values.shape[1]
        kind = "str" if height else _NO_TYPE
        axis = self._add_axis([(level, kind, tuple(texts))
                               for level, texts in zip(row_names, [[self.solve] * height, *cells.rows], strict=True)])
        self._cells(name, form + (_MULTI if len(column_names) > 1 else ""), axis, list(column_names),
                    cells.kinds if cells.keys else [_NO_TYPE] * len(column_names), cells.keys, cells.values)

    def set(self, name: str, members: pl.DataFrame) -> None:
        """The realized *members* of a set, a text column per level."""
        self._new(name)
        kind = "str" if members.height else _NO_TYPE
        axis = self._add_axis([("solve", kind, (self.solve,) * members.height),
                               *((column.name, kind, tuple(column.to_list())) for column in members.iter_columns())])
        self._row(TABLE, name, axis, [], [SET])

    def _cells(self, name: str, form: str, axis: int, levels: list, kinds: list[str], keys: list, cells: np.ndarray) -> None:
        """The table *name* with the columns *keys* and their *cells* ``[column, row]``."""
        labels, height, first = [form, *kinds], cells.shape[1], 0
        while True:
            # As many columns as the part has room for, at least one.
            last = min(len(keys), first + max(1, (BATCH_VALUES - self._held) // max(1, height)))
            self._row(TABLE, name, axis, levels, labels)
            for key in keys[first:last]:
                self._row(COLUMN, None, axis, list(key), None, height)
            if height and last > first:
                # A copy of the cells, unless they are next to each other in the frame.
                self._values.append(cells[first:last].ravel())
                self._held += height * (last - first)
            if self._held >= BATCH_VALUES:
                self._flush()
            first = last
            if first >= len(keys):
                return

    def report(self, name: str, frame: pl.DataFrame) -> None:
        """A long table with its own columns, read back solve by solve."""
        self._new(name)
        self._flush()
        data = io.BytesIO()
        frame.with_columns(pl.col(pl.Enum, pl.Categorical, pl.Null).cast(pl.String)).write_ipc_stream(
            data, compression="zstd")
        self._store._add(self, REPORT, data.getvalue(), name=name)

    def _flush(self) -> None:
        """The tables held so far as one part of the file."""
        if not self._rows:
            return
        offsets = pa.array(np.concatenate([[0], np.cumsum(self._counts)]).astype(np.int32))
        cells = self._values[0] if len(self._values) == 1 else np.concatenate(self._values or [np.zeros(0)])
        batch = pa.record_batch(
            [*(pa.array(c, f.type) for c, f in zip(zip(*self._rows), _SCHEMA)),
             pa.ListArray.from_arrays(offsets, pa.array(cells))], schema=_SCHEMA)
        self._clear()
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, _SCHEMA, options=pa.ipc.IpcWriteOptions(compression="zstd")) as writer:
            writer.write_batch(batch)
        self._store._add(self, TABLES, sink.getvalue())


class RollStore:
    """Writes the raw results of a run to *folder* (``output_raw/``), one block per solve; with *files* also the
    per-roll files (module docstring).  ``run`` and ``blocks``, the id of the run and the number of its blocks so far,
    tell the reader what the file must hold (``StoredRolls(folder, written_by=store)``)."""

    def __init__(self, folder: "Path | str", *, files: bool = False) -> None:
        self.folder = Path(folder)
        self.path = self.folder / STORE_FILE
        self.run = uuid.uuid4().hex
        _RUNS.add(self.run)
        self.files = files or FILES_IN_EVERY_RUN
        self.blocks = 0
        #: Whether the solves write their parameters and sets: the output stage reads them in a run of several solves only (a
        #: single solve has them in memory).
        self.wants_slices = True
        self._positions = 0
        self._size = 0
        self._open: "RollBlock | None" = None
        self._waiting = b""

    def begin(self, solve: str, *, results: bool = True) -> RollBlock:
        """The block for *solve*, the next solve of the run that writes results; without *results* for reports beside
        them."""
        self._positions += results
        return RollBlock(self, solve, self._positions if results else 0)

    def finish(self, block: RollBlock) -> None:
        """End *block*: from here on the reader finds it.  A block of reports without a report leaves nothing."""
        if not block.names and not block.position:
            return
        block._flush()
        self._add(block, END, b"", parts=block.parts)
        self._write(b"")
        self._open = None
        if self.files:
            self._write_files(block)

    def _add(self, block: RollBlock, kind: int, data: "bytes | pa.Buffer", **facts) -> None:
        if self._open is None:
            self._open = block
            self.blocks += 1
            block.number, block.start = self.blocks, self._size + len(self._waiting)
        elif self._open is not block:
            raise RollStoreError(f"the results of solve {block.solve!r} would go between those of {self._open.solve!r}")
        block.parts += 1
        facts = json.dumps({"run": self.run, "solve": block.solve, "number": block.number, **facts}).encode()
        crc = zlib.crc32(data, zlib.crc32(facts, zlib.crc32(_HEAD.pack(_MARK, kind, len(facts), len(data), 0))))
        self._waiting += _HEAD.pack(_MARK, kind, len(facts), len(data), crc) + facts
        # Small parts wait for each other, so that a small roll is one write.
        if len(self._waiting) + len(data) < 1_000_000:
            self._waiting += bytes(data)
        else:
            self._write(data)

    def _write(self, data: "bytes | pa.Buffer") -> None:
        """Write what waits, and *data*.  A write that fails raises; the blocks before it stay readable."""
        self.folder.mkdir(parents=True, exist_ok=True)
        tried = False

        def write() -> None:
            nonlocal tried
            size = self.path.stat().st_size if self.path.exists() else 0
            if size != self._size and not (tried and size > self._size):
                raise RollStoreError(
                    f"{self.path} was changed or deleted while this run writes its results to it: only one run at a time "
                    "can use a work folder.  Run again in a folder of its own.")
            tried = True
            with self.path.open("ab") as file:
                file.truncate(self._size)           # what a try before this one left
                file.write(self._waiting)
                file.write(data)

        retry_sharing(write)
        self._size += len(self._waiting) + len(data)
        self._waiting = b""

    def _write_files(self, block: RollBlock) -> None:
        rolls = StoredRolls._of_block(self.path, block.number, block.start, self._size)
        for name in block.names:
            path = self.folder / f"{name}__{block.solve}.parquet"
            for report in rolls.reports(name):
                report.write_parquet(path)
            table = rolls.table(name, empty_cells=True)
            if table is None:
                continue
            if table.is_set:
                numbers = pl.Series(range(table.rows.height), dtype=pl.Float64)
                table = replace(ResultTable.total(table.rows, numbers), columns=pl.DataFrame({TOTAL: [_SET_MARKER]}))
            elif table.is_total:
                table = replace(table, columns=pl.DataFrame({TOTAL: ["value"]}))
            write_result_table(table, path)
        if not block.position:
            return
        order = self.folder / ORDER_FILE
        solves = order.read_text(encoding="utf-8").splitlines() if order.exists() else []
        if block.solve not in solves:
            with order.open("a", encoding="utf-8") as file:
                file.write(f"{block.solve}\n")


# ---------------------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------------------


def _open(path: Path) -> BinaryIO:
    return retry_sharing(lambda: path.open("rb"))


def _parts(file: BinaryIO, path: Path, end: int) -> Iterator[tuple[int, dict, bytes, tuple[int, int]]]:
    """``(kind, facts, data, (place, length) of the data)`` of each part of the open *file* up to *end*, checked."""
    whole = 0                       # the number of complete blocks

    def damaged(what: str) -> RollStoreError:
        return RollStoreError(f"{path}: {what}.  Complete blocks before it: {whole}.  {HOW_TO_LOOK_INSIDE}")

    while (place := file.tell()) < end:
        head = file.read(_HEAD.size)
        if len(head) == _HEAD.size:
            mark, kind, n_facts, n_data, crc = _HEAD.unpack(head)
            if mark != _MARK:
                raise damaged(f"block {whole + 1} is damaged, or the file is of another FlexTool version")
        if len(head) < _HEAD.size or place + _HEAD.size + n_facts + n_data > end:
            raise damaged(f"block {whole + 1} is not complete (the run was stopped while it wrote it)")
        facts, data = file.read(n_facts), file.read(n_data)
        if zlib.crc32(data, zlib.crc32(facts, zlib.crc32(_HEAD.pack(mark, kind, n_facts, n_data, 0)))) != crc:
            raise damaged(f"block {whole + 1} is damaged (its checksum does not fit)")
        yield kind, json.loads(facts), data, (file.tell() - n_data, n_data)
        whole += kind == END


def holds_results_of_this_process(folder: "Path | str") -> bool:
    """Whether the file of raw results in *folder* (``output_raw/``) was begun by a :class:`RollStore` of this process: not by
    an earlier run, nor by another one that took over the folder."""
    path = Path(folder) / STORE_FILE
    try:
        with _open(path) as file:
            return any(facts["run"] in _RUNS for _, facts, _, _ in islice(_parts(file, path, path.stat().st_size), 1))
    except (OSError, RollStoreError):
        return False


def _batch(data: bytes, fields: list[int]) -> pa.RecordBatch:
    with pa.ipc.open_stream(pa.BufferReader(data), options=pa.ipc.IpcReadOptions(included_fields=fields)) as reader:
        return reader.read_next_batch()


@dataclass
class _Part:
    """The part of a table that one solve wrote."""

    block: int
    axis: list                                      # [(level name, type, the text of the rows)]
    form: str
    levels: list                                    # the names of the column levels
    types: list                                     # their types
    pieces: list = field(default_factory=list)      # [(place of the data in the file, its first COLUMN row, keys)]

    @property
    def height(self) -> int:
        return len(self.axis[0][2]) if self.axis else 0

    @property
    def width(self) -> int:
        return sum(len(keys) for _, _, keys in self.pieces)


class StoredRolls:
    """The raw results of the run in *folder* (``output_raw/``): empty without a file.  With *written_by*, the
    :class:`RollStore` of the run, a file that does not hold all blocks of this run is an error.

    ``solves``: the solves with results, in run order.  A table of a solve that was written twice is the later one.
    :meth:`table` gives a table over all solves, :meth:`reports` the report of each solve.  The names, rows and reports
    are read at once, the values (into frames of the final size, one part of the file at a time) when the first table is
    asked for; a table is handed out once, so that its memory is free when its reader drops it."""

    def __init__(self, folder: "Path | str", *, written_by: "RollStore | None" = None) -> None:
        self.path = Path(folder) / STORE_FILE
        self._read_names(1, 0, self.path.stat().st_size if self.path.exists() else 0)
        if written_by is not None and (self._run, self._blocks) != (written_by.run if written_by.blocks else None,
                                                                    written_by.blocks):
            raise RollStoreError(
                f"{self.path} does not hold the results of this run ({self._blocks} blocks, {written_by.blocks} were "
                "written): only one run at a time can use a work folder.  Run again in a folder of its own.")

    @classmethod
    def _of_block(cls, path: Path, number: int, start: int, end: int) -> "StoredRolls":
        """The results of the block *number*, between *start* and *end*."""
        rolls = cls.__new__(cls)
        rolls.path = path
        rolls._read_names(number, start, end)
        return rolls

    # -- names and rows --------------------------------------------------------------------------------

    def _read_names(self, first: int, start: int, end: int) -> None:
        self.solves: list[str] = []
        self._tables: dict[str, dict[str, _Part]] = {}              # {table: {solve: its part}}
        self._reports: dict[str, dict[str, pl.DataFrame]] = {}
        self._matrices: "dict[str, np.ndarray] | None" = None
        self._known: dict[tuple[str, int], tuple[pa.Array, list]] = {}
        self._rows: dict[tuple, pl.DataFrame] = {}
        self._run: "str | None" = None
        self._blocks = 0
        if end == start:
            return
        current = None                                              # the number of the open block
        with _open(self.path) as file:
            file.seek(start)
            for kind, facts, data, place in _parts(file, self.path, end):
                number, solve = facts["number"], facts["solve"]
                if current is None:
                    if self._run not in (None, facts["run"]):
                        raise RollStoreError(f"{self.path} holds the results of two runs: only one run at a time can use "
                                             "a work folder.  Run again, each in a folder of its own.")
                    if number != first + self._blocks:
                        raise RollStoreError(f"{self.path}: block {first + self._blocks} is missing (after it comes "
                                             f"{number}, solve {solve!r})")
                    self._run, current, parts, axes = facts["run"], number, 0, {}
                    if solve not in self.solves:
                        self.solves.append(solve)
                if (facts["run"], number) != (self._run, current):
                    raise RollStoreError(f"{self.path}: block {current} has no end")
                parts += 1
                if kind == TABLES:
                    self._read_tables(number, solve, _batch(data, _NAMES), place, axes)
                elif kind == REPORT:
                    self._reports.setdefault(facts["name"], {})[solve] = pl.read_ipc_stream(data)
                else:
                    if parts != facts["parts"] + 1:
                        raise RollStoreError(f"{self.path}: block {current} lacks a part of its results")
                    self._blocks, current = self._blocks + 1, None
        if current is not None:
            raise RollStoreError(f"{self.path}: block {current} is not complete (the run was stopped while it wrote it).  "
                                 f"Complete blocks before it: {self._blocks}.  {HOW_TO_LOOK_INSIDE}")

    def _read_tables(self, number: int, solve: str, batch: pa.RecordBatch, place: tuple[int, int], axes: dict) -> None:
        kinds, names, axis_of = (batch.column(i).to_numpy(zero_copy_only=False) for i in (0, 1, 2))
        keys, labels = batch.column(3), batch.column(4)
        ends = np.append(np.flatnonzero(kinds != COLUMN), len(kinds))
        for start, end in zip(ends[:-1].tolist(), ends[1:].tolist()):
            name, axis = names[start], int(axis_of[start])
            if kinds[start] == LEVEL:
                axes.setdefault(axis, []).append((name, keys[start].as_py()[0], labels[start].as_py()))
                continue
            parts = self._tables.setdefault(name, {})
            if solve not in parts or parts[solve].block != number:
                form, *types = labels[start].as_py()
                parts[solve] = _Part(number, axes[axis], form, keys[start].as_py(), types)
            pieces = parts[solve].pieces
            if end > start + 1:
                pieces.append((place, start + 1, self._keys(name, len(pieces), keys.slice(start + 1, end - start - 1))))

    def _keys(self, name: str, piece: int, keys: pa.Array) -> list:
        """*keys* as tuples; the same list as in the solve before when they are the same."""
        known = self._known.get((name, piece))
        if known is None or not known[0].equals(keys):
            texts = keys.to_pylist()
            known = self._known[name, piece] = (pa.array(texts, _TEXTS), [tuple(k) for k in texts])
        return known[1]

    def solves_with(self, name: str) -> list[str]:
        """The solves that have the table or report *name*."""
        parts = self._tables.get(name) or self._reports.get(name) or {}
        return [s for s in self.solves if s in parts]

    # -- values ----------------------------------------------------------------------------------------

    def _kept_parts(self, name: str) -> list[_Part]:
        """The parts of a table in solve order.  Those of a parameter or set without a row do not count: their columns
        are no columns of the whole."""
        parts = [self._tables[name][s] for s in self.solves_with(name)]
        if parts[0].form.startswith(VARIABLE):
            return parts
        return [p for p in parts if p.height] or parts[:1]

    def _shape(self, name: str, parts: list[_Part]) -> _Part:
        """The rows' levels, form and column levels that all of *parts* have.  A part without a row does not tell the rows'
        levels, one without a column not the column levels: they fit any."""
        def common(what: str, values: list):
            different = list(dict.fromkeys(values))
            if len(different) > 1:
                raise RollStoreError(f"{self.path}: the solves have the table {name!r} with different {what}: "
                                     f"{', '.join(str(d) for d in different[:3])}")
            return different[0]

        def types(columns: list) -> list:
            return [common("types of names", [t for t in column if t != _NO_TYPE] or [_NO_TYPE])
                    for column in zip(*columns)]

        rows = [p for p in parts if p.height] or parts[:1]
        columns = [p for p in parts if p.width] or parts[:1]
        names = common("row levels", [tuple(n for n, _, _ in p.axis) for p in rows])
        kinds = types([[t for _, t, _ in p.axis] for p in rows])
        common("kinds", [p.form.removesuffix(_MULTI) for p in parts])
        return _Part(0, list(zip(names, kinds, [None] * len(names))), common("columns", [p.form for p in columns]),
                     list(common("column levels", [tuple(p.levels) for p in columns])),
                     types([p.types for p in columns]))

    def _read_values(self) -> None:
        self._matrices = {}
        self._columns: dict[str, list] = {}
        self._shapes: dict[str, _Part] = {}
        cells: dict[tuple[int, int], list] = {}             # {place: [(table, first COLUMN row, height, at, columns)]}
        for name in self._tables:
            parts = self._kept_parts(name)
            shape = self._shapes[name] = self._shape(name, parts)
            series = shape.form.startswith(SERIES)
            position, at, seen = {}, 0, {}
            for part in parts:
                for place, first, keys in part.pieces:
                    if id(keys) not in seen:
                        # A series is one column, also when the solves name it differently.
                        seen[id(keys)] = np.array([0 if series and position else position.setdefault(k, len(position))
                                                   for k in keys])
                    if part.height:
                        cells.setdefault(place, []).append((name, first, part.height, at, seen[id(keys)]))
                at += part.height
            self._columns[name] = list(position)
            if not shape.form.startswith(SET):
                self._matrices[name] = np.full((len(position), at), np.nan)
        if not cells:
            return
        with _open(self.path) as file:
            for (place, length), tables in sorted(cells.items()):
                file.seek(place)
                values = _batch(file.read(length), _VALUES).column(0)
                offsets, numbers = values.offsets, values.values.to_numpy(zero_copy_only=False)
                for name, first, height, at, columns in tables:
                    start = offsets[first].as_py()
                    block = numbers[start:start + len(columns) * height].reshape(len(columns), height)
                    low = int(columns[0])
                    if (columns == np.arange(low, low + len(columns))).all():
                        self._matrices[name][low:low + len(columns), at:at + height] = block
                    else:
                        self._matrices[name][columns, at:at + height] = block
                del values, numbers

    def table(self, name: str, *, empty_cells: bool = False) -> "ResultTable | None":
        """The table *name* over all its solves, None when no solve has it; a series is a total, a set a table without columns.  Its
        rows are in solve order, its columns in the order they first appear.  A cell that a solve lacks is 0 in a variable
        (empty with *empty_cells*) and empty in a parameter.  Tables with the same rows share the frame of their labels."""
        if name not in self._tables:
            return None
        if self._matrices is None:
            self._read_values()
        shape = self._shapes[name]
        rows = self._row_labels(name, [level for level, _, _ in shape.axis])
        form = shape.form.removesuffix(_MULTI)
        if form == SET:
            return ResultTable.set_of(rows, name)
        matrix = self._matrices.pop(name, None)
        if matrix is None:
            raise RollStoreError(f"the table {name!r} has been handed out already")
        if form == VARIABLE and not empty_cells:
            for column in matrix:
                np.nan_to_num(column, copy=False, nan=0.0, posinf=np.inf, neginf=-np.inf)
        if form == SERIES:
            return ResultTable.total(rows, pl.Series(matrix[0], dtype=pl.Float64), name)
        keys = list(zip(*self._columns[name])) or [()] * len(shape.levels)
        columns = pl.DataFrame({level or "": pl.Series(texts, dtype=pl.String) for level, texts in zip(shape.levels, keys, strict=True)})
        return ResultTable.of_matrix(rows, columns, matrix, name)

    def _row_labels(self, name: str, levels: list[str]) -> pl.DataFrame:
        """The labels of the rows of the table *name*, a missing one (a step without a step before it) as "".  The same frame for each
        table whose parts have the same axes."""
        axes = [part.axis for part in self._kept_parts(name) if part.height]
        key = (*levels, *map(id, axes))
        if key not in self._rows:
            self._rows[key] = pl.DataFrame({level: pl.Series([text for axis in axes for text in axis[i][2]], dtype=pl.String).fill_null("")
                                            for i, level in enumerate(levels)})
        return self._rows[key]

    def reports(self, name: str) -> list[pl.DataFrame]:
        """The report *name* of each solve that has it, in solve order."""
        reports = self._reports.get(name, {})
        return [reports[solve] for solve in self.solves if solve in reports]


__all__ = ["HOW_TO_LOOK_INSIDE", "RollBlock", "RollStore", "RollStoreError", "STORE_FILE", "StoredRolls",
           "holds_results_of_this_process"]
