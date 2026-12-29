"""The parameters of one solve as tables over its steps or periods, from long polars frames.

A :class:`SolveTable` says which cells a parameter has: a long frame and what its rows and columns are.
:func:`cells_of` places the cells of many tables at once, over the whole solve or over the rows it realizes, as names and
one matrix per table.  :func:`result_table` makes the table that the ``calc_*`` and ``out_*`` modules read;
:meth:`~flextool.process_outputs.roll_store.RollBlock.cells` takes them as they are.  The parameters themselves are
defined in :mod:`._solve_parameters`.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from flextool.result_table import ResultTable

#: The rows of a table: ``(column of the frame, level name)``.
STEP = (("d", "period"), ("t", "time"))
PERIOD = (("d", "period"),)

#: Tables are placed together up to this many cells.
_TOGETHER = 2_000_000


@dataclass(frozen=True)
class SolveTable:
    """The parameter *name* of a solve, from the long *frame* (the columns of *columns* and *rows*, and ``value``).

    *columns* ``(column of the frame, level name)``; none: the parameter is a series.  One level: sorted by name;
    several: in the order the keys first appear.  *first_columns* are there in any case and come first, 0 where the
    frame has nothing of them.  The rows are those with a cell, in the order of the solve's steps; a table without a cell
    has the rows *empty_rows* (the columns of *rows*).  A cell that the frame lacks is empty."""

    name: str
    frame: "pl.DataFrame | None"
    rows: tuple[tuple[str, str], ...]
    columns: tuple[tuple[str, str], ...] = ()
    first_columns: "Sequence[tuple[str, ...]] | None" = None
    empty_rows: "pl.DataFrame | None" = None


@dataclass
class Cells:
    """The placed cells of a table: *values* ``[column, row]``."""

    rows: list[list]                    # the names of the rows, one list per level
    keys: list[tuple]                   # the names of the columns, as text
    kinds: list[str]                    # their types per level, ``str`` or ``int``
    values: np.ndarray


def _text(name: str, alias: str) -> pl.Expr:
    return pl.col(name).cast(pl.String).alias(alias)


def cells_of(tables: Sequence[SolveTable], dt: "pl.DataFrame | None",
             kept: "Mapping[str, pl.DataFrame] | None" = None) -> dict[str, Cells]:
    """``{table: its cells}`` over the solve's steps *dt* ``(d, t)``.  *kept*: the rows to keep of each table
    (its first or all row columns), None for all.  The columns are those of the whole solve also then."""
    out: dict[str, Cells] = {}
    batches: dict[tuple, list[SolveTable]] = {}
    for table in tables:
        if table.frame is None or table.frame.height == 0:
            out[table.name] = _without_cells(table, None if kept is None else kept[table.name])
        elif not table.columns:
            out[table.name] = _series(table, None if kept is None else kept[table.name])
        else:
            batches.setdefault(table.rows, []).append(table)
    for rows, batch in batches.items():
        while batch:
            size = np.cumsum([t.frame.height for t in batch])
            n = max(1, int(np.searchsorted(size, _TOGETHER, side="right")))
            out.update(_place(batch[:n], rows, dt, kept))
            batch = batch[n:]
    return out


def _without_cells(table: SolveTable, kept: "pl.DataFrame | None") -> Cells:
    dims = [d for d, _ in table.rows]
    if table.empty_rows is None:
        rows: list[list] = [[] for _ in dims]
    else:
        frame = table.empty_rows.select(_text(d, d) for d in dims)
        if kept is not None:
            frame = frame.join(kept, on=kept.columns, how="semi", maintain_order="left")
        rows = [frame[d].to_list() for d in dims]
    keys = [tuple(k) for k in table.first_columns or ()] if table.columns else [("value",)]
    return Cells(rows, keys, ["str"] * max(1, len(table.columns)), np.zeros((len(keys), len(rows[0]))))


def _series(table: SolveTable, kept: "pl.DataFrame | None") -> Cells:
    dims = [d for d, _ in table.rows]
    frame = table.frame.select(*(_text(d, d) for d in dims), pl.col("value").cast(pl.Float64))
    if kept is not None:
        frame = frame.join(kept, on=kept.columns, how="semi", maintain_order="left")
    return Cells([frame[d].to_list() for d in dims], [("value",)], ["str"], frame["value"].to_numpy().reshape(1, -1))


def _place(tables: list[SolveTable], rows: tuple, dt: "pl.DataFrame | None",
           kept: "Mapping[str, pl.DataFrame] | None") -> dict[str, Cells]:
    """The cells of *tables*, which have the same *rows*, in one query."""
    dims = [d for d, _ in rows]
    width = max(len(t.columns) for t in tables)
    key = [f"__k{i}" for i in range(width)]
    number = pl.UInt32
    long = pl.concat([
        t.frame.lazy().select(
            pl.lit(i, dtype=number).alias("__table"),
            *(_text(t.columns[k][0], key[k]) if k < len(t.columns) else pl.lit("").alias(key[k]) for k in range(width)),
            *(_text(d, f"__r{j}") for j, d in enumerate(dims)), pl.col("value").cast(pl.Float64).alias("__value"))
        for i, t in enumerate(tables)])
    row = [f"__r{j}" for j in range(len(dims))]
    columns = long.select("__table", *key).unique(maintain_order=True).with_row_index("__column")
    cells = long
    if kept is not None:
        wanted = pl.concat([kept[t.name].lazy().select(pl.lit(i, dtype=number).alias("__table"),
                                                       *(pl.col(c).alias(f"__r{dims.index(c)}") for c in kept[t.name].columns))
                            for i, t in enumerate(tables)])
        cells = cells.join(wanted, on=wanted.collect_schema().names(), how="semi")
    # The order of the rows: by the step (the period) in the solve, those that the solve does not have after them.
    known = [d for d in ("d", "t") if d in dims]
    order = (pl.LazyFrame(schema={f"__r{dims.index(d)}": pl.String for d in known}) if dt is None else
             dt.lazy().select(_text(d, f"__r{dims.index(d)}") for d in known).unique(maintain_order=True))
    lines = (cells.select(row).unique()
                  .join(order.with_row_index("__order"), on=[f"__r{dims.index(d)}" for d in known], how="left")
                  .sort("__order", *row, nulls_last=True).select(row).with_row_index("__row"))
    placed = (cells.join(columns, on=["__table", *key], how="inner").join(lines, on=row, how="inner")
                   .select("__table", "__column", "__row", "__value"))
    columns, lines, placed = pl.collect_all([columns, lines, placed])

    at, line = placed["__column"].to_numpy().astype(np.int64), placed["__row"].to_numpy()
    of_table = placed["__table"].to_numpy()
    present = np.zeros((len(tables), lines.height), dtype=bool)
    present[of_table, line] = True
    names = [lines[r].to_list() for r in row]
    first = np.searchsorted(columns["__table"].to_numpy(), np.arange(len(tables) + 1))
    # One array for the cells of all tables, each table with its own rows only: a table of many columns may have few rows.
    heights = present.sum(axis=1)
    starts = np.concatenate([[0], np.cumsum(np.diff(first) * heights)])
    own_line = np.cumsum(present, axis=1) - 1
    cell = starts[of_table] + (at - first[of_table]) * heights[of_table] + own_line[of_table, line]
    if len(np.unique(cell)) != len(cell):
        raise ValueError(f"a parameter has two values for one cell; among {[t.name for t in tables]}")
    values = np.full(starts[-1], np.nan)
    values[cell] = placed["__value"].to_numpy()
    texts = list(zip(*(columns[k].to_list() for k in key)))

    out = {}
    for i, table in enumerate(tables):
        own, there = values[starts[i]:starts[i + 1]].reshape(first[i + 1] - first[i], heights[i]), present[i]
        own_names = names
        if not there.all():
            own_names = [[n for n, is_there in zip(level, there) if is_there] for level in names]
        keys = [k[:len(table.columns)] for k in texts[first[i]:first[i + 1]]]
        places = list(range(len(keys)))
        if len(table.columns) == 1:
            places.sort(key=keys.__getitem__)
        if table.first_columns is not None:
            position = {k: p for p, k in enumerate(keys)}
            fixed = dict.fromkeys(tuple(k) for k in table.first_columns)
            rest = [p for p in places if keys[p] not in fixed]
            own = np.vstack([own, np.zeros((1, own.shape[1]))])         # the row of the columns that have no cell
            places = [position.get(k, len(keys)) for k in fixed] + rest
            keys = [*fixed, *(keys[p] for p in rest)]
        else:
            keys = [keys[p] for p in places]
        if places != list(range(len(own))):
            own = own[places]
        kinds = ["int" if table.frame.schema[c].is_integer() else "str" for c, _ in table.columns]
        out[table.name] = Cells(own_names, keys, kinds, own)
    return out


def result_table(table: SolveTable, cells: Cells, solve: str, known: "dict[tuple, tuple] | None" = None) -> ResultTable:
    """*cells* with the rows ``(solve, *rows)`` and the columns of *table*.  *known* keeps the labels of the rows, so that tables
    with the same rows share one frame."""
    known = {} if known is None else known
    levels = tuple(name for _, name in table.rows)
    key = (*levels, *map(id, cells.rows))
    if key not in known:                # with the lists, whose ids must stay theirs
        height = cells.values.shape[1]
        known[key] = (cells.rows, pl.DataFrame([pl.repeat(solve, height, dtype=pl.String, eager=True).alias("solve"), *(
            pl.Series(name, texts, dtype=pl.String) for name, texts in zip(levels, cells.rows, strict=True))]))
    rows = known[key][1]
    if not table.columns:
        return ResultTable.total(rows, pl.Series(cells.values[0], dtype=pl.Float64), table.name)
    keys = list(zip(*cells.keys)) or [()] * len(table.columns)
    columns = pl.DataFrame({name: pl.Series(texts, dtype=pl.String) for (_, name), texts in zip(table.columns, keys, strict=True)})
    return ResultTable.of_matrix(rows, columns, cells.values, table.name)
