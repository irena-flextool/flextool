"""The long form of a result table: one row per cell, with one text column per level.

``plot_outputs`` reads a result as a :class:`LongTable`.  Labels are text (``str()`` of the value) and stay in the order
of the table: :data:`ROW` is the row's position in the result table, and the column keys come in the table's column
order.  Every cell is kept, an empty one as null (never 0), so a label without any value is still known.

A table is read from its parquet file by :func:`read_wide_table`; the pandas results of a run come through
``process_outputs._plot_frames``.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import polars as pl

from flextool.lean_parquet import LeanLayout, lean_parquet_layout, read_lean_parquet_wide, to_long

logger = logging.getLogger(__name__)

#: The columns beside the levels: the position of the cell's row in the result table (UInt32), and its value (Float64,
#: null = empty).
ROW = "__row"
VALUE = "__value"


@dataclass(frozen=True)
class TableLabels:
    """The labels of a result table: per row level its label in every row, and the column keys in table order (one text
    column per column level)."""

    row_levels: tuple[str, ...]
    column_levels: tuple[str, ...]
    rows: pl.DataFrame
    columns: pl.DataFrame

    @property
    def levels(self) -> tuple[str, ...]:
        return self.row_levels + self.column_levels

    def values_of(self, level: str) -> list[str]:
        """The distinct labels of *level*, in table order."""
        frame = self.rows if level in self.row_levels else self.columns
        return frame.get_column(level).unique(maintain_order=True).to_list()


@dataclass(frozen=True)
class LongTable:
    """A result table in long form: *frame* has the row levels, the column levels, :data:`ROW` and :data:`VALUE`, each
    row label once (:meth:`WideTable.without_repeated_rows`).  *left_out*: the compared scenarios that are not in
    it, as ``(why, scenarios)``, for the plots to say so."""

    frame: pl.DataFrame
    row_levels: tuple[str, ...]
    column_levels: tuple[str, ...]
    left_out: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @cached_property
    def labels(self) -> TableLabels:
        return TableLabels(
            self.row_levels, self.column_levels,
            self.frame.unique(subset=[ROW], keep="first").sort(ROW).select(self.row_levels),
            self.frame.select(self.column_levels).unique(maintain_order=True))


@dataclass(frozen=True)
class WideTable:
    """A result table as its parquet file holds it: its *labels*, and in *values* one Float64 column per column key, in the
    order of ``labels.columns`` (null = empty)."""

    labels: TableLabels
    values: pl.DataFrame

    def without_repeated_rows(self, name: str) -> WideTable:
        """This table (the result *name*) with one row per row label: of a label that occurs again (overlapping solve
        windows) the last row stays, as the combined comparison tables keep it, but an empty cell never replaces a value.
        Says so in the log, once for the table."""
        rows = self.labels.rows
        if not rows.is_duplicated().any():
            return self
        repeated = rows.filter(rows.is_duplicated()).unique(maintain_order=True)
        logger.warning("%s: %d row labels occur more than once (first: %s); plotted with the last value of each", name,
                       len(repeated), " | ".join(repeated.row(0)))
        levels = rows.columns
        kept = pl.concat([rows.with_row_index(ROW), self.values], how="horizontal").group_by(levels).agg(
            pl.col(ROW).last(), pl.col(self.values.columns).drop_nulls().last()).sort(ROW)
        return WideTable(replace(self.labels, rows=kept.select(levels)), kept.select(self.values.columns))

    def without_column_level(self, level: str) -> WideTable:
        """This table without the column level *level* (as it is when it has none); the columns stay."""
        columns = self.labels.columns.drop(level, strict=False)
        return replace(self, labels=replace(self.labels, column_levels=tuple(columns.columns), columns=columns))

    def long(self) -> LongTable:
        """The long form of this table (each row label once: :meth:`without_repeated_rows`)."""
        labels = self.labels
        index = (ROW, *labels.row_levels)
        physical = [f"__column_{i}" for i in range(self.values.width)]
        layout = LeanLayout(idx=index, index_physical=index, col=labels.column_levels, columns=tuple(labels.columns.rows()),
                            physical=tuple(physical), column_meta=None, num_rows=len(labels.rows), lean=True)
        wide = pl.concat([labels.rows.with_row_index(ROW), self.values.rename(dict(zip(self.values.columns, physical)))],
                         how="horizontal")
        return LongTable(to_long(wide, layout, value_name=VALUE), labels.row_levels, labels.column_levels)


def read_wide_table(path: Path) -> WideTable:
    """The result table in the parquet file *path*, each row label once.  Raises ``ValueError`` for a table that has no
    values to plot (a set, whose columns are all labels)."""
    layout = lean_parquet_layout(path)
    if not layout.col:
        raise ValueError(f"{path.name} has no columns of values")
    wide = read_lean_parquet_wide(path, layout=layout)
    rows = (wide.select(_label_texts(wide.get_column(level)) for level in layout.idx) if layout.idx
            else pl.DataFrame({"level_0": [str(i) for i in range(len(wide))]}, schema={"level_0": pl.String}))
    columns = pl.DataFrame(list(layout.columns), schema=dict.fromkeys(layout.col, pl.String), orient="row")
    labels = TableLabels(tuple(rows.columns), layout.col, rows, columns)
    values = wide.select(pl.col(layout.physical).cast(pl.Float64).fill_nan(None))
    return WideTable(labels, values).without_repeated_rows(path.stem)


def _label_texts(labels: pl.Series) -> pl.Series:
    """*labels* as text: ``str()`` of each distinct label."""
    if labels.dtype != pl.String:
        distinct_labels = labels.unique()
        labels = labels.replace_strict(distinct_labels, [str(v) for v in distinct_labels], return_dtype=pl.String)
    return labels.fill_null("None")


def distinct(labels: Sequence) -> list:
    """*labels* without repeats, in first-seen order."""
    return list(dict.fromkeys(labels))
