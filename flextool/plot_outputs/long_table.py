"""The long form of a result table: one row per cell, with one text column per level.

``plot_outputs`` reads a result as a :class:`LongTable`.  Labels are text (``str()`` of the value) and stay in the order
of the table: :data:`ROW` is the row's position in the result table, and the column keys come in the table's column
order.  Every cell is kept, an empty one as null (never 0), so a label without any value is still known.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property

import polars as pl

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
    row label once (:func:`without_repeated_rows`)."""

    frame: pl.DataFrame
    row_levels: tuple[str, ...]
    column_levels: tuple[str, ...]

    @cached_property
    def labels(self) -> TableLabels:
        return TableLabels(
            self.row_levels, self.column_levels,
            self.frame.unique(subset=[ROW], keep="first").sort(ROW).select(self.row_levels),
            self.frame.select(self.column_levels).unique(maintain_order=True))


def without_repeated_rows(table: LongTable, name: str) -> LongTable:
    """*table* (the result *name*) with one row per row label: of a label that occurs again (overlapping solve windows) the
    last row stays, as the combined comparison tables keep it, but an empty cell never replaces a value.  Says so in the
    log, once for the table."""
    rows = table.labels.rows
    if not rows.is_duplicated().any():
        return table
    repeated = rows.filter(rows.is_duplicated()).unique(maintain_order=True)
    logger.warning("%s: %d row labels occur more than once (first: %s); plotted with the last value of each", name,
                   len(repeated), " | ".join(repeated.row(0)))
    levels = [*table.row_levels, *table.column_levels]
    frame = table.frame.sort(ROW, maintain_order=True).group_by(levels, maintain_order=True).agg(
        pl.col(ROW).last(), pl.col(VALUE).drop_nulls().last())
    return replace(table, frame=frame)


def distinct(labels: Sequence) -> list:
    """*labels* without repeats, in first-seen order."""
    return list(dict.fromkeys(labels))
