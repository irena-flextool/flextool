"""The long form of a result table: one row per cell, with one text column per level.

``plot_outputs`` reads a result as a :class:`LongTable`.  Labels are text (``str()`` of the value) and stay in the order
of the table: :data:`ROW` is the row's position in the result table, and the column keys come in the table's column
order.  Every cell is kept, an empty one as null (never 0), so a label without any value is still known.

A table is read from its parquet file by :func:`read_wide_table`; the tables of a run come through :func:`plot_tables`.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property, partial
from pathlib import Path

import polars as pl

from flextool.lean_parquet import LeanLayout, read_result_table, to_long
from flextool.result_table import ResultTable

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
    row label once (:func:`long_table`).  *left_out*: the compared scenarios that are not in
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


def long_table(table: ResultTable) -> LongTable:
    """The long form of *table*, with one row per row label.  A level without a name gets one from its place; the column of a
    total has the empty label.  Of a row label that occurs again (overlapping solve windows) the last row stays, as in the
    combined comparison tables, but an empty cell never replaces a value; the log says so, once for the table.  Two levels of
    one name are an error."""
    table = _for_plots(table)
    rows, columns = table.rows, table.columns
    names = [*rows.columns, *columns.columns]
    if len(set(names)) != len(names):
        raise ValueError(f"a result table with two levels of the same name cannot be plotted: {names}")
    index = (ROW, *rows.columns)
    layout = LeanLayout(idx=index, index_physical=index, col=tuple(columns.columns), columns=tuple(columns.rows()),
                        physical=tuple(table.values.columns), column_meta=None, num_rows=table.rows.height, lean=True)
    wide = pl.concat([table.rows.with_row_index(ROW), table.values], how="horizontal")
    return LongTable(to_long(wide, layout, value_name=VALUE), tuple(rows.columns), tuple(columns.columns))


def _for_plots(table: ResultTable) -> ResultTable:
    """*table* with a name for every level and each row label once (:func:`long_table`)."""
    def named(labels: pl.DataFrame, prefix: str) -> pl.DataFrame:
        return labels.rename({"": f"{prefix}_{labels.columns.index('')}"}) if "" in labels.columns else labels

    rows = named(table.rows, "level").with_columns(pl.all().fill_null("None"))
    if table.columns.columns == [""] and table.columns.height == 1:     # one column of a level without a name: a total
        table = ResultTable(rows, pl.DataFrame({"": [""]}), table.values, table.name)
    table = ResultTable(rows, named(table.columns, "column_level"), table.values, table.name)
    if not rows.is_duplicated().any():
        return table
    repeated = rows.filter(rows.is_duplicated()).unique(maintain_order=True)
    logger.warning("%s: %d row labels occur more than once (first: %s); plotted with the last value of each",
                   table.name or "a result", len(repeated), " | ".join(repeated.row(0)))
    kept = pl.concat([rows.with_row_index(ROW), table.values], how="horizontal").group_by(rows.columns).agg(
        pl.col(ROW).last(), pl.col(table.values.columns).drop_nulls().last()).sort(ROW)
    return ResultTable(kept.select(rows.columns), table.columns, kept.select(table.values.columns), table.name)


def plot_tables(results: Mapping[str, ResultTable]) -> dict[str, Callable[[], LongTable | None]]:
    """The result tables of a run as :func:`~flextool.plot_outputs.orchestrator.compute_all_plot_plans` takes them: per result
    key a function that makes its long form (``None`` for a table without a cell).  Sets and text tables have nothing to
    plot."""
    return {key: partial(_long_or_none, table) for key, table in results.items() if not table.is_set and not table.is_text}


def _long_or_none(table: ResultTable) -> LongTable | None:
    return None if table.is_empty else long_table(table)


def read_wide_table(path: Path) -> ResultTable:
    """The result table in the parquet file *path*, each level with a name and each row label once.  Raises ``ValueError`` for a
    table that has no values to plot (a set, or text)."""
    table = read_result_table(path)
    if table.is_set or table.is_text:
        raise ValueError(f"{path.name} has no columns of numbers")
    return _for_plots(table)


def distinct(labels: Sequence) -> list:
    """*labels* without repeats, in first-seen order."""
    return list(dict.fromkeys(labels))
