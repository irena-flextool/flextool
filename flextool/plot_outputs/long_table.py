"""A result table as the plots read it: the labels of its rows and columns, and a matrix of its values.

``plot_outputs`` reads a result as a :class:`PlotTable`.  Labels are text (``str()`` of the value) and stay in the order
of the table.  Every cell is kept, an empty one as NaN (never 0), so a label without any value is still known.

A table is read from its parquet file by :func:`read_wide_table`; the tables of a run come through :func:`plot_tables`.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property, partial
from pathlib import Path

import numpy as np
import polars as pl

from flextool.lean_parquet import read_lean_parquet
from flextool.result_table import ResultTable

logger = logging.getLogger(__name__)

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
class PlotTable:
    """A result table for the plots: ``values[j, i]`` is the number at column *j* and row *i* (NaN = empty); *rows* and
    *columns* have the labels, one text column per level.  :func:`plot_table` makes it, with each row label once.
    *left_out*: the compared scenarios that are not in it, as ``(why, scenarios)``, for the plots to say so."""

    rows: pl.DataFrame
    columns: pl.DataFrame
    values: np.ndarray
    left_out: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def row_levels(self) -> tuple[str, ...]:
        return tuple(self.rows.columns)

    @property
    def column_levels(self) -> tuple[str, ...]:
        return tuple(self.columns.columns)

    @property
    def is_empty(self) -> bool:
        """Whether it has no cell."""
        return not self.values.size

    @cached_property
    def labels(self) -> TableLabels:
        return TableLabels(self.row_levels, self.column_levels, self.rows, self.columns.unique(maintain_order=True))


def plot_table(table: ResultTable) -> PlotTable:
    """*table* for the plots, with one row per row label.  A level without a name gets one from its place; the column of a
    total has the empty label.  Of a row label that occurs again (overlapping solve windows) the last row stays, as in the
    combined comparison tables, but an empty cell never replaces a value; the log says so, once for the table.  Two levels of
    one name are an error."""
    table = _for_plots(table)
    names = [*table.rows.columns, *table.columns.columns]
    if len(set(names)) != len(names):
        raise ValueError(f"a result table with two levels of the same name cannot be plotted: {names}")
    # The columns of polars one after the other in memory are the rows of this matrix.
    return PlotTable(table.rows, table.columns, table.values.to_numpy(order="fortran").T)


def _for_plots(table: ResultTable) -> ResultTable:
    """*table* with a name for every level and each row label once (:func:`plot_table`)."""
    def named(labels: pl.DataFrame, prefix: str) -> pl.DataFrame:
        return labels.rename({"": f"{prefix}_{labels.columns.index('')}"}) if "" in labels.columns else labels

    rows = named(table.rows, "level")
    if table.columns.columns == [""] and table.columns.height == 1:     # one column of a level without a name: a total
        table = ResultTable(rows, pl.DataFrame({"": [""]}), table.values, table.name)
    table = ResultTable(rows, named(table.columns, "column_level"), table.values, table.name)
    if not rows.is_duplicated().any():
        return table
    repeated = rows.filter(rows.is_duplicated()).unique(maintain_order=True)
    logger.warning("%s: %d row labels occur more than once (first: %s); plotted with the last value of each",
                   table.name or "a result", len(repeated), " | ".join(repeated.row(0)))
    kept = pl.concat([rows.with_row_index("__row"), table.values], how="horizontal").group_by(rows.columns).agg(
        pl.col("__row").last(), pl.col(table.values.columns).drop_nulls().last()).sort("__row")
    return ResultTable(kept.select(rows.columns), table.columns, kept.select(table.values.columns), table.name)


def plot_tables(results: Mapping[str, ResultTable]) -> dict[str, Callable[[], PlotTable | None]]:
    """The result tables of a run as :func:`~flextool.plot_outputs.orchestrator.compute_all_plot_plans` takes them: per result
    key a function that makes their :class:`PlotTable` (``None`` for a table without a cell).  Sets and text tables have nothing to
    plot."""
    return {key: partial(_plot_table_or_none, table) for key, table in results.items() if not table.is_set and not table.is_text}


def _plot_table_or_none(table: ResultTable) -> PlotTable | None:
    return None if table.is_empty else plot_table(table)


def read_wide_table(path: Path) -> ResultTable:
    """The result table in the parquet file *path*, each level with a name and each row label once.  Raises ``ValueError`` for a
    table that has no values to plot (a set, or text)."""
    table = read_lean_parquet(path)
    if table.is_set or table.is_text:
        raise ValueError(f"{path.name} has no columns of numbers")
    return _for_plots(table)


def distinct(labels: Sequence) -> list:
    """*labels* without repeats, in first-seen order."""
    return list(dict.fromkeys(labels))
