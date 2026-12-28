"""What the dispatch and the ramp plots share for the tables they draw (a row per step): the time window, the gaps at the timeline
breaks and the drawn data as the plots' CSV takes it."""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace

import numpy as np
import polars as pl

from flextool.plot_outputs.format_helpers import DrawnTable, break_pairs, break_positions, gap_rows_before
from flextool.result_table import ResultTable

_PERIOD_NAMES, _TIME_NAMES = ('period', 'd'), ('time', 't')


def step_labels(rows: pl.DataFrame, names: tuple[str, ...]) -> list[str] | None:
    """The labels of the first level of *rows* that has one of *names*, ``None`` without such a level."""
    level = next((level for level in rows.columns if level.lower() in names), None)
    return None if level is None else rows[level].to_list()


def window(table: ResultTable, timeline: tuple[int, int]) -> ResultTable:
    """The rows of *table* from the first position of *timeline* up to the second."""
    shown = slice(*timeline)
    return replace(table, rows=table.rows[shown], values=table.values[shown])


def matrix(table: ResultTable) -> np.ndarray:
    """The values of *table*, a row per row, an empty cell as NaN."""
    return table.values.to_numpy() if table.values.width else np.empty((table.rows.height, 0))


def insert_timeline_breaks(table: ResultTable, breaks: Collection[tuple[str, str]] | None, gap_rows: int = 3) -> ResultTable:
    """The dispatch or ramp *table* of one scenario with *gap_rows* empty rows before each timeline break, so that the gap shows
    in the plot; the gap rows carry the label of the row before them."""
    if not breaks or not table.rows.height:
        return table
    positions = break_positions(break_pairs(breaks), step_labels(table.rows, _TIME_NAMES), step_labels(table.rows, _PERIOD_NAMES))
    if len(positions) == 0:
        return table
    take, is_gap = gap_rows_before(positions, gap_rows, table.rows.height)
    return table.at_rows(take).emptied(pl.Series(is_gap))


def drawn_table(title: str | None, table: ResultTable) -> DrawnTable:
    """The :class:`~flextool.plot_outputs.format_helpers.DrawnTable` of *table*; the labels of a column with several levels
    are joined by ``" | "``."""
    names = [name or (f"level_{i}" if table.rows.width > 1 else "index") for i, name in enumerate(table.rows.columns)]
    return DrawnTable(title, names, table.rows.rows(), [" | ".join(label) for label in table.columns.rows()],
                      [values.to_list() for values in table.values.iter_columns()])
