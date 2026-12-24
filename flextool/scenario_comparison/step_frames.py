"""What the dispatch and the ramp plots share for their pandas frames (one row per step): the gaps at the timeline breaks and
the drawn data as the plots' CSV takes it."""
from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd

from flextool.plot_outputs.format_helpers import DrawnTable, break_pairs, break_positions, gap_rows_before

_PERIOD_NAMES, _TIME_NAMES = ('period', 'd'), ('time', 't')


def _frame_break_positions(df: pd.DataFrame, breaks: Collection[tuple[str, str]]) -> np.ndarray:
    """:func:`~flextool.plot_outputs.format_helpers.break_positions` of the rows of *df* (of one scenario, without a period
    among its columns)."""
    def labels(candidates: tuple[str, ...]) -> list[str] | None:
        level = next((i for i, name in enumerate(df.index.names) if str(name).lower() in candidates), None)
        return None if level is None else [str(v) for v in df.index.get_level_values(level)]

    return break_positions(break_pairs(breaks), labels(_TIME_NAMES), labels(_PERIOD_NAMES))


def insert_timeline_breaks(df: pd.DataFrame, breaks: Collection[tuple[str, str]] | None, gap_rows: int = 3) -> pd.DataFrame:
    """The dispatch or ramp frame *df* with *gap_rows* empty (NaN) rows before each timeline break, so that the gap shows
    in the plot; the gap rows carry the index label of the row before them."""
    if not breaks or df.empty:
        return df
    pos = _frame_break_positions(df, breaks)
    if len(pos) == 0:
        return df
    take, is_gap = gap_rows_before(pos, gap_rows, len(df))
    out = df.iloc[take]
    labels = out.index
    out = out.reset_index(drop=True).where(np.broadcast_to(~is_gap[:, None], out.shape))
    out.index = labels
    return out


def frame_table(title: str | None, frame: pd.DataFrame) -> DrawnTable:
    """The :class:`~flextool.plot_outputs.format_helpers.DrawnTable` of *frame*; the values of a column key are joined by
    ``" | "``."""
    multi = isinstance(frame.index, pd.MultiIndex)
    names = [str(n) if n is not None else f"level_{i}" if multi else "index" for i, n in enumerate(frame.index.names)]
    columns = ([" | ".join(str(v) for v in c) for c in frame.columns] if isinstance(frame.columns, pd.MultiIndex)
               else [str(c) for c in frame.columns])
    return DrawnTable(title, names, list(frame.index) if multi else [(v,) for v in frame.index], columns,
                      [frame.iloc[:, i].tolist() for i in range(frame.shape[1])])
