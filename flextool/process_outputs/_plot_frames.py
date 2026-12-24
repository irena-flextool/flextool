"""The pandas results of ``write_outputs`` and the scenario comparison as the polars tables ``plot_outputs`` reads.

The one adapter between the two: the output tables are pandas frames, the plots read a
:class:`~flextool.plot_outputs.long_table.LongTable`.  Labels become text here, once per distinct label, with Python's
``str()``.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
import polars as pl

from flextool.lean_parquet import LeanLayout, to_long
from flextool.plot_outputs.long_table import ROW, VALUE, LongTable, TableLabels, without_repeated_rows


def _level_names(index: pd.Index, prefix: str) -> tuple[str, ...]:
    return tuple(str(n) if n is not None else f"{prefix}_{i}" for i, n in enumerate(index.names))


def _level_texts(index: pd.Index) -> list[list[str]]:
    """Per level of *index* the text of its label at every position."""
    out = []
    for i in range(index.nlevels):
        codes, labels = pd.factorize(index.get_level_values(i), use_na_sentinel=False)
        out.append(np.array([str(v) for v in labels], dtype=object)[codes].tolist() if len(codes) else [])
    return out


def table_labels(df: pd.DataFrame) -> TableLabels:
    """The labels of the result table *df*.  A level name used twice raises ``ValueError``."""
    row_levels, column_levels = _level_names(df.index, "level"), _level_names(df.columns, "column_level")
    names = [*row_levels, *column_levels]
    if len(set(names)) != len(names):
        raise ValueError(f"a result table with two levels of the same name cannot be plotted: {names}")
    frames = [pl.DataFrame(dict(zip(levels, _level_texts(index), strict=True)),
                           schema=dict.fromkeys(levels, pl.String))
              for levels, index in ((row_levels, df.index), (column_levels, df.columns))]
    return TableLabels(row_levels, column_levels, *frames)


def long_table(df: pd.DataFrame, name: str = "a result") -> LongTable:
    """The result table *df* (called *name* in the log) in long form; an empty (NaN) cell becomes null, and a row label that
    occurs twice one row (:func:`~flextool.plot_outputs.long_table.without_repeated_rows`)."""
    labels = table_labels(df)
    physical = [f"__column_{i}" for i in range(df.shape[1])]
    values = pl.from_numpy(np.asfortranarray(df.to_numpy(dtype=float)), schema=physical, orient="row").select(
        pl.all().fill_nan(None))
    wide = pl.concat([labels.rows.with_row_index(ROW), values], how="horizontal")
    layout = LeanLayout(idx=(ROW, *labels.row_levels), index_physical=(ROW, *labels.row_levels),
                        col=labels.column_levels, columns=tuple(labels.columns.rows()), physical=tuple(physical),
                        column_meta=None, num_rows=len(df), lean=True)
    return without_repeated_rows(
        LongTable(to_long(wide, layout, value_name=VALUE), labels.row_levels, labels.column_levels), name)


def held_labels(df: pd.DataFrame) -> dict[str, list[str]]:
    """``{level: its distinct labels}`` of the frame *df* of a bar subplot, columns before rows."""
    out: dict[str, list[str]] = {}
    for index in (df.columns, df.index):
        for name, texts in zip(_level_names(index, "level"), _level_texts(index), strict=True):
            out.setdefault(name, list(dict.fromkeys(texts)))
    return out


def period_weights(weights: "pd.Series | pd.DataFrame | None") -> pl.DataFrame | None:
    """The years each period represents, as the 'y' / 'z' rules on a long table join them: ``period``, ``weight`` and,
    for a table with one column per compared scenario, ``scenario``.  Without the scenario level a plot takes the
    first column."""
    if weights is None:
        return None
    if isinstance(weights, pd.Series):
        weights = weights.to_frame()
    columns: Iterable = weights.columns
    periods = [str(p) for p in weights.index]
    return pl.concat([
        pl.DataFrame({"period": periods, "scenario": [str(name)] * len(periods),
                      "weight": weights.iloc[:, i].to_numpy(dtype=float)}).with_columns(pl.col("weight").fill_nan(None))
        for i, name in enumerate(columns)])
