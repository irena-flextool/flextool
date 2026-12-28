"""The pandas results of ``write_outputs`` as the polars tables ``plot_outputs`` reads: the one adapter between the two.

Labels become text here, once per distinct label, with Python's ``str()``.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial

import numpy as np
import pandas as pd
import polars as pl

from flextool.plot_outputs.long_table import LongTable, TableLabels, WideTable


def _level_names(index: pd.Index, prefix: str) -> list[str]:
    return [str(n) if n is not None else f"{prefix}_{i}" for i, n in enumerate(index.names)]


def index_labels(index: pd.Index, prefix: str = "level") -> pl.DataFrame:
    """The labels of *index* as text, one column per level (an unnamed one is ``<prefix>_<i>``).  A level name used twice
    raises ``ValueError``."""
    names = _level_names(index, prefix)
    _refuse_repeated_names(names)
    texts = []
    for i in range(index.nlevels):
        codes, labels = pd.factorize(index.get_level_values(i), use_na_sentinel=False)
        texts.append(np.array([str(v) for v in labels], dtype=object)[codes].tolist() if len(codes) else [])
    return pl.DataFrame(dict(zip(names, texts, strict=True)), schema=dict.fromkeys(names, pl.String))


def _refuse_repeated_names(names: list[str]) -> None:
    if len(set(names)) != len(names):
        raise ValueError(f"a result table with two levels of the same name cannot be plotted: {names}")


def table_labels(df: pd.DataFrame) -> TableLabels:
    """The labels of the result table *df*.  The one column of a table without a column level (a total per row) has the empty
    label: its name (pandas' ``0``) says nothing.  A level name used twice raises ``ValueError``."""
    rows, columns = index_labels(df.index), index_labels(df.columns, "column_level")
    _refuse_repeated_names([*rows.columns, *columns.columns])
    if len(df.columns) == 1 and list(df.columns.names) == [None]:
        columns = columns.with_columns(pl.lit("").alias(columns.columns[0]))
    return TableLabels(tuple(rows.columns), tuple(columns.columns), rows, columns)


def long_table(df: pd.DataFrame, name: str = "a result") -> LongTable:
    """The result table *df* (called *name* in the log) in long form; an empty (NaN) cell becomes null, and a row label that
    occurs twice one row (:meth:`~flextool.plot_outputs.long_table.WideTable.without_repeated_rows`)."""
    values = pl.from_numpy(np.asfortranarray(df.to_numpy(dtype=float)), schema=[f"c{i}" for i in range(df.shape[1])],
                           orient="row").select(pl.all().fill_nan(None))
    return WideTable(table_labels(df), values).without_repeated_rows(name).long()


def plot_tables(results: Mapping[str, pd.DataFrame | pd.Series | pd.Index]) -> dict[str, Callable[[], LongTable | None]]:
    """The result tables of a run as :func:`~flextool.plot_outputs.orchestrator.compute_all_plot_plans` takes them: per result
    key a function that makes its long form (``None`` for an empty table).  The sets among the results are no tables."""
    return {key: partial(_long_or_none, df.to_frame() if isinstance(df, pd.Series) else df, key)
            for key, df in results.items() if not isinstance(df, pd.Index)}


def _long_or_none(df: pd.DataFrame, name: str) -> LongTable | None:
    return None if df.empty else long_table(df, name)
