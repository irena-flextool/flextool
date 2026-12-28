"""pandas on the test side of the result tables: a test writes its inputs as pandas frames and checks the results as such, whether or
not the module it tests still works in pandas.

``table`` / ``tables`` make the :class:`~flextool.result_table.ResultTable` that a converted module takes, ``frame`` /
``frames`` turn what it returns into a DataFrame, Series (a total per row) or Index (a set).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from flextool.plot_outputs import long_table as _plots
from flextool.process_outputs._pandas_bridge import from_pandas as table
from flextool.process_outputs._pandas_bridge import index_labels as labels
from flextool.result_table import ResultTable

__all__ = ["frame", "frames", "labels", "long_table", "plot_tables", "table", "tables"]


def tables(results: dict) -> dict[str, ResultTable]:
    return {name: table(result, name) for name, result in results.items()}


def frames(results: dict[str, ResultTable]) -> dict[str, "pd.DataFrame | pd.Series | pd.Index"]:
    return {name: frame(result) for name, result in results.items()}


def long_table(df: pd.DataFrame, name: str = "a result") -> "_plots.LongTable":
    """The long form of *df* for the plots."""
    return _plots.long_table(table(df, name))


def plot_tables(results: dict) -> dict:
    """The tables of *results* as ``compute_all_plot_plans`` takes them."""
    return _plots.plot_tables(tables(results))


def frame(result: ResultTable) -> "pd.DataFrame | pd.Series | pd.Index":
    """*result* as :func:`table` takes it."""
    rows = _index(result.rows)
    if result.is_set:
        return rows
    if result.is_total:
        return pd.Series(result.values["c0"].to_numpy(), index=rows)
    values = result.values.to_numpy() if result.values.width else np.empty((len(rows), 0))
    return pd.DataFrame(values, index=rows, columns=_index(result.columns))


def _index(labels: pl.DataFrame) -> pd.Index:
    names = [name or None for name in labels.columns]
    levels = [labels.to_series(i).to_list() for i in range(labels.width)]
    if labels.width == 1:
        return pd.Index(levels[0], name=names[0], dtype=None if levels[0] else object)
    return pd.MultiIndex.from_arrays(levels, names=names)
