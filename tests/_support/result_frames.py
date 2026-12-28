"""pandas on the test side of the result tables: a test writes its inputs as pandas frames and checks the results as such, whether or
not the module it tests still works in pandas.

``table`` / ``tables`` make the :class:`~flextool.result_table.ResultTable` that a converted module takes, ``frame`` /
``frames`` turn what it returns into a DataFrame, Series (a total per row) or Index (a set).
"""
from __future__ import annotations

import pandas as pd

from flextool.plot_outputs import long_table as _plots
from flextool.process_outputs._pandas_bridge import from_pandas as table
from flextool.process_outputs._pandas_bridge import index_labels as labels
from flextool.process_outputs._pandas_bridge import to_pandas as frame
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
