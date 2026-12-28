"""Between the pandas tables of the modules that still calculate in pandas and :class:`~flextool.result_table.ResultTable`.

:func:`from_pandas` goes when the last ``out_*`` and ``calc_*`` module returns result tables, :func:`to_pandas` with the Excel
and the results database writers.  No new user of either.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from flextool.result_table import ResultTable


def index_labels(index: pd.Index, prefix: "str | None" = None) -> pl.DataFrame:
    """The labels of *index* as text, one column per level; a missing label is "".  A level without a name is "", with *prefix*
    ``<prefix>_<i>``.  A level name used twice raises ``ValueError``."""
    names = [str(n) if n is not None else "" if prefix is None else f"{prefix}_{i}" for i, n in enumerate(index.names)]
    if len(set(names)) != len(names):
        raise ValueError(f"a result table with two levels of the same name: {names}")
    if isinstance(index, pd.MultiIndex):
        parts = list(zip(index.levels, index.codes, strict=True))
    else:
        codes, labels = pd.factorize(index)
        parts = [(labels, codes)]
    texts = {}
    for name, (labels, codes) in zip(names, parts, strict=True):
        known = pl.Series([str(label) for label in labels.tolist()], dtype=pl.String)
        places = pl.Series(codes, dtype=pl.Int64)
        texts[name] = (known.gather(places.replace(-1, None)).fill_null("") if (codes < 0).any() and len(known)
                       else known.gather(places) if len(known) else pl.Series([""] * len(codes), dtype=pl.String))
    return pl.DataFrame(texts)


def from_pandas(table: "pd.DataFrame | pd.Series | pd.Index | ResultTable", name: str = "") -> ResultTable:
    """The result table *table*, called *name*: a frame (one with a text in a cell is a text table), a Series (a total per row) or
    an Index (a set)."""
    if isinstance(table, ResultTable):
        return table
    if isinstance(table, pd.Index):
        return ResultTable.set_of(index_labels(table), name)
    if isinstance(table, pd.Series):
        return ResultTable.total(index_labels(table.index), pl.Series(table.to_numpy(dtype=float)), name)
    if any(isinstance(cell, str) for i in range(table.shape[1]) if not pd.api.types.is_numeric_dtype(table.dtypes.iloc[i])
           for cell in table.iloc[:, i]):
        cells = {f"c{i}": pl.Series([None if pd.isna(cell) else cell for cell in table.iloc[:, i]], dtype=pl.String) for i in range(table.shape[1])}
        return ResultTable(index_labels(table.index), index_labels(table.columns), pl.DataFrame(cells), name)
    matrix = np.ascontiguousarray(table.to_numpy(dtype=float).T)
    return ResultTable.of_matrix(index_labels(table.index), index_labels(table.columns), matrix, name)


def to_pandas(table: ResultTable) -> "pd.DataFrame | pd.Series | pd.Index":
    """*table* as :func:`from_pandas` takes it."""
    rows = _index(table.rows)
    if table.is_set:
        return rows
    if table.is_total:
        return pd.Series(table.values["c0"].to_numpy(), index=rows)
    values = table.values.to_numpy() if table.values.width else np.empty((len(rows), 0))
    return pd.DataFrame(values, index=rows, columns=_index(table.columns))


def _index(labels: pl.DataFrame) -> pd.Index:
    names = [name or None for name in labels.columns]
    levels = [labels.to_series(i).to_list() for i in range(labels.width)]
    if labels.width == 1:
        return pd.Index(levels[0], name=names[0], dtype=None if levels[0] else object)
    return pd.MultiIndex.from_arrays(levels, names=names)
