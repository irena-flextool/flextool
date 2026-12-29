"""From the pandas tables of the modules that read the results of the solves (``read_*``, ``drop_levels``) to
:class:`~flextool.result_table.ResultTable`: :class:`Tables` gives the calculations and the output functions the parameters, sets and
variables as result tables.  All of it goes when these modules give result tables themselves.  No new user.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from flextool.result_table import ResultTable


def index_labels(index: "pd.Index | pl.DataFrame") -> pl.DataFrame:
    """The labels of *index* (a frame of labels as it is) as text, one column per level; a missing label is "", and so is the
    name of a level without one.  A level name used twice raises ``ValueError``."""
    if isinstance(index, pl.DataFrame):
        return index
    names = [str(n) if n is not None else "" for n in index.names]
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
    if any(isinstance(cell, str) for i, kind in enumerate(table.dtypes) if not pd.api.types.is_numeric_dtype(kind) for cell in table.iloc[:, i]):
        cells = {f"c{i}": pl.Series([None if pd.isna(cell) else cell for cell in table.iloc[:, i]], dtype=pl.String) for i in range(table.shape[1])}
        return ResultTable(index_labels(table.index), index_labels(table.columns), pl.DataFrame(cells), name)
    matrix = np.ascontiguousarray(table.to_numpy(dtype=float).T)
    return ResultTable.of_matrix(index_labels(table.index), index_labels(table.columns), matrix, name)


class Tables:
    """The attributes of the namespace *source* (``par``, ``s`` or ``v``) as the calculations and the output functions take them, each made when
    it is first asked for: a pandas table or series is a :class:`ResultTable`, a set the polars frame of its labels, a
    frame without named levels (a long list: entity, line, value) a polars frame.  Anything else is as it is."""

    def __init__(self, source) -> None:
        self._source = source

    def __dir__(self) -> list[str]:
        return sorted({*dir(self._source), *vars(self)})

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        value = _as_polars(getattr(self._source, name), name)
        setattr(self, name, value)
        return value


def _as_polars(value, name: str):
    if isinstance(value, pd.Index):
        return index_labels(value)
    if isinstance(value, pd.DataFrame) and value.shape[1] and value.columns.names == [None] and value.index.names == [None]:
        return pl.DataFrame([pl.Series(c, value[c].to_numpy() if pd.api.types.is_numeric_dtype(value[c]) else value[c].astype(str).tolist())
                             for c in value.columns])
    return from_pandas(value, name) if isinstance(value, (pd.DataFrame, pd.Series)) else value
