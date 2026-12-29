"""pandas on the test side of the result tables: a test writes its inputs as pandas frames and checks the results as such, whether or
not the module it tests still works in pandas.

``table`` / ``tables`` make the :class:`~flextool.result_table.ResultTable` that a converted module takes, ``frame`` /
``frames`` turn what it returns into a DataFrame, Series (a total per row) or Index (a set).  ``read_lean_parquet`` and
``write_lean_parquet`` read and write the parquet file of a result table as a DataFrame, without the program's own code.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from flextool.plot_outputs import long_table as _plots
from flextool.process_outputs._pandas_bridge import Tables
from flextool.process_outputs._pandas_bridge import from_pandas as table
from flextool.process_outputs._pandas_bridge import index_labels as labels
from flextool.result_table import ResultTable

__all__ = ["calculated", "frame", "frames", "given", "labels", "members", "on_frames", "output_frames", "plot_table", "plot_tables", "post_processed", "read_lean_parquet", "table",
           "tables", "write_lean_parquet"]


def given(namespace: "SimpleNamespace | None") -> Tables:
    """``par``, ``s``, ``v`` or ``r``, written with pandas frames and indexes, as an output function takes it."""
    return Tables(namespace if namespace is not None else SimpleNamespace())


def on_frames(function):
    """The output function *function* on namespaces of pandas frames: it gives ``[(frame, table name)]``."""
    def call(par, s, v, r, debug: bool = False) -> list:
        found = function(*map(given, (par, s, v, r)), debug) or []
        return [(frame(result), name) for result, name in (found if isinstance(found, list) else [found])]

    return call


def output_frames(function, par, s, v, r, debug: bool = False) -> dict[str, "pd.DataFrame | pd.Series | pd.Index"]:
    """``{table: frame}`` of the output function *function* on namespaces of pandas frames."""
    return {name: result for result, name in on_frames(function)(par, s, v, r, debug)}


def calculated(function, par, s, v, r) -> SimpleNamespace:
    """*r* with what the ``calc_*`` function *function* adds to it, on namespaces of pandas frames, as pandas frames.  What it adds to *s* is
    there too."""
    inputs, results = [given(namespace) for namespace in (par, s, v)], SimpleNamespace(**vars(given_all(r)))
    before = set(vars(results))
    function(*inputs, results)
    return SimpleNamespace(**vars(r), **{name: frame(value) if isinstance(value, ResultTable) else value
                                         for name, value in vars(results).items() if name not in before})


class Frames:
    """The namespace *source* of result tables and frames of labels as pandas frames and indexes, each made when it is read."""

    def __init__(self, source) -> None:
        self._source = source

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        value = getattr(self._source, name)
        if isinstance(value, ResultTable):
            value = frame(value)
        elif isinstance(value, pl.DataFrame):       # labels, or a long list with numbers
            labels_only = set(value.dtypes) <= {pl.String}
            value = _index(value) if labels_only else pd.DataFrame({c: value[c].to_list() for c in value.columns})
        setattr(self, name, value)
        return value


def post_processed(par, s, v) -> Frames:
    """The results ``r`` that ``post_process_results`` calculates, as pandas frames."""
    from flextool.process_outputs.process_results import post_process_results

    return Frames(post_process_results(par, s, v)[3])


def given_all(namespace: SimpleNamespace) -> SimpleNamespace:
    """The namespace *namespace* with every attribute as :func:`given` gives it."""
    read = given(namespace)
    return SimpleNamespace(**{name: getattr(read, name) for name in vars(namespace)})


def tables(results: dict) -> dict[str, ResultTable]:
    return {name: table(result, name) for name, result in results.items()}


def frames(results: dict[str, ResultTable]) -> dict[str, "pd.DataFrame | pd.Series | pd.Index"]:
    return {name: frame(result) for name, result in results.items()}


def members(df: pd.DataFrame) -> pl.DataFrame:
    """The members of a dispatch mapping (``DispatchMappings``) written as a DataFrame, the scenario as its index or a column."""
    df = df.reset_index() if df.index.name else df
    return pl.DataFrame({level: [str(label) for label in df[level]] for level in df.columns}, schema=dict.fromkeys(df.columns, pl.String))


def plot_table(df: pd.DataFrame, name: str = "a result") -> "_plots.PlotTable":
    """*df* as the plots read a result."""
    return _plots.plot_table(table(df, name))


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


def read_lean_parquet(path: str | Path) -> pd.DataFrame:
    """The result table in the file at *path* as a DataFrame with the names of its levels."""
    path_str = str(path)

    # Peek at file-level key-value metadata (cheap — reads only the footer).
    file_meta = pq.ParquetFile(path_str).metadata.metadata or {}

    if b"flextool" not in file_meta:         # written by pandas itself
        return pd.read_parquet(path_str)

    info: dict = json.loads(file_meta[b"flextool"])

    # Read all columns as a flat DataFrame (no pandas metadata to guide it).
    # pyarrow will create a default RangeIndex.
    table = pq.read_table(path_str)
    df = table.to_pandas()

    # --- Reconstruct row index ---
    idx_names: list | None = info.get("idx")
    if idx_names:
        # Map None level names to the __index_level_N__ placeholders that
        # pyarrow uses when preserve_index=True encounters unnamed levels.
        col_lookup: list[str] = []
        for i, name in enumerate(idx_names):
            if name is None:
                col_lookup.append(f"__index_level_{i}__")
            else:
                col_lookup.append(name)

        present = [c for c in col_lookup if c in df.columns]
        if present:
            df = df.set_index(present)
            # Restore the original names (including None).
            if isinstance(df.index, pd.MultiIndex):
                df.index.names = idx_names
            else:
                df.index.name = idx_names[0]

    # --- Reconstruct column MultiIndex ---
    col_level_names: list | None = info.get("col")
    if col_level_names:
        # pyarrow stores MultiIndex column names as string representations
        # of tuples — ``"('a', 'b')"`` for 2+ levels, ``"('a',)"`` for 1.
        tuples = [ast.literal_eval(c) for c in df.columns]
        df.columns = pd.MultiIndex.from_tuples(
            tuples, names=col_level_names,
        )
    else:
        # Single-level column Index — restore the ``.name`` if one was
        # recorded at write time.  Only touches files that actually carry
        # the ``col_name`` field, so older parquets are unaffected.
        single_col_name = info.get("col_name")
        if single_col_name is not None:
            df.columns.name = single_col_name

    return df


def write_lean_parquet(
    df: pd.DataFrame, path: str | Path, *, index: bool = True,
    column_metadata: "dict | None" = None, write_id: str | None = None,
    solve_labels: "dict[str, str] | None" = None,
    row_units: "dict[str, dict[str, str]] | None" = None,
) -> None:
    """*df* as FlexTool 4.8.3 and earlier wrote a result table (pyarrow; results format 2), for a test that writes the files a
    reader finds.  ``index=False``: a frame of labels.  The notes are those of ``flextool.lean_parquet.write_result_table``."""
    # Don't preserve RangeIndex as a physical column — it carries no data
    # and would create a stray ``__index_level_0__`` column without the
    # pandas metadata blob to tell the reader to drop it.
    preserve = index and not isinstance(df.index, pd.RangeIndex)
    table = pa.Table.from_pandas(df, preserve_index=preserve)

    info: dict[str, list | None] = {}

    # Record row-index level names so we can reconstruct on read.
    if preserve:
        if isinstance(df.index, pd.MultiIndex):
            info["idx"] = list(df.index.names)
        else:
            info["idx"] = [df.index.name]

    # Record column index level names.  For a MultiIndex we store the
    # full list; for a plain single-level ``Index`` we store the single
    # ``.name`` under a distinct key so the old MultiIndex reconstruction
    # path is untouched.  ``None`` names are skipped (nothing to restore).
    if isinstance(df.columns, pd.MultiIndex):
        info["col"] = list(df.columns.names)
    elif df.columns.name is not None:
        info["col_name"] = df.columns.name

    # Swap the bulky pandas blob for our compact one.
    meta = dict(table.schema.metadata or {})
    meta.pop(b"pandas", None)
    meta[b"flextool"] = json.dumps(info).encode()
    if column_metadata:
        meta[b"flextool_columns"] = json.dumps(column_metadata).encode()
    if write_id is not None:
        meta[b"flextool_write_id"] = write_id.encode()
    if solve_labels:
        meta[b"flextool_solve_labels"] = json.dumps(solve_labels).encode()
    if row_units:
        meta[b"flextool_row_units"] = json.dumps(row_units).encode()
    table = table.replace_schema_metadata(meta)

    pq.write_table(table, str(path))
