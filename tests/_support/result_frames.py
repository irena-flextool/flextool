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
from flextool.process_outputs.read_highs_solution import variable_cells
from flextool.process_outputs.roll_store import StoredRolls
from flextool.result_table import ResultTable

__all__ = ["Frames", "Rolls", "calculated", "extract_variable", "frame", "frames", "given", "given_all", "labels", "members", "on_frames", "output_frames", "plot_table", "plot_tables", "post_processed", "read_lean_parquet", "table",
           "tables", "with_types", "write_lean_parquet"]


def labels(index: "pd.Index | pl.DataFrame") -> pl.DataFrame:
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
        codes, distinct = pd.factorize(index)
        parts = [(distinct, codes)]
    texts = {}
    for name, (distinct, codes) in zip(names, parts, strict=True):
        known = pl.Series([str(label) for label in distinct.tolist()], dtype=pl.String)
        places = pl.Series(codes, dtype=pl.Int64)
        texts[name] = (known.gather(places.replace(-1, None)).fill_null("") if (codes < 0).any() and len(known)
                       else known.gather(places) if len(known) else pl.Series([""] * len(codes), dtype=pl.String))
    return pl.DataFrame(texts)


def table(result: "pd.DataFrame | pd.Series | pd.Index | ResultTable", name: str = "") -> ResultTable:
    """The result table *result*, called *name*: a frame (one with a text in a cell is a text table), a Series (a total per row) or
    an Index (a set)."""
    if isinstance(result, ResultTable):
        return result
    if isinstance(result, pd.Index):
        return ResultTable.set_of(labels(result), name)
    if isinstance(result, pd.Series):
        return ResultTable.total(labels(result.index), pl.Series(result.to_numpy(dtype=float)), name)
    if any(isinstance(cell, str) for i, kind in enumerate(result.dtypes) if not pd.api.types.is_numeric_dtype(kind) for cell in result.iloc[:, i]):
        cells = {f"c{i}": pl.Series([None if pd.isna(cell) else cell for cell in result.iloc[:, i]], dtype=pl.String) for i in range(result.shape[1])}
        return ResultTable(labels(result.index), labels(result.columns), pl.DataFrame(cells), name)
    matrix = np.ascontiguousarray(result.to_numpy(dtype=float).T)
    return ResultTable.of_matrix(labels(result.index), labels(result.columns), matrix, name)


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
        return labels(value)
    if isinstance(value, pd.DataFrame) and value.shape[1] and value.columns.names == [None] and value.index.names == [None]:
        return pl.DataFrame([pl.Series(c, value[c].to_numpy() if pd.api.types.is_numeric_dtype(value[c]) else value[c].astype(str).tolist())
                             for c in value.columns])
    return table(value, name) if isinstance(value, (pd.DataFrame, pd.Series)) else value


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
    """*r* with what the ``calc_*`` function *function* adds to it, on namespaces of pandas frames, as pandas frames."""
    inputs, results = [given(namespace) for namespace in (par, s, v)], SimpleNamespace(**vars(given_all(r)))
    before = set(vars(results))
    function(*inputs, results)
    return SimpleNamespace(**vars(r), **{name: _as_pandas(value) for name, value in vars(results).items() if name not in before})


class Frames:
    """The namespace *source* of result tables and frames of labels as pandas frames and indexes, each made when it is read."""

    def __init__(self, source) -> None:
        self._source = source

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        value = _as_pandas(getattr(self._source, name))
        setattr(self, name, value)
        return value


def with_types(result: ResultTable, kinds: "list[str]") -> "pd.DataFrame | pd.Series | pd.Index":
    """:func:`frame` of *result*, the column levels of the type ``int`` in *kinds* as whole numbers and a total named "value": what the solves
    wrote of a parameter."""
    found = frame(result)
    if isinstance(found, pd.Series):
        return found.rename("value")
    if isinstance(found, pd.DataFrame) and "int" in kinds and found.shape[1]:
        levels = [[int(x) if kind == "int" else x for x in found.columns.get_level_values(i)] for i, kind in enumerate(kinds)]
        found.columns = pd.MultiIndex.from_arrays(levels, names=found.columns.names) if len(levels) > 1 else pd.Index(levels[0], name=found.columns.name)
    return found


def extract_variable(sol, name: str, col_names, *, solve_name: str, has_time: bool = True, has_period: bool = True, trailing_col_names=(), **options) -> pd.DataFrame:
    """``variable_cells`` of a solved LP as a DataFrame: the rows ``(solve,)`` / ``(solve, period)`` / ``(solve, period, time)``."""
    cells = variable_cells(sol, name, col_names, solve_name=solve_name, has_time=has_time, has_period=has_period,
                           trailing_col_names=trailing_col_names, **options)
    levels = ["solve", *["period"] * has_period, *["time"] * (has_period and has_time)]
    rows = pl.DataFrame([[solve_name] * cells.values.shape[1], *cells.rows], schema=dict.fromkeys(levels, pl.String), orient="col")
    columns = pl.DataFrame(cells.keys, schema=dict.fromkeys((*col_names, *trailing_col_names), pl.String), orient="row")
    return pd.DataFrame(cells.values.T, index=_index(rows), columns=_index(columns), dtype=float)


class Rolls(StoredRolls):
    """The stored results of a run, its tables as pandas frames."""

    def table(self, name: str, **options) -> "pd.DataFrame | pd.Series | pd.Index | None":
        found = super().table(name, **options)
        return None if found is None else with_types(found, self._shapes[name].types)


def _as_pandas(value):
    """A result table as :func:`frame` gives it, a frame of labels as an index, a long list with numbers as a frame; anything else as it is."""
    if isinstance(value, ResultTable):
        return frame(value)
    if isinstance(value, pl.DataFrame):
        return _index(value) if set(value.dtypes) <= {pl.String} else pd.DataFrame({c: value[c].to_list() for c in value.columns})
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
