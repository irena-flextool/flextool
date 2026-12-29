"""A result table read from its parquet file for the plots (``plot_outputs.long_table.read_wide_table``)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests._support.result_frames import write_lean_parquet
from flextool.plot_outputs import long_table as plots
from flextool.plot_outputs.long_table import read_wide_table
from tests._support.result_frames import plot_table


def _read(tmp_path: Path, df: pd.DataFrame, **options):
    write_lean_parquet(df, tmp_path / "rk.parquet", **options)
    return read_wide_table(tmp_path / "rk.parquet")


def test_the_file_gives_the_table_of_the_run(tmp_path: Path) -> None:
    """Number labels are text as Python writes them (0.00001 is ``1e-05``), an empty cell stays a cell, and the levels have
    their names; the same table for the plots as from the pandas table itself, with NaN for the empty cell."""
    df = pd.DataFrame({("a", 1e-05): [1.0, float("nan")], ("b", 2.0): [3, 4]},
                      index=pd.MultiIndex.from_tuples([("p2", 10), ("p10", 2)], names=["period", None]))
    df.columns = df.columns.set_names(["unit", "size"])
    table = _read(tmp_path, df)
    assert table.rows.columns == ["period", "level_1"] and table.columns.columns == ["unit", "size"]
    assert table.rows.rows() == [("p2", "10"), ("p10", "2")]
    assert table.columns.rows() == [("a", "1e-05"), ("b", "2.0")]
    assert table.values.rows() == [(1.0, 3.0), (None, 4.0)]
    of_file, of_run = plots.plot_table(table), plot_table(df)
    assert of_file.rows.equals(of_run.rows) and of_file.columns.equals(of_run.columns)
    np.testing.assert_array_equal(of_file.values, [[1, np.nan], [3, 4]])        # a line per column
    np.testing.assert_array_equal(of_run.values, of_file.values)


def test_a_table_without_columns_or_rows_is_empty(tmp_path: Path) -> None:
    index = pd.Index(["p1", "p2"], name="period")
    for df in (pd.DataFrame(index=index, columns=pd.MultiIndex.from_tuples([], names=["unit", "node"])),
               pd.DataFrame({("a", "n"): [1.0, 2.0]}, index=index).rename_axis(columns=["unit", "node"]).iloc[:0]):
        assert plots.plot_table(_read(tmp_path, df)).is_empty


def test_a_set_has_nothing_to_plot(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no columns of numbers"):
        _read(tmp_path, pd.DataFrame({"scenario": ["A"], "group": ["g"]}), index=False)
