"""Chunk-averaged time plots (``time_average_duration``, the weekly 'w' variants): one point per chunk, chunks
restart at each time block (timeline break) and period, and no gap rows go between the chunks.

Expected values are derived by hand from the fixture below.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.orchestrator import prepare_plot_data
from flextool.plot_outputs.plan import compute_live_plan

#: Period p1: two time blocks of uneven length, t01-t05 and t06-t08 (a break at t06); period p2: t01-t03.
#: Node n1 is 1..8 in p1 and 100, 200, 300 in p2; node n2 is ten times n1.
_ROWS = [("p1", f"t0{i}") for i in range(1, 9)] + [("p2", f"t0{i}") for i in range(1, 4)]
_N1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 100.0, 200.0, 300.0]
_BREAKS = pd.MultiIndex.from_tuples([("p1", "t06")], names=["period", "time"])

#: Chunks of 2 steps, restarting at the break and at the new period:
#: p1 block 1: (t01, t02) -> 1.5, (t03, t04) -> 3.5, (t05) -> 5;  p1 block 2: (t06, t07) -> 6.5, (t08) -> 8;
#: p2: (t01, t02) -> 150, (t03) -> 300.  Each chunk is labelled with its first step.
_EXPECTED_LABELS = [("p1", "t01"), ("p1", "t03"), ("p1", "t05"), ("p1", "t06"), ("p1", "t08"),
                    ("p2", "t01"), ("p2", "t03")]
_EXPECTED_N1 = [1.5, 3.5, 5.0, 6.5, 8.0, 150.0, 300.0]


def _frame() -> pd.DataFrame:
    index = pd.MultiIndex.from_tuples(_ROWS, names=["period", "time"])
    n1 = np.array(_N1)
    return pd.DataFrame({"n1": n1, "n2": 10 * n1}, index=index).rename_axis(columns="node")


def _column(df: pd.DataFrame, node: str) -> np.ndarray:
    return df.loc[:, df.columns.get_level_values("node") == node].to_numpy().ravel()


def _cfg() -> PlotConfig:
    return PlotConfig(map_dimensions_for_plots=["dt_e", "til"], time_average_duration="2")


def test_chunks_restart_at_breaks_and_periods_without_gap_rows() -> None:
    plan = compute_live_plan(_frame(), _cfg(), "chunks", _BREAKS)
    df = plan.processed_df
    assert list(df.index) == _EXPECTED_LABELS
    assert not df.isna().any().any()
    np.testing.assert_allclose(_column(df, "n1"), _EXPECTED_N1)
    np.testing.assert_allclose(_column(df, "n2"), 10 * np.array(_EXPECTED_N1))


def test_time_only_rows_chunk_per_block() -> None:
    """Rows with only a time level (one period): the break is matched on time."""
    df = _frame().loc["p1"]
    cfg = PlotConfig(map_dimensions_for_plots=["t_e", "il"], time_average_duration="2")
    plan = compute_live_plan(df, cfg, "chunks", _BREAKS)
    out = plan.processed_df
    assert list(out.index.get_level_values("time")) == ["t01", "t03", "t05", "t06", "t08"]
    assert not out.isna().any().any()
    np.testing.assert_allclose(_column(out, "n1"), _EXPECTED_N1[:5])


def test_chunk_plot_draws_every_chunk_on_its_own_time_axis() -> None:
    """The drawn lines hold one point per chunk and the time axis spans the chunks, not the plot_rows window
    of the hourly plots (which only cut the hourly rows)."""
    figs, _ = prepare_plot_data(_frame(), _cfg(), "chunks", plot_rows=(0, 339), break_times=_BREAKS)
    ax = figs[0][1].axes[0]
    lines = {ln.get_label(): np.asarray(ln.get_ydata(), dtype=float) for ln in ax.get_lines()}
    np.testing.assert_allclose(lines["n1"], _EXPECTED_N1)
    assert ax.get_xlim()[1] < len(_EXPECTED_N1)
