"""Chunk-averaged time plots (``time_average_duration``, the weekly 'w' variants): one point per chunk, chunks
restart at each time block (timeline break) and period, one gap row separates two blocks, a point with no
neighbour in its block is drawn with a marker, a stack is drawn as one bar per chunk, and the time axis spans the
rows drawn.

Expected values are derived by hand from the fixtures below.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.orchestrator import prepare_plot_data
from flextool.plot_outputs.plan import build_figure_from_plan, compute_live_plan, load_plot_plan, save_plot_plan
from flextool.plot_outputs.plot_lines import ISOLATED_POINT_MARKERSIZE, isolated_points

#: Period p1: two time blocks of uneven length, t01-t05 and t06-t08 (a break at t06); period p2: t01-t03.
#: Node n1 is 1..8 in p1 and 100, 200, 300 in p2; node n2 is ten times n1.
_ROWS = [("p1", f"t0{i}") for i in range(1, 9)] + [("p2", f"t0{i}") for i in range(1, 4)]
_N1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 100.0, 200.0, 300.0]
_BREAKS = pd.MultiIndex.from_tuples([("p1", "t06")], names=["period", "time"])

#: Chunks of 2 steps, restarting at the break and at the new period:
#: p1 block 1: (t01, t02) -> 1.5, (t03, t04) -> 3.5, (t05) -> 5;  p1 block 2: (t06, t07) -> 6.5, (t08) -> 8;
#: p2: (t01, t02) -> 150, (t03) -> 300.  Each chunk is labelled with its first step; one empty gap row (labelled
#: as the row before it) goes before the break t06.  The period change is not a break: no gap there.
_EXPECTED_LABELS = [("p1", "t01"), ("p1", "t03"), ("p1", "t05"), ("p1", "t05"), ("p1", "t06"), ("p1", "t08"),
                    ("p2", "t01"), ("p2", "t03")]
_EXPECTED_N1 = [1.5, 3.5, 5.0, np.nan, 6.5, 8.0, 150.0, 300.0]


def _frame() -> pd.DataFrame:
    index = pd.MultiIndex.from_tuples(_ROWS, names=["period", "time"])
    n1 = np.array(_N1)
    return pd.DataFrame({"n1": n1, "n2": 10 * n1}, index=index).rename_axis(columns="node")


def _column(df: pd.DataFrame, node: str) -> np.ndarray:
    return df.loc[:, df.columns.get_level_values("node") == node].to_numpy().ravel()


def _cfg() -> PlotConfig:
    return PlotConfig(map_dimensions_for_plots=["dt_e", "til"], time_average_duration="2")


def test_chunks_restart_at_breaks_and_periods_with_one_gap_row() -> None:
    plan = compute_live_plan(_frame(), _cfg(), "chunks", _BREAKS)
    df = plan.processed_df
    assert list(df.index) == _EXPECTED_LABELS
    np.testing.assert_allclose(_column(df, "n1"), _EXPECTED_N1)
    np.testing.assert_allclose(_column(df, "n2"), 10 * np.array(_EXPECTED_N1))


def test_time_only_rows_chunk_per_block() -> None:
    """Rows with only a time level (one period): the break is matched on time."""
    df = _frame().loc["p1"]
    cfg = PlotConfig(map_dimensions_for_plots=["t_e", "il"], time_average_duration="2")
    plan = compute_live_plan(df, cfg, "chunks", _BREAKS)
    out = plan.processed_df
    assert list(out.index.get_level_values("time")) == ["t01", "t03", "t05", "t05", "t06", "t08"]
    np.testing.assert_allclose(_column(out, "n1"), _EXPECTED_N1[:6])


def test_chunk_plot_draws_every_chunk_on_its_own_time_axis() -> None:
    """The drawn lines hold one point per chunk and the time axis spans the chunks, not the plot_rows window
    of the hourly plots (which only cut the hourly rows)."""
    figs, _ = prepare_plot_data(_frame(), _cfg(), "chunks", plot_rows=(0, 339), break_times=_BREAKS)
    ax = figs[0][1].axes[0]
    lines = {ln.get_label(): np.asarray(ln.get_ydata(), dtype=float) for ln in ax.get_lines()}
    np.testing.assert_allclose(lines["n1"], _EXPECTED_N1)
    assert ax.get_xlim()[1] < len(_EXPECTED_N1)
    # The gap row's tick (a repeat of t05) is not labelled again.
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels.count("t05") <= 1


def _week_plot(n_steps: int, break_steps: list[int]):
    """One node with value = step number 1..n_steps in period p1 (steps t01..), breaks before *break_steps*;
    chunks of 2 steps.  Returns the drawn n1 line."""
    times = [f"t{i:02d}" for i in range(1, n_steps + 1)]
    index = pd.MultiIndex.from_tuples([("p1", t) for t in times], names=["period", "time"])
    df = pd.DataFrame({"n1": np.arange(1.0, n_steps + 1)}, index=index).rename_axis(columns="node")
    breaks = pd.MultiIndex.from_tuples([("p1", f"t{i:02d}") for i in break_steps], names=["period", "time"])
    figs, _ = prepare_plot_data(df, _cfg(), "weeks", plot_rows=(0, 339), break_times=breaks)
    (line,) = figs[0][1].axes[0].get_lines()
    return line


def test_blocks_of_one_chunk_are_marked_points_without_a_joining_line() -> None:
    # Blocks t01-t02 and t03-t04: one chunk each, 1.5 and 3.5, with one gap row between them.
    line = _week_plot(4, [3])
    np.testing.assert_allclose(np.asarray(line.get_ydata(), dtype=float), [1.5, np.nan, 3.5])
    assert line.get_marker() == "o"
    assert line.get_markersize() == ISOLATED_POINT_MARKERSIZE
    assert list(line.get_markevery()) == [0, 2]


def test_a_block_of_several_chunks_is_a_line_without_markers() -> None:
    # One block t01-t06: chunks 1.5, 3.5, 5.5 joined by the line.
    line = _week_plot(6, [])
    np.testing.assert_allclose(np.asarray(line.get_ydata(), dtype=float), [1.5, 3.5, 5.5])
    assert line.get_marker() in ("None", "", None)


def test_mixed_blocks_mark_only_the_single_chunk_block() -> None:
    # Blocks t01-t04 (1.5, 3.5), t05-t06 (5.5), t07-t10 (7.5, 9.5); a gap row before t05 and t07.
    line = _week_plot(10, [5, 7])
    np.testing.assert_allclose(np.asarray(line.get_ydata(), dtype=float),
                               [1.5, 3.5, np.nan, 5.5, np.nan, 7.5, 9.5])
    assert list(line.get_markevery()) == [3]


def test_isolated_points_counts_the_ends_of_the_series() -> None:
    # Position 0 has no left neighbour and an empty right one; position 5 has no right neighbour.
    y = [1.0, np.nan, 2.0, 3.0, np.nan, 4.0]
    assert isolated_points(y).tolist() == [0, 5]
    assert isolated_points([7.0]).tolist() == [0]
    assert isolated_points([np.nan, np.nan]).tolist() == []


# ---------------------------------------------------------------------------
#  Chunk-averaged stack plots: one stacked bar per chunk
# ---------------------------------------------------------------------------

#: Period p1, three time blocks of 4 steps (breaks at t11 and t21); chunks of 2 steps -> 2 consecutive chunks per
#: block.  Unit "a" produces the step's number (1, 2, 3, 4 / 11..14 / 21..24); unit "b" consumes 1 every step.
_STACK_TIMES = ["t01", "t02", "t03", "t04", "t11", "t12", "t13", "t14", "t21", "t22", "t23", "t24"]
_STACK_BREAKS = pd.MultiIndex.from_tuples([("p1", "t11"), ("p1", "t21")], names=["period", "time"])
#: Rows drawn: chunk, chunk, gap, chunk, chunk, gap, chunk, chunk -> bars at x = 0, 1, 3, 4, 6, 7.
_BAR_X = [0, 1, 3, 4, 6, 7]
#: Chunk means of "a": (1 + 2) / 2, (3 + 4) / 2, (11 + 12) / 2, (13 + 14) / 2, (21 + 22) / 2, (23 + 24) / 2.
_BAR_A = [1.5, 3.5, 11.5, 13.5, 21.5, 23.5]


def _stack_frame() -> pd.DataFrame:
    index = pd.MultiIndex.from_tuples([("p1", t) for t in _STACK_TIMES], names=["period", "time"])
    a = np.array([float(t[1:]) for t in _STACK_TIMES])
    return pd.DataFrame({"a": a, "b": -np.ones(len(a))}, index=index).rename_axis(columns="unit")


def _stack_cfg(chunk: str = "2") -> PlotConfig:
    return PlotConfig(map_dimensions_for_plots=["dt_e", "tis"], time_average_duration=chunk)


def _bars(ax) -> dict[str, list]:
    """(x centre, width, bottom, height, edge line width) of each bar, per legend label."""
    out: dict[str, list] = {}
    for container in ax.containers:
        out[container.get_label()] = [
            (r.get_x() + r.get_width() / 2, r.get_width(), r.get_y(), r.get_height(), r.get_linewidth())
            for r in container.patches]
    return out


def _check_stack_bars(ax) -> None:
    bars = _bars(ax)
    assert set(bars) == {"a", "b"}
    a, b = bars["a"], bars["b"]
    assert [x for x, *_ in a] == _BAR_X
    np.testing.assert_allclose([h for *_, h, _lw in a], _BAR_A)
    assert all(bottom == 0 for _x, _w, bottom, _h, _lw in a)
    # The consumption stacks downward from zero, separately from the production.
    assert [x for x, *_ in b] == _BAR_X
    np.testing.assert_allclose([h for *_, h, _lw in b], [-1.0] * 6)
    # Width 1: the bars of one block touch (x 0 ends at 0.5 where x 1 starts); the gap rows x 2 and x 5 stay
    # empty between the blocks.  No edge lines.
    assert all(w == 1.0 and lw == 0 for _x, w, _b, _h, lw in a + b)
    # The time axis spans exactly the 8 drawn rows.
    assert ax.get_xlim() == pytest.approx((-0.5, 7.5))
    assert not ax.collections  # no areas


def test_chunked_stack_is_drawn_as_touching_bars_with_gaps_between_blocks() -> None:
    figs, _ = prepare_plot_data(_stack_frame(), _stack_cfg(), "stack", plot_rows=(0, 167),
                                break_times=_STACK_BREAKS)
    _check_stack_bars(figs[0][1].axes[0])


def test_chunked_stack_plan_draws_bars_after_a_save_and_load(tmp_path) -> None:
    """The viewer's path: a saved plan keeps the bars, and a window longer than the data does not widen the
    axis."""
    plan = compute_live_plan(_stack_frame(), _stack_cfg(), "stack", _STACK_BREAKS)
    assert plan.chart_type == "stack" and plan.time_bars
    save_plot_plan(plan, tmp_path, "stack_table", "chunks")
    loaded = load_plot_plan(tmp_path, "stack_table", "chunks")
    assert loaded is not None and loaded.time_bars
    fig = build_figure_from_plan(loaded, 0, plot_rows=(0, 445))
    _check_stack_bars(fig.axes[0])


def test_hourly_stack_stays_an_area() -> None:
    cfg = PlotConfig(map_dimensions_for_plots=["dt_e", "tts"])
    plan = compute_live_plan(_stack_frame(), cfg, "stack", _STACK_BREAKS)
    assert not plan.time_bars
    fig = build_figure_from_plan(plan, 0, plot_rows=(0, 167))
    assert fig.axes[0].collections and not fig.axes[0].containers


def test_chunk_mean_counts_only_the_steps_present() -> None:
    """Weekly chunks (168 steps) over a 3-day block (72 steps, values 1..72) and an 8-day block (192 steps, values
    1001..1192): each chunk is the mean of the steps it has, never padded to a week."""
    times = [f"t{i:04d}" for i in range(1, 73)] + [f"t{i:04d}" for i in range(2001, 2193)]
    values = np.concatenate([np.arange(1.0, 73.0), np.arange(1001.0, 1193.0)])
    index = pd.MultiIndex.from_tuples([("p1", t) for t in times], names=["period", "time"])
    df = pd.DataFrame({"a": values}, index=index).rename_axis(columns="unit")
    breaks = pd.MultiIndex.from_tuples([("p1", "t2001")], names=["period", "time"])
    plan = compute_live_plan(df, _stack_cfg("168"), "stack", breaks)
    out = plan.processed_df
    # 3-day block: mean(1..72) = 36.5.  8-day block: mean(1001..1168) = 1084.5, then the 24 remaining steps
    # mean(1169..1192) = 1180.5.  One gap row before the second block.
    assert list(out.index.get_level_values("time")) == ["t0001", "t0001", "t2001", "t2169"]
    np.testing.assert_allclose(out.to_numpy().ravel(), [36.5, np.nan, 1084.5, 1180.5])
