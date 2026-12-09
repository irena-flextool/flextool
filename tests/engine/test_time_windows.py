"""The time-window API (``flextool/engine/model/_windows.py``) on hand-made step clocks: window placement, the path
of a forecast, representative blocks, the sliding share and the boundary check (no solve).

Each case is a ``SimpleNamespace`` with the FlexData fields the API reads: ``step_clock`` (hours from the first
step of the timeline), ``dt``, ``dtttdt`` (the step each step continues from), ``period_branch`` and
``rp_block_first``.
"""
from __future__ import annotations

from types import SimpleNamespace

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model import _windows


def _data(steps: list[tuple], prev: list[tuple] = (), branch: list[tuple] = (), rp_first: list[tuple] = (),
          calendar: "float | None" = None, piece: "tuple | None" = None):
    """``steps``: (d, t, hour, duration); ``prev``: (d, t, d_previous, t_previous); ``branch``: (branch, period)."""
    clock = pl.DataFrame([(d, t, h, dur, calendar, piece[0] if piece else 0.0, piece[1] if piece else
                           max(s[2] + s[3] for s in steps)) for d, t, h, dur in steps],
                         schema={"d": pl.Utf8, "t": pl.Utf8, "hour": pl.Float64, "duration": pl.Float64,
                                 "calendar": pl.Float64, "piece_start": pl.Float64, "piece_end": pl.Float64},
                         orient="row")
    lag = pl.DataFrame(list(prev), schema={"d": pl.Utf8, "t": pl.Utf8, "d_previous": pl.Utf8,
                                           "t_previous_within_solve": pl.Utf8}, orient="row")
    pb = pl.DataFrame([(d, d) for d in {s[0] for s in steps}] + list(branch),
                      schema={"d_upper": pl.Utf8, "d": pl.Utf8}, orient="row")
    rp = pl.DataFrame(list(rp_first), schema={"d": pl.Utf8, "t": pl.Utf8}, orient="row") if rp_first else None
    return SimpleNamespace(step_clock=clock, dt=clock.select("d", "t"), dtttdt=lag, period_branch=pb,
                           rp_block_first=rp)


def _hourly(d: str, n: int, start: int = 0) -> tuple[list, list]:
    steps = [(d, f"t{i:02d}", float(i), 1.0) for i in range(start, start + n)]
    prev = [(d, f"t{i:02d}", d, f"t{i - 1:02d}") for i in range(start + 1, start + n)]
    return steps, prev


def _lengths(w: float, periods=("p",)) -> pl.DataFrame:
    return pl.DataFrame({"n": ["S"] * len(periods), "d": list(periods), "value": [w] * len(periods)})


def test_windows_from_the_timeline_start_and_their_first_steps() -> None:
    # 8 hourly steps t00-t07, W 3: windows [0,3) [3,6) [6,8) (the last cut by the period end), closing at t02, t05,
    # t07; their first steps t00, t03, t06.
    steps, prev = _hourly("p", 8)
    fw = _windows.fixed_windows(_data(steps, prev), _lengths(3.0), ["n"], what="w", entity="storage")
    first = fw.first.sort("t_end")
    assert first.select("t_end", "t_first", "reached").rows() == [("t02", "t00", True), ("t05", "t03", True),
                                                                   ("t07", "t06", True)]
    members = fw.members().filter(pl.col("t_end") == "t05").sort("t")
    assert members.select("t", "share").rows() == [("t03", 1.0), ("t04", 1.0), ("t05", 1.0)]


def test_a_window_follows_a_forecast_from_the_jump() -> None:
    # The jump p t00-t01 and two forecasts f1, f2 with t02-t03 that continue from p t01; W 4: one window per
    # forecast, closing at (f, t03), its first step p t00 (shared).
    jump, prev = _hourly("p", 2)
    steps, lag = list(jump), list(prev)
    for f in ("f1", "f2"):
        s, p = _hourly(f, 2, start=2)
        steps += s
        lag += p + [(f, "t02", "p", "t01")]
    data = _data(steps, lag, branch=[("f1", "p"), ("f2", "p")])
    fw = _windows.fixed_windows(data, _lengths(4.0, ("p", "f1", "f2")), ["n"], what="w", entity="storage")
    assert sorted(fw.first.select("d_end", "t_end", "d_first", "t_first").rows()) == [
        ("f1", "t03", "p", "t00"), ("f2", "t03", "p", "t00")]
    assert sorted(fw.members().filter(pl.col("d_end") == "f1").select("d", "t").rows()) == [
        ("f1", "t02"), ("f1", "t03"), ("p", "t00"), ("p", "t01")]


def test_representative_blocks_hold_their_own_windows() -> None:
    # Two adjacent representative blocks t00-t03 and t04-t07 (no gap in the timeline), W 8: each block is its own
    # window (closing at t03 and t07, first steps t00 and t04).
    steps, prev = _hourly("p", 8)
    fw = _windows.fixed_windows(_data(steps, prev, rp_first=[("p", "t00"), ("p", "t04")]), _lengths(8.0), ["n"],
                                what="w", entity="storage")
    assert sorted(fw.first.select("t_end", "t_first", "reached").rows()) == [("t03", "t00", True),
                                                                             ("t07", "t04", True)]


def test_calendar_windows_start_at_midnight() -> None:
    # The timeline starts at 06:00 of a Monday (calendar origin 6 h after Monday 00:00); W 24: the first window is
    # 06:00-24:00 (steps t00-t17, 18 h), the next starts at t18.
    steps, prev = _hourly("p", 30)
    fw = _windows.fixed_windows(_data(steps, prev, calendar=6.0), _lengths(24.0), ["n"], what="w", entity="storage")
    assert fw.first.sort("t_end").select("t_end", "t_first").rows() == [("t17", "t00"), ("t29", "t18")]


def test_sliding_share_of_a_partly_covered_step() -> None:
    # 3-h steps at 0, 3, 6; from the end of the step at 6 (9 h) back 4 h: the step at 6 whole, a third of the step
    # at 3 (its hour 5-6), not the step at 0.
    steps = [("p", "a", 0.0, 3.0), ("p", "b", 3.0, 3.0), ("p", "c", 6.0, 3.0)]
    data = _data(steps, [("p", "b", "p", "a"), ("p", "c", "p", "b")])
    clk = _windows.clock(data)
    walk = _windows.walk_back(clk, _windows.time_path(data, clk),
                              pl.DataFrame({"n": ["S"], "d": ["p"], "t": ["c"], "from_hour": [5.0]}), ["n"])
    assert sorted(walk.members.select("t", "share").rows()) == [("b", pytest.approx(1 / 3)), ("c", 1.0)]


def test_a_roll_must_see_each_piece_of_a_window_cut_by_a_gap() -> None:
    # Hourly steps 0-5 (piece 0-6) and 12-15 of a piece 12-18 that a later roll continues, W 24: the 0-24 window is
    # cut into [0, 6) and [12, 18), both of key 0.  The roll realises t00-t13: it sees the end of [0, 6) but not of
    # [12, 18), a part of which it realises: an error naming the second piece, in a roll that does not close its
    # solve; none in the roll that closes it.
    rows = ([("p", f"t{h:02d}", float(h), 1.0, None, 0.0, 6.0) for h in range(6)]
            + [("p", f"t{h:02d}", float(h), 1.0, None, 12.0, 18.0) for h in range(12, 16)])
    clock = pl.DataFrame(rows, schema={"d": pl.Utf8, "t": pl.Utf8, "hour": pl.Float64, "duration": pl.Float64,
                                       "calendar": pl.Float64, "piece_start": pl.Float64, "piece_end": pl.Float64},
                         orient="row")
    prev = [("p", f"t{h:02d}", "p", f"t{h - 1:02d}") for h in (*range(1, 6), *range(13, 16))]
    lag = pl.DataFrame(prev, schema={"d": pl.Utf8, "t": pl.Utf8, "d_previous": pl.Utf8,
                                     "t_previous_within_solve": pl.Utf8}, orient="row")
    done = pl.DataFrame({"period": ["p"] * 8, "step": [f"t{h:02d}" for h in (*range(6), 12, 13)]})
    data = SimpleNamespace(step_clock=clock, dt=clock.select("d", "t"), dtttdt=lag, period_branch=None,
                           rp_block_first=None, realized_dispatch=done, solve_is_rolling=True, roll_closes_solve=False)
    fw = _windows.fixed_windows(data, _lengths(24.0), ["n"], what="w", entity="storage")
    unseen = _windows.unseen_windows(data, _lengths(24.0), ["n"], fw, what="w", entity="storage")
    assert unseen.select("w_key", "w_start", "w_end").rows() == [(0.0, 12.0, 18.0)]
    with pytest.raises(FlexToolConfigError, match=r"storage 'S': roll 'r' of a rolling solve realises a part of its "
                                                  r"w window from 12 to 18 h"):
        _windows.check_rolls_see_windows(data, unseen, "n", what="w", entity="storage", solve="r")
    data.roll_closes_solve = True
    _windows.check_rolls_see_windows(data, unseen, "n", what="w", entity="storage", solve="r")


def test_a_boundary_inside_a_step_is_an_error() -> None:
    steps = [("p", "a", 0.0, 3.0), ("p", "b", 3.0, 3.0)]
    with pytest.raises(FlexToolConfigError, match="storage 'S': w 4 h puts a window boundary inside the time step 'b'"):
        _windows.fixed_windows(_data(steps, [("p", "b", "p", "a")]), _lengths(4.0), ["n"], what="w",
                               entity="storage")
