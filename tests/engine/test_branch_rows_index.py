"""The ``stochastic_branches`` rows indexed once per solve (``solve/_stochastic.BranchRows``, ``RealizedTimes``): a
rolling stochastic solve's rolls look their own rows up instead of rescanning every roll's rows (an hourly rolling
year has 8760 roll starts, each with its forecasts).  Rows are ``(period, branch, analysis time, realized,
weight)``; expected values by hand from the rows.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from types import SimpleNamespace

import pytest

from flextool.engine.input._solve_state import ActiveTimeEntry, FlexToolConfigError
from flextool.engine.solve._stochastic import (BranchRows, RealizedTimes, StochasticSolver, fan_start,
                                               realized_branch_rows)


def _steps(names: list[str]) -> list[ActiveTimeEntry]:
    return [ActiveTimeEntry(timestep=t, index=i, duration=1.0) for i, t in enumerate(names)]


def test_fan_start_is_the_first_active_step_a_row_starts_at() -> None:
    """Rows start at p1 t03, p2 t01 and p1 t05.  Active p1 t01-t04, p2 t01-t02: p1 is walked first, t03 is the first
    step with a row.  Active p1 t01-t02 only reaches p2's t01.  Neither period at a row's step: no fan."""
    rows = BranchRows([("p1", "a", "t03", "no", "1"), ("p2", "a", "t01", "no", "1"), ("p1", "b", "t05", "no", "1")])
    assert fan_start(rows, {"p1": _steps(["t01", "t02", "t03", "t04"]), "p2": _steps(["t01", "t02"])}) == ("p1", "t03")
    assert fan_start(rows, {"p1": _steps(["t01", "t02"]), "p2": _steps(["t01", "t02"])}) == ("p2", "t01")
    assert fan_start(rows, {"p1": _steps(["t01"]), "p3": _steps(["t01"])}) is None


def test_realized_branch_rows_read_the_period_start_then_the_fan_start() -> None:
    """p1 and p2 have a realized: yes row at their first step (r, r2); p3 has none and reads the one of the fan start
    (p1, t01): r.  Two realized: yes rows at one start raise."""
    rows = BranchRows([("p1", "r", "t01", "yes", "1"), ("p1", "a", "t01", "no", "1"),
                       ("p2", "r2", "t01", "yes", "1")])
    active = {p: _steps(["t01", "t02"]) for p in ("p1", "p2", "p3")}
    assert realized_branch_rows(rows, active, ("p1", "t01")) == [("p1", "r"), ("p2", "r2"), ("p3", "r")]
    assert realized_branch_rows(rows, active, None) == [("p1", "r"), ("p2", "r2")]
    twice = BranchRows([("p1", "r", "t01", "yes", "1"), ("p1", "q", "t01", "yes", "1")])
    with pytest.raises(FlexToolConfigError, match="at most one realized branch"):
        realized_branch_rows(twice, {"p1": _steps(["t01"])}, None)


def test_realized_times_nearest_first_the_earlier_on_a_tie() -> None:
    """Timeline p1 t1-t6; realized: yes rows at t1, t3, t4 and t6, a forecast at t2 and a row off the timeline.
    From t4 (position 3): t4 (0), t3 (1), t6 (2), t1 (3).  From t2 (position 1): t1 and t3 are both 1 away, the
    earlier first; then t4 (2), t6 (4).  A step name in two periods is listed once (p2 t1 after p1 t1)."""
    timeline = [("p1", f"t{i}") for i in range(1, 7)]
    info = [("p1", "r", "t1", "yes", "1"), ("p1", "r", "t3", "yes", "1"), ("p1", "r", "t4", "yes", "1"),
            ("p1", "r", "t6", "yes", "1"), ("p1", "a", "t2", "no", "1"), ("p9", "r", "t1", "yes", "1")]
    times = RealizedTimes(info, timeline)
    assert times.at(("p1", "t4")) == ["t4", "t3", "t6", "t1"]
    assert times.at(("p1", "t2")) == ["t1", "t3", "t4", "t6"]
    two = RealizedTimes([("p1", "r", "t1", "yes", "1"), ("p2", "r", "t1", "yes", "1")],
                        [("p1", "t1"), ("p1", "t2"), ("p2", "t1")])
    assert two.at(("p1", "t2")) == ["t1"]


def test_hourly_rolls_each_fan_at_their_own_start() -> None:
    """The item-249 set-up at four rolls: jump 1 h, horizon 3 h, at every roll start a realized row ``real`` and the
    forecasts a, b, c (weight 1).  Roll k fans at (p1, t_k): the label p1 keeps no active time, each forecast holds
    the roll's three steps, the realized row is metadata (period__branch) and p1's realized branch.  The forecasts
    made at t_{k+1} and t_{k+2} are the fan points of later rolls (no warning)."""
    n, horizon = 4, 3
    steps = _steps([f"t{i:02d}" for i in range(n + horizon)])
    info = [("p1", b, steps[i].timestep, "yes" if b == "real" else "no", "1")
            for i in range(n) for b in ("real", "a", "b", "c")]
    solves = [f"r_roll_{k}" for k in range(n)]
    active = {s: {"p1": steps[k:k + horizon]} for k, s in enumerate(solves)}
    realized = {s: {"p1": steps[k:k + 1]} for k, s in enumerate(solves)}
    state = SimpleNamespace(logger=logging.getLogger("test_branch_rows_index"),
                            timeline=SimpleNamespace(stochastic_timesteps=defaultdict(list)),
                            solve=SimpleNamespace(solve_modes={"r": "rolling_window"}))
    pb, sbtb, atl, _jumps, _plan, rtl, bstl, labels = StochasticSolver(state).create_stochastic_periods(
        {"r": info}, solves, {s: "r" for s in solves}, active, {s: {} for s in solves}, realized)
    for k, s in enumerate(solves):
        own = steps[k:k + horizon]
        assert pb[s] == [("p1", "p1"), ("p1", "p1_real"), ("p1", "p1_a"), ("p1", "p1_b"), ("p1", "p1_c")]
        assert sbtb[s] == [("p1_a", "a"), ("p1_b", "b"), ("p1_c", "c"), ("p1", "real")]
        assert atl[s] == {"p1_a": own, "p1_b": own, "p1_c": own}
        assert rtl[s] == {}
        assert bstl[s] == ("p1", steps[k].timestep)
        assert labels[s].labels == frozenset({"p1"}) and labels[s].realized == {"p1": steps[k:k + 1]}
        assert state.timeline.stochastic_timesteps[s] == [(f"p1_{b}", e.timestep)
                                                         for b in ("real", "a", "b", "c") for e in own]
