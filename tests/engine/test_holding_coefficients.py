"""The window coefficients of the max holding time (``model/core/_storage_holding.window_coefficients``) on a
hand-made step clock (no solve): the share of a step partly inside the window, the self-discharge decay, and a
walk along each storage's own state chain."""
from __future__ import annotations

import math

import polars as pl
import pytest

from flextool.engine.model import _windows
from flextool.engine.model.core._storage_holding import window_coefficients

# Three 3-h steps t1-t3 (hours 0-3, 3-6, 6-9) of period p.
CLOCK = pl.DataFrame({"d": ["p"] * 3, "t": ["t1", "t2", "t3"], "base": ["p"] * 3, "hour": [0.0, 3.0, 6.0],
                      "duration": [3.0] * 3, "end": [3.0, 6.0, 9.0]})


def _path(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={"n": pl.Utf8, "d": pl.Utf8, "t": pl.Utf8, "d_prev": pl.Utf8,
                                      "t_prev": pl.Utf8}, orient="row")


def test_share_and_decay() -> None:
    # N 4 from the end of t3 (9 h): the window (5, 9] holds t3 whole and the last hour of t2 (α = 1/3), not t1.
    # A step keeps e^{-h} of the state (h = 0.1 per step) and puts mu = 0.95 of its own flow in the state at its
    # end: a(t3, t3) = 0.95; a(t3, t2) = 1/3 · 0.95 · e^{-0.1}.
    path = _path([("S", "p", "t2", "p", "t1"), ("S", "p", "t3", "p", "t2")])
    anchors = pl.DataFrame({"n": ["S"], "d": ["p"], "t": ["t3"], "from_hour": [5.0]})
    walk = _windows.walk_back(CLOCK, path, anchors, ["n"])
    dec = pl.DataFrame({"n": ["S"] * 3, "d": ["p"] * 3, "t": ["t1", "t2", "t3"], "lnk": [-0.1] * 3,
                        "mu": [0.95] * 3})
    coef, total = window_coefficients(walk, ["n"], None, CLOCK, dec)
    got = dict(zip(coef["t_back"].to_list(), coef["a"].to_list()))
    assert got == pytest.approx({"t3": 0.95, "t2": 0.95 * math.exp(-0.1) / 3.0}, rel=1e-12)
    assert total["lnk"].to_list() == pytest.approx([-0.2])
    assert walk.first["reached"].to_list() == [True]


def test_carried_history_stops_at_the_solve_start() -> None:
    # A solve whose first step starts at 6 h continues storage S: the carried rows of S that end by 6 h are its
    # history (3-4 h and 5-6 h); a row at 6-7 h lies in the solve's own hours (an entry handed on from a solve that
    # ended later) and is left out, so it is not counted twice.
    from types import SimpleNamespace

    from flextool.engine.model.core._storage_holding import carried_history

    hist = pl.DataFrame({"node": ["S"] * 3, "period": ["p"] * 3, "start": [3.0, 5.0, 6.0], "duration": [1.0] * 3,
                         "q_in": [10.0, 20.0, 30.0], "q_out": [0.0] * 3, "baseline": [50.0] * 3})
    starts = pl.DataFrame({"n": ["S"], "period": ["p"], "first_hour": [6.0]})
    rows = carried_history(SimpleNamespace(holding_history=hist), starts, pl.DataFrame(), None)
    assert rows.sort("start").select("start", "q_in").rows() == [(3.0, 10.0), (5.0, 20.0)]


def test_each_storage_walks_its_own_chain() -> None:
    # S1 runs on from t1 through t3; S2's chain wraps at t2 (no link t2 <- t1): its window of t3 with N 9 stops at
    # t2 and does not reach the window start (the step before is no time predecessor on its chain).
    path = _path([("S1", "p", "t2", "p", "t1"), ("S1", "p", "t3", "p", "t2"), ("S2", "p", "t3", "p", "t2")])
    anchors = pl.DataFrame({"n": ["S1", "S2"], "d": ["p"] * 2, "t": ["t3"] * 2, "from_hour": [0.0, 0.0]})
    walk = _windows.walk_back(CLOCK, path, anchors, ["n"])
    members = walk.members.group_by("n").agg(pl.col("t").sort()).sort("n")
    assert members.rows() == [("S1", ["t1", "t2", "t3"]), ("S2", ["t2", "t3"])]
    assert walk.first.sort("n")["reached"].to_list() == [True, False]
