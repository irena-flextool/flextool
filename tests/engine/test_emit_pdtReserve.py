"""``pdtReserve_upDown_group`` (the reservation of every reserve group on the solve's steps) and the active reserve
relationships derived from it.  Expected values by hand, from the order of the sources: the forecast of the branch (a
group with ``include_stochastics``) or of the realized branch, then the time map, the constant, 0.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from flextool.engine.preprocess.emit._reserve_sets import (
    derive_pdtReserve_upDown_group,
    emit_process_reserve_upDown_node_active,
)

INP, SDD = Path("input"), Path("solve_data")
GROUP = ["reserve", "upDown", "group"]


def _put(provider: FlexDataProvider, key: str, columns: list[str], rows: list[tuple]) -> None:
    provider.put(key, pl.DataFrame(rows, schema=columns, orient="row"))


def _forecasts(group: str, realized: list[float], realized_t3: float, high: float, low: float) -> list[tuple]:
    """The realized branch made at t1 (for t1, t2) and at t3, and the two forecasts made at t3."""
    key = ("r", "up", group, "reservation")
    return [(*key, "real", "t1", "t1", realized[0]), (*key, "real", "t1", "t2", realized[1]),
            (*key, "real", "t3", "t3", realized_t3), (*key, "high", "t3", "t3", high), (*key, "low", "t3", "t3", low)]


def test_reservation_of_each_source() -> None:
    """p1 holds t1 and t2; its forecasts p2_high and p2_low hold t3, the step where they branch out."""
    p = FlexDataProvider()
    _put(p, "solve_data/pbt_reserve__upDown__group", [*GROUP, "param", "branch", "time_start", "time", "value"], [
        *_forecasts("g1", [2.0, 2.0], 9.0, 3.0, 1.5),
        *_forecasts("g2", [4.0, 4.0], 5.0, 8.0, 6.0),
        *_forecasts("g5", [-0.0, 1.0], 1.0, 1.0, 1.0)])
    _put(p, "solve_data/pt_reserve__upDown__group", [*GROUP, "param", "time", "value"], [
        ("r", "up", "g3", "reservation", t, v) for t, v in (("t1", 6.0), ("t1", 7.0), ("t2", None), ("t3", 0.0))])
    _put(p, "input/p_reserve__upDown__group", [*GROUP, "param", "value"], [("r", "up", "g3", "reservation", 1.0)])
    _put(p, "solve_data/first_timesteps", ["period", "step"],
         [("p1", "t1"), ("p2", "t3"), ("p2_high", "t3"), ("p2_low", "t3")])
    _put(p, "solve_data/solve_branch__time_branch", ["period", "branch"],
         [("p1", "real"), ("p2", "real"), ("p2_high", "high"), ("p2_low", "low")])
    _put(p, "solve_data/period__branch", ["period", "branch"],
         [("p1", "p1"), ("p2", "p2"), ("p2", "p2_high"), ("p2", "p2_low")])
    _put(p, "solve_data/branch_time_start", ["period", "step", "read_first"],
         [(d, "t3", "fan") for d in ("p2", "p2_high", "p2_low")])
    steps = [("p1", "t1"), ("p1", "t2"), ("p2_high", "t3"), ("p2_low", "t3")]
    _put(p, "solve_data/steps_in_use", ["period", "time"], steps)
    _put(p, "solve_data/reserve__upDown__group", GROUP, [("r", "up", f"g{i}") for i in range(1, 6)])
    _put(p, "input/groupIncludeStochastics", ["group"], [("g1",), ("g5",)])
    want = {
        "g1": ["2.0", "2.0", "3.0", "1.5"],  # in a stochastic group: its own forecast in each branch period
        "g2": ["4.0", "4.0", "5.0", "5.0"],  # not in one: the realized branch
        "g3": ["7.0", "1.0", "0.0", "0.0"],  # the last of two rows; no value -> the constant; a given 0 is a value
        "g4": ["0.0", "0.0", "0.0", "0.0"],  # nothing given
        "g5": ["0.0", "1.0", "1.0", "1.0"],  # -0.0 is written as 0.0
    }
    got = derive_pdtReserve_upDown_group(INP, SDD, provider=p)
    assert got.columns == [*GROUP, "param", "period", "time", "value"]
    assert got.rows() == [("r", "up", g, "reservation", d, t, v)
                          for g, values in want.items() for (d, t), v in zip(steps, values)]


def test_relationships_of_reserves_with_a_requirement() -> None:
    """r1 is needed because one of its two groups reserves 5 MW at t2, r3 because its dynamic group has a ratio; r2
    reserves 0 everywhere.  The rows keep the order of the relationships."""
    p = FlexDataProvider()
    _put(p, "solve_data/steps_in_use", ["period", "time"], [("p1", "t1"), ("p1", "t2")])
    groups = [("r1", "up", "a"), ("r1", "up", "b"), ("r2", "up", "a"), ("r3", "up", "a")]
    _put(p, "solve_data/reserve__upDown__group", GROUP, groups)
    _put(p, "solve_data/pdtReserve_upDown_group", [*GROUP, "param", "period", "time", "value"], [
        (*g, "reservation", "p1", t, "5.0" if (g, t) == (("r1", "up", "b"), "t2") else "0.0")
        for g in groups for t in ("t1", "t2")])
    _put(p, "solve_data/reserve__upDown__group__method_dynamic", [*GROUP, "method"], [("r3", "up", "a", "dynamic_only")])
    _put(p, "input/p_reserve__upDown__group", [*GROUP, "param", "value"],
         [("r3", "up", "a", "increase_reserve_ratio", 0.1)])
    _put(p, "input/process__reserve__upDown__node", ["process", "reserve", "upDown", "node"],
         [("u2", "r3", "up", "n"), ("u2", "r2", "up", "n"), ("u1", "r1", "up", "n"), ("u2", "r1", "up", "n")])
    emit_process_reserve_upDown_node_active(INP, SDD, provider=p)
    assert p.get("solve_data/process_reserve_upDown_node_active").rows() == [
        ("u2", "r3", "up", "n"), ("u1", "r1", "up", "n"), ("u2", "r1", "up", "n")]
