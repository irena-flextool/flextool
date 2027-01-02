"""A period map without an index name (Spine stores ``x``) gives what the map named ``period`` gives, in the readers that take the
index by themselves: the time structure of the engine's reader, which a solve without ``period_timeset`` asks for its periods, and the
limits of a flow group over the whole run.

The toy of ``test_rolling_timeset_weights`` with one timeset: 10 MW of demand for 8 h that stand for a year, coal at 10 CUR/MWh, a clean
unit at 100.  The periods p2 and p10 come in this order, which is not that of their names as texts.
"""
from __future__ import annotations

import pytest
import spinedb_api as api

from flextool.engine.input._spinedb_reader import SpineDbReader
from flextool.engine.input._timeline_rules import time_structure
from flextool.engine.preprocess.params._per_solve_sets import solve_period_timeset_frame, time_structure_from_source
from flextool.input_data import load_input
from flextool.period_order import PERIOD_ARRAYS
from tests.engine.test_rolling_timeset_weights import _map, _run

PERIODS = ("p2", "p10")
#: The second timeset of the toy has no block, so that the rule for a solve without a map finds one timeset.
ONE_TIMESET = [("timeset", "ts_up", name, None) for name in ("timeset_duration", "timeset_weights")]


def _period_map(values: tuple, index: "str | None", periods: tuple = PERIODS) -> api.Map:
    return api.Map(list(periods), list(values), **({} if index is None else {"index_name": index}))


def _solve(**own) -> dict:
    return {"period_timeset": None, "years_represented": _period_map((2.0, 3.0), None), "realized_periods": api.Array(list(PERIODS)), **own}


def _toy(tmp_path_factory, solves: dict, **more):
    """The steps, or the database, of a run of *solves*; a parameter that is None is a null."""
    nulls = [("solve", name, k, None) for name, own in solves.items() for k, v in own.items() if v is None]
    return _run(tmp_path_factory, first=2.0, top=list(solves), solves={name: {k: v for k, v in own.items() if v is not None}
                                                                       for name, own in solves.items()},
                **{**more, "values": [*ONE_TIMESET, *more.get("values", ()), *nulls]})


@pytest.mark.solver
def test_a_solve_without_period_timeset_runs_with_unnamed_years(tmp_path_factory) -> None:
    """80 MWh of coal power in each period, as a year 87,600 MWh at 10: 876,000 CUR a year, for 2 and 3 years."""
    step, = _toy(tmp_path_factory, {"s1": _solve()}).values()
    assert step.obj == pytest.approx(876_000.0 * 5.0, rel=1e-9)


def _mapping(url: str, solve: str) -> tuple:
    """The periods of *solve* with their timesets, by the engine's reader and by the input object; the two agree on all solves."""
    source, data = SpineDbReader(url, scenario="s"), load_input(url, "s")
    from_source, from_data = time_structure_from_source(source), time_structure(data)
    for name in (*PERIOD_ARRAYS, "years_represented", "periods_available"):
        assert getattr(from_source, name) == getattr(from_data, name), name
    return tuple(solve_period_timeset_frame(source, solve).rows())


@pytest.mark.parametrize("index", [None, "period"], ids=["unnamed", "named"])
def test_the_years_of_a_solve_without_period_timeset_tell_the_order_of_its_periods(tmp_path_factory, index) -> None:
    """Its arrays have one period each, so only ``years_represented`` has p2 before p10."""
    solve = _solve(years_represented=_period_map((1.0, 1.0), index), invest_periods=api.Array(["p10"]), realized_periods=api.Array(["p2"]))
    assert _mapping(_toy(tmp_path_factory, {"s1": solve}, just_db=True), "s1") == (("p2", "ts"), ("p10", "ts"))


@pytest.mark.parametrize("name", PERIOD_ARRAYS)
def test_an_array_stands_beside_a_2d_map_of_another_solve(tmp_path_factory, name) -> None:
    """s1 has no ``period_timeset``; its array *name* alone has p2 before p10.  s2 has the same parameter as a 2-D map."""
    s1 = _solve(years_represented=None, **{"invest_periods": api.Array(["p10"]), "realized_periods": api.Array(["p2"]),
                                           name: api.Array(list(PERIODS))})
    rows = [_period_map((1.0,), None, (period,)) for period in PERIODS]
    s2 = {"invest_periods": api.Array(list(PERIODS)), "period_timeset": _period_map(("ts", "ts"), None),
          "realized_periods": api.Array(list(PERIODS)), "years_represented": None, name: api.Map(["a", "b"], rows)}
    assert _mapping(_toy(tmp_path_factory, {"s1": s1, "s2": s2}, just_db=True), "s1") == (("p2", "ts"), ("p10", "ts"))


@pytest.mark.solver
@pytest.mark.parametrize(("limit", "unit", "values", "cost"), [
    ("max_cumulative_flow", "coal", (4.0, 6.0), 8760.0 * ((4 * 10 + 6 * 100) + (6 * 10 + 4 * 100))),
    ("min_cumulative_flow", "clean", (3.0, 1.0), 8760.0 * ((3 * 100 + 7 * 10) + (1 * 100 + 9 * 10)))])
@pytest.mark.parametrize("index", [None, "period"], ids=["unnamed", "named"])
def test_a_flow_limit_per_period_is_no_limit_over_the_run(tmp_path_factory, limit, unit, values, cost, index) -> None:
    """An average of 4 MW of coal at most in p2 and 6 MW in p10, or 3 and 1 MW of the clean unit at least."""
    step, = _toy(tmp_path_factory, {"s1": _solve(period_timeset=_map(dict.fromkeys(PERIODS, "ts"), "period"),
                                                 years_represented=_period_map((1.0, 1.0), None))},
                 entities=[("flowGroup", "fg"), ("flowGroup__unit__node", ("fg", unit, "e"))],
                 values=[("flowGroup", "fg", limit, _period_map(values, index))]).values()
    assert step.obj == pytest.approx(cost, rel=1e-9)
