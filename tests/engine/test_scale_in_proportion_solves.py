"""``scale_in_proportion`` gives a rolling, contained or market-stage solve the demand of the single solve.

Toy: two periods p1 and p2 of 8 steps of 1 h on one timeline of 8 h; node e with ``inflow`` -10 in the first four steps
and -30 in the last four; a unit makes the energy at 100 CUR/MWh.  The time series sums to 160 MWh in 8 h, so
annualized by the length of the timeline it is 160 * 8760 / 8 = 175,200 MWh.  ``annual_flow`` is 350,400 in p1 and
525,600 in p2: the factors are 2 and 3, and the demand is 20 / 60 MW in p1 and 30 / 90 MW in p2.

Cost: the 4 h blocks need 80, 240 MWh in p1 and 120, 360 MWh in p2, at 100 CUR/MWh * 8760 / 8 = 109,500 CUR a year for
one MWh of the solve.  All of it is (80 + 240 + 120 + 360) * 109,500 = 87,600,000 CUR.
"""
from __future__ import annotations

import polars as pl
import pytest
import spinedb_api as api

from tests.db_utils import new_db
from tests.engine._unit_db import run, utf8

pytestmark = pytest.mark.solver

EARLY, LATE = [f"t{i}" for i in range(1, 5)], [f"t{i}" for i in range(5, 9)]
DEMAND = {(p, t): -mw for p, block, mw in (("p1", EARLY, 20.0), ("p1", LATE, 60.0), ("p2", EARLY, 30.0),
                                           ("p2", LATE, 90.0)) for t in block}
WHOLE_COST = 87_600_000.0
ROLLING = {"solve_mode": "rolling_window", "rolling_solve_jump": 4.0, "rolling_solve_horizon": 4.0}


def _map(rows: dict, name: str) -> api.Map:
    return api.Map(list(rows), list(rows.values()), index_name=name)


def _solve(**more) -> dict:
    return {"solve_mode": "single_solve", "period_timeset": _map({"p1": "ts", "p2": "ts"}, "period"),
            "years_represented": _map({"p1": 1.0, "p2": 1.0}, "period"), **more}


def _realizing(**more) -> dict:
    return _solve(realized_periods=api.Array(["p1", "p2"]), **more)


def _outer(**more) -> dict:
    """A solve that contains ``disp`` and realizes nothing itself."""
    return _solve(contains_solves=api.Array(["disp"]), **more)


#: A list of periods as a 2D map: a solve for p1 and one for p2.
EACH = _map({p: _map({p: "yes"}, "period") for p in ("p1", "p2")}, "solve_period")

#: layout: (solves, the model's solves, number of sub-solves)
LAYOUTS = {
    "single": ({"disp": _realizing()}, ["disp"], 1),
    "rolling": ({"disp": _realizing(**ROLLING)}, ["disp"], 4),
    "contained_single": ({"outer": _outer(), "disp": _realizing()}, ["outer"], 2),
    "contained_rolling": ({"outer": _outer(), "disp": _realizing(**ROLLING)}, ["outer"], 5),
    # one contained solve per period: outer_p1, disp_p1_roll_0, ...
    "contained_per_period": ({"outer": _outer(invest_periods=EACH, realized_invest_periods=EACH),
                              "disp": _realizing(**ROLLING)}, ["outer"], 6),
    "market_stages": ({"disp": {**_realizing(), "solve_mode": "market_design", "market_stages": api.Array(["da", "rt"])},
                       "da": _realizing(), "rt": _realizing(**ROLLING)}, ["disp"], 5),
}


def _build(path, solves: dict, top: list[str]) -> str:
    entities = [("model", "flextool"), ("timeline", "tl"), ("timeset", "ts"), ("node", "e"), ("unit", "gas"),
                ("unit__outputNode", ("gas", "e")), *(("solve", s) for s in solves)]
    values = [("model", "flextool", "solves", api.Array(top)),
              ("timeline", "tl", "timestep_duration", _map(dict.fromkeys(EARLY + LATE, 1.0), "time")),
              ("timeset", "ts", "timeline", "tl"),
              ("timeset", "ts", "timeset_duration", _map({"t1": 8.0}, "time")),
              ("node", "e", "node_type", "balance"),
              ("node", "e", "inflow", _map({**dict.fromkeys(EARLY, -10.0), **dict.fromkeys(LATE, -30.0)}, "time")),
              ("node", "e", "inflow_method", "scale_in_proportion"),
              ("node", "e", "annual_flow", _map({"p1": 350_400.0, "p2": 525_600.0}, "period")),
              ("node", "e", "penalty_up", 10_000.0), ("node", "e", "penalty_down", 10_000.0),
              ("unit", "gas", "existing", 100.0), ("unit", "gas", "efficiency", 1.0),
              ("unit__outputNode", ("gas", "e"), "other_operational_cost", 100.0),
              *(("solve", s, name, value) for s, params in solves.items() for name, value in params.items())]
    return new_db(path, alternatives=["a"], scenarios=[("s", True)], scenario_alternatives=[("s", "a")],
                  entities=entities, entity_alternatives=[(c, e if isinstance(e, tuple) else (e,), "a", True)
                                                          for c, e in entities],
                  parameter_values=[(*v, "a") for v in values])


def _demand(step) -> dict:
    frame = utf8(step.flex_data.p_inflow.frame).filter(pl.col("n") == "e")
    return {(d, t): v for d, t, v in frame.select("d", "t", "value").iter_rows()}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_solve_has_the_scaled_demand(tmp_path_factory, layout):
    solves, top, count = LAYOUTS[layout]
    url = _build(tmp_path_factory.mktemp(layout) / "db.sqlite", solves, top)
    steps = run(tmp_path_factory, url, "s")
    assert len(steps) == count, list(steps)
    for name, step in steps.items():
        demand = _demand(step)
        assert len(demand) == (4 if "_roll_" in name and not name.startswith("da") else
                               8 if layout == "contained_per_period" else 16), name
        assert demand == pytest.approx({cell: DEMAND[cell] for cell in demand}, rel=1e-9), name
        # 109,500 CUR for each MWh of the sub-solve's own steps
        assert step.obj == pytest.approx(-109_500.0 * sum(DEMAND[cell] for cell in demand), rel=1e-6), name
    realizing = {n: s for n, s in steps.items() if not n.startswith(("outer", "da"))}
    assert sum(s.obj for s in realizing.values()) == pytest.approx(WHOLE_COST, rel=1e-6)


def test_a_forecast_has_the_scaled_demand_of_its_period(tmp_path_factory):
    """Two forecasts of 50 % from the first step, without data of their own: each branch period has the demand of the
    period it branches from.  Before, a forecast had none."""
    forecasts = {b: _map({"t1": _map({realized: 0.5}, "realized")}, "time") for b, realized in (("a", "yes"), ("b", "no"))}
    solve = _realizing(dispatch_realization_method="within_solve",
                       stochastic_branches=_map({"p1": _map(forecasts, "branch")}, "period"))
    url = _build(tmp_path_factory.mktemp("fan") / "db.sqlite", {"disp": solve}, ["disp"])
    steps = run(tmp_path_factory, url, "s")
    demand = _demand(steps["disp"])
    assert any("_" in d for d, _t in demand), demand
    assert demand == pytest.approx({(d, t): DEMAND[d[:2], t] for d, t in demand}, rel=1e-9)


@pytest.mark.parametrize("rolling", [False, True], ids=["single_solve", "rolls"])
def test_each_period_is_scaled_over_its_own_timeline(tmp_path_factory, rolling):
    """p1 is on timeline A (8 h, -10 MW), p2 on B (4 h, -40 MW); no solve uses C (2 h, -500 MW).  Per year of its timeline
    p1 has 80 * 8760 / 8 = 87,600 MWh and p2 160 * 8760 / 4 = 350,400 MWh; ``annual_flow`` 175,200 and 350,400 give
    the factors 2 and 1: 20 and 40 MW.  Node k has a constant inflow of -5: 43,800 MWh a year on both, so 87,600 and
    131,400 give 10 and 15 MW.  Before, the sums ran over the steps of all timelines."""
    steps = {"A": [f"a{i}" for i in range(1, 9)], "B": [f"b{i}" for i in range(1, 5)], "C": ["c1", "c2"]}
    entities = [("model", "flextool"), ("node", "e"), ("node", "k"), ("solve", "s1"),
                *(("timeline", tl) for tl in steps), *(("timeset", tl) for tl in steps)]
    solve = _realizing(**(ROLLING if rolling else {}))
    solve["period_timeset"] = _map({"p1": "A", "p2": "B"}, "period")
    values = [("model", "flextool", "solves", api.Array(["s1"])),
              *(("timeline", tl, "timestep_duration", _map(dict.fromkeys(ts, 1.0), "time")) for tl, ts in steps.items()),
              *(("timeset", tl, "timeline", tl) for tl in steps),
              *(("timeset", tl, "timeset_duration", _map({ts[0]: float(len(ts))}, "time")) for tl, ts in steps.items()),
              ("node", "e", "inflow", _map({t: mw for tl, mw in (("A", -10.0), ("B", -40.0), ("C", -500.0))
                                            for t in steps[tl]}, "time")),
              ("node", "k", "inflow", -5.0),
              *((("node", n, name, value)) for n in ("e", "k") for name, value in (
                  ("node_type", "balance"), ("inflow_method", "scale_in_proportion"), ("penalty_up", 100.0),
                  ("penalty_down", 100.0))),
              ("node", "e", "annual_flow", _map({"p1": 175_200.0, "p2": 350_400.0}, "period")),
              ("node", "k", "annual_flow", _map({"p1": 87_600.0, "p2": 131_400.0}, "period")),
              *(("solve", "s1", name, value) for name, value in solve.items())]
    url = new_db(tmp_path_factory.mktemp("timelines") / "db.sqlite", alternatives=["a"], scenarios=[("s", True)],
                 scenario_alternatives=[("s", "a")], entities=entities,
                 entity_alternatives=[(c, (e,), "a", True) for c, e in entities],
                 parameter_values=[(*v, "a") for v in values])
    solved = run(tmp_path_factory, url, "s")
    assert len(solved) == (3 if rolling else 1)
    demand = {(n, d, t): v for step in solved.values() for n, d, t, v in
              utf8(step.flex_data.p_inflow.frame).select("n", "d", "t", "value").iter_rows()}
    assert demand == pytest.approx({(n, d, t): mw for n, d, tl, mw in (
        ("e", "p1", "A", -20.0), ("e", "p2", "B", -40.0), ("k", "p1", "A", -10.0), ("k", "p2", "B", -15.0))
        for t in steps[tl]}, rel=1e-9)
