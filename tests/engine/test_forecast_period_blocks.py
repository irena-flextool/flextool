"""The forecast periods of a solve keep the gaps between the time blocks of their period.

Toy: a timeline of 8 h, two blocks of 3 h (t1-t3 and t6-t8); node e with a demand of 10 MW in the first block and 30 MW
in the second; a unit of 100 MW at 100 CUR/MWh that can change its output by 6 MW in an hour (0.001 of the capacity per
minute).  Nothing limits the step from one block to the next, so the unit covers the demand: 3 * 10 + 3 * 30 = 120 MWh in 6 h of the
year, 120 * 100 * 8760 / 6 = 17,520,000 CUR.
"""
from __future__ import annotations

import polars as pl
import pytest
import spinedb_api as api

from tests.db_utils import new_db
from tests.engine._unit_db import run, utf8

pytestmark = pytest.mark.solver

COST = 17_520_000.0


def _map(rows: dict, name: str) -> api.Map:
    return api.Map(list(rows), list(rows.values()), index_name=name)


def _run(tmp_path_factory, name: str, **solve) -> dict:
    entities = [("model", "flextool"), ("timeline", "tl"), ("timeset", "ts"), ("node", "e"), ("unit", "gas"),
                ("unit__outputNode", ("gas", "e")), ("solve", "s1")]
    solve = {"solve_mode": "single_solve", "period_timeset": _map({"p1": "ts"}, "period"),
             "years_represented": _map({"p1": 1.0}, "period"), "realized_periods": api.Array(["p1"]), **solve}
    values = [("model", "flextool", "solves", api.Array(["s1"])),
              ("timeline", "tl", "timestep_duration", _map({f"t{i}": 1.0 for i in range(1, 9)}, "time")),
              ("timeset", "ts", "timeline", "tl"),
              ("timeset", "ts", "timeset_duration", _map({"t1": 3.0, "t6": 3.0}, "time")),
              ("node", "e", "node_type", "balance"),
              ("node", "e", "inflow", _map({f"t{i}": -10.0 if i < 5 else -30.0 for i in range(1, 9)}, "time")),
              ("node", "e", "penalty_up", 10_000.0), ("node", "e", "penalty_down", 10_000.0),
              ("unit", "gas", "existing", 100.0), ("unit", "gas", "efficiency", 1.0),
              ("unit__outputNode", ("gas", "e"), "other_operational_cost", 100.0),
              ("unit__outputNode", ("gas", "e"), "ramp_method", "ramp_limit"),
              ("unit__outputNode", ("gas", "e"), "ramp_speed_up", 0.001),
              ("unit__outputNode", ("gas", "e"), "ramp_speed_down", 0.001),
              *(("solve", "s1", k, v) for k, v in solve.items())]
    url = new_db(tmp_path_factory.mktemp(name) / "db.sqlite", alternatives=["a"], scenarios=[("s", True)],
                 scenario_alternatives=[("s", "a")], entities=entities,
                 entity_alternatives=[(c, e if isinstance(e, tuple) else (e,), "a", True) for c, e in entities],
                 parameter_values=[(*v, "a") for v in values])
    return run(tmp_path_factory, url, "s")


def test_the_single_solve_has_no_ramp_limit_between_the_blocks(tmp_path_factory):
    assert _run(tmp_path_factory, "single")["s1"].obj == pytest.approx(COST, rel=1e-6)


def test_a_forecast_has_no_ramp_limit_between_the_blocks(tmp_path_factory):
    """Two forecasts of 50 % from the first step, so the solve has no other period.  Before, t6 followed t3 without a
    gap: the 20 MW up between them was limited to 6 MW, at a penalty."""
    forecasts = {b: _map({"t1": _map({realized: 0.5}, "realized")}, "time") for b, realized in (("a", "yes"), ("b", "no"))}
    steps = _run(tmp_path_factory, "fan", dispatch_realization_method="within_solve",
                 stochastic_branches=_map({"p1": _map(forecasts, "branch")}, "period"))
    assert steps["s1"].obj == pytest.approx(COST, rel=1e-6)
    lag = utf8(steps["s1"].flex_data.dtttdt).filter(pl.col("t") == "t6")
    # the step before t6 within its own block is the block's last step
    assert lag.height > 0 and set(lag["t_previous_within_timeset"].to_list()) == {"t8"}
