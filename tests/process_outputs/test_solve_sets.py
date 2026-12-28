"""The sets of a solve that vary by solve (``flextool/process_outputs/_solve_sets.py``), on small hand-written data."""
from __future__ import annotations

from types import SimpleNamespace

import polars as pl

from flextool.process_outputs._solve_sets import solve_sets

#: A roll over (p2, t9), (p2, t10), (p10, t9) that realizes its first two steps; the names sort otherwise as text.
STEPS = [("p2", "t9"), ("p2", "t10"), ("p10", "t9")]


def _data(**more) -> SimpleNamespace:
    """u can be invested in and v retired in both periods.  The first step follows (p1, t99) of the roll before."""
    d, t = zip(*STEPS)
    data = {
        "dt": pl.DataFrame({"d": d, "t": t}),
        "dtttdt": pl.DataFrame({"d": d, "t": t, "t_previous": ["t10", "t9", "t10"], "d_previous": ["p10", "p2", "p2"],
                                "t_previous_within_solve": ["t9", "t9", "t10"]}),
        "realized_dispatch": pl.DataFrame({"period": ["p2", "p2"], "step": ["t9", "t10"]}),
        "realized_invest_periods": ["p2"],
        "ed_invest_set": pl.DataFrame({"e": ["u", "u"], "d": ["p10", "p2"]}),
        "ed_divest_set": pl.DataFrame({"e": ["v", "v"], "d": ["p2", "p10"]}),
        "dt_ramp_link": pl.DataFrame({"d": ["p2", "p10"], "t": ["t10", "t9"], "d_previous": ["p2", "p2"],
                                      "t_previous": ["t9", "t10"]}),
        "dt_ramp_carry": pl.DataFrame({"d": ["p2"], "t": ["t9"], "d_previous": ["p1"], "t_previous": ["t99"]})}
    return SimpleNamespace(**{**data, **more})


def _realized(data) -> dict[str, list[tuple]]:
    steps = pl.DataFrame({"period": ["p2", "p2"], "time": ["t9", "t10"]})
    return {s.name: s.realized(steps=steps, dispatch={"p2"}, invest={"p2"}).rows() for s in solve_sets(data)}


def test_the_sets_of_the_whole_solve() -> None:
    whole = {s.name: s.members for s in solve_sets(_data())}
    assert whole["period_in_use"].rows() == [("p2",), ("p10",)]                 # in the order of the solve
    assert whole["dt_realize_dispatch"].rows() == [("p2", "t9"), ("p2", "t10")]
    assert whole["d_realize_invest"].rows() == [("p2",)]                        # p10 is look-ahead
    assert whole["ed_invest"].rows() == [("u", "p10"), ("u", "p2")]
    assert whole["dtttdt"].columns == ["period", "time", "t_previous", "d_previous", "t_previous_within_solve"]
    assert whole["dtt"].rows() == [("p10", "t9", "t10"), ("p2", "t10", "t9"), ("p2", "t9", "t10")]
    assert whole["ramp_carry"].rows() == [("p2", "t9", "p1", "t99")]


def test_the_realized_part() -> None:
    """The step itself must be realized; the one before it need not be: the first step links to the roll before."""
    part = _realized(_data())
    assert part["period_in_use"] == [("p2",)]
    assert part["ed_invest"] == [("u", "p2")] and part["ed_divest"] == [("v", "p2")]
    assert part["ramp_link"] == [("p2", "t10", "p2", "t9"), ("p2", "t9", "p1", "t99")]
    assert part["dtt"] == [("p2", "t10", "t9"), ("p2", "t9", "t10")]
    assert part["node_state_prev"] == [] and part["forecast_period"] == []


def test_the_steps_whose_lag_in_the_solve_differs() -> None:
    """The model's lag wraps (p2, t9) to (p2, t10), not to dtttdt's (p10, t9): only this step is in dtt_within_solve."""
    lag = pl.DataFrame({"d": ["p2", "p2", "p10"], "t": ["t9", "t10", "t9"], "d_previous": ["p2", "p2", "p2"],
                        "t_previous_within_solve": ["t10", "t9", "t10"]})
    assert _realized(_data(dtttdt_within_solve=lag))["dtt_within_solve"] == [("p2", "t9", "p2", "t10")]


def test_a_solve_that_realizes_no_dispatch_has_its_realized_investment_periods() -> None:
    data = _data(realized_dispatch=None, realized_invest_periods=["p10"])
    whole = {s.name: s.members.rows() for s in solve_sets(data)}
    assert whole["dt_realize_dispatch"] == [] and whole["d_realized_period"] == []
    assert whole["d_realize_invest"] == [("p10",)] and whole["d_realize_dispatch_or_invest"] == [("p10",)]


def test_a_construction_time_is_realized_with_its_decision() -> None:
    """Decided in p2 (realized), in operation from p10 (look-ahead): kept; decided in p10: not."""
    frame = pl.DataFrame({"e": ["u", "u"], "d_invest": ["p2", "p10"], "d": ["p10", "p10"]})
    assert _realized(_data(edd_invest_commission=frame))["edd_invest_commission"] == [("u", "p2", "p10")]


def test_the_wind_and_solar_units_have_one_order(scenario_run) -> None:
    """``process_VRE`` in the order of the names, whatever the order of the arcs: results are sums over it."""
    from dataclasses import replace

    from flextool.process_outputs.read_sets import read_sets
    from tests._support.load import load_scenario

    data = load_scenario(scenario_run("test_a_lot"))
    given = data.process_profile_upper
    arcs = pl.concat([given, given.with_columns(pl.lit("more").alias("p")),
                      given.with_columns(pl.lit("a_first").alias("p"))], how="vertical_relaxed")
    made = [read_sets(replace(data, process_profile_upper=frame), None).process_VRE.tolist() for frame in (arcs, arcs.reverse())]
    assert made[0] == made[1] == sorted(made[0]) and len(made[0]) >= 3
