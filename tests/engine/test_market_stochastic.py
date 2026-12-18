"""Stochastic market stages: a stochastic stage fixes only what all its forecasts share, over its jump or its fixing
window, whichever ends later (``specs/market_simulation/m4/spec.md``, hand derivations there).

Tiny models built from the schema JSON (never a checked-in ``.sqlite``), with the helpers of ``test_market_fixes``.
Timeline t01..t08, 1 h, one period p1; node ``elec`` (penalty 10 000 CUR/MWh both ways), demand 0 at t01 and 100 MW
after.  ``coal`` 100 MW (one unit, integer online, min load 0.5), 10 CUR/MWh, start-up 40 CUR/MW (4 000); ``gas``
100 MW at 30 CUR/MWh without online variables; ``wind`` 100 MW with an upper-limit profile, in the group ``sg`` with
``include_stochastics``: forecasts ``high`` 0.5 and ``low`` 0 (weight 1 each) and the realized ``real`` 0.25, made at
t01 and t05.  Group ``thermal`` = {coal}.
"""
from __future__ import annotations

import polars as pl
import pytest
import spinedb_api as api

from tests.engine._lp_rows import row_terms
from tests.engine._unit_db import build, utf8
from tests.engine.test_market_fixes import STEPS, design, fixes, online_of, run, series, stage, tmap

pytestmark = pytest.mark.solver

FORECAST = {"high": 0.5, "low": 0.0}
REAL = 0.25
TIMES = ("t01", "t05")
#: The objective of a sub-solve is in CUR × 8 760 / 8 (eight hours represent a year).
YEAR = 8760.0 / 8.0


def _profile(times: tuple[str, ...] = TIMES) -> api.Map:
    def made(value: float) -> api.Map:
        return api.Map(list(times), [tmap({t: value for t in STEPS[STEPS.index(at):]}) for at in times],
                       index_name="analysis_time")

    names = [*FORECAST, "real"]
    return api.Map(names, [made(FORECAST.get(b, REAL)) for b in names], index_name="branch")


def branches(times: tuple[str, ...] = TIMES) -> api.Map:
    def made(realized: str, weight: float) -> api.Map:
        return api.Map(list(times), [api.Map([realized], [weight], index_name="realized") for _ in times],
                       index_name="analysis_time")

    return api.Map(["p1"], [api.Map(["high", "low", "real"], [made("no", 1.0), made("no", 1.0), made("yes", 0.0)],
                                    index_name="branch")], index_name="period")


def wind_case(startup_method: str = "integer", times: tuple[str, ...] = TIMES):
    entities = [("unit", "coal"), ("unit", "gas"), ("unit", "wind"), ("unit__outputNode", ("coal", "elec")),
                ("unit__outputNode", ("gas", "elec")), ("unit__outputNode", ("wind", "elec")), ("profile", "wp"),
                ("unit__node__profile", ("wind", "elec", "wp")), ("group", "thermal"),
                ("group__unit", ("thermal", "coal")), ("group", "sg"), ("group__unit", ("sg", "wind"))]
    values = [("node", "elec", "inflow", series([0.0] + [-100.0] * 7)),
              ("unit", "coal", "existing", 100.0), ("unit", "coal", "efficiency", 1.0),
              ("unit", "coal", "startup_method", startup_method), ("unit", "coal", "startup_cost", 40.0),
              ("unit", "coal", "min_load", 0.5),
              ("unit__outputNode", ("coal", "elec"), "other_operational_cost", 10.0),
              ("unit", "gas", "existing", 100.0), ("unit", "gas", "efficiency", 1.0),
              ("unit__outputNode", ("gas", "elec"), "other_operational_cost", 30.0),
              ("unit", "wind", "existing", 100.0), ("unit", "wind", "efficiency", 1.0),
              ("profile", "wp", "profile", _profile(times)),
              ("unit__node__profile", ("wind", "elec", "wp"), "profile_method", "upper_limit"),
              ("group", "sg", "include_stochastics", "yes")]
    return entities, values, [("unit", "coal"), ("unit", "gas"), ("unit", "wind"), ("profile", "wp")]


def da(jump: float = 4.0, horizon: float = 4.0, **extra) -> dict:
    return {**stage(jump, horizon, fixes=fixes("online", "thermal"), stochastic_branches=branches(),
                    dispatch_realization_method="within_solve"), **extra}


def rt(jump: float = 1.0, horizon: float = 1.0, **extra) -> dict:
    return {**stage(jump, horizon, stochastic_branches=branches()), **extra}


def tied_cells(step, family: str = "non_anticipativity_online_integer") -> list[str]:
    """The steps of the rows of *family* in the LP of a solved sub-solve (rebuilt from its data)."""
    return sorted(name[:-1].split(",")[-1] for name in row_terms(build(step.flex_data), family))


@pytest.fixture(scope="module")
def tied_run(tmp_path_factory) -> dict:
    return run(tmp_path_factory.mktemp("tied"), wind_case, {"market": design("da", "rt"), "da": da(), "rt": rt()},
               ["market"])


def test_the_forecasts_share_the_fixed_units_online(tied_run):
    """Per forecast coal would stay off under ``high`` (4 000 + 1 500 > 4 500 of gas) and start under ``low``
    (4 000 + 3 000 < 9 000); tied, the expected 4 000 + 2 250 < 6 750 starts it in both: online 0, 1, 1, 1 in each
    forecast, objective 6 250."""
    step = tied_run["da_roll_0"]
    for forecast in ("p1_high", "p1_low"):
        rows = utf8(step.solution.value("v_online_integer")).filter((pl.col("p") == "coal")
                                                                    & (pl.col("d") == forecast)).sort("t")
        assert rows["value"].round(6).to_list() == [0.0, 1.0, 1.0, 1.0], forecast
    assert step.obj / YEAR == pytest.approx(6250.0)
    assert tied_cells(step) == ["t01", "t02", "t03", "t04"]


def test_real_time_holds_the_shared_decision(tied_run):
    """rt alone would run gas at t02 (4 000 > 20 · 75); it holds coal online from t02 (start-up 4 000 + 750)."""
    on = {t: online_of(s, "coal")[t] for name, s in tied_run.items() if name.startswith("rt_roll_")
          for t in online_of(s, "coal")}
    assert on == dict(zip(STEPS, [0.0] + [1.0] * 7))
    assert tied_run["rt_roll_1"].obj / YEAR == pytest.approx(4750.0)


def test_a_fixing_window_longer_than_the_jump_extends_the_tie(tmp_path):
    """da jump 4, horizon 8, fixing 6: da0 ties t01..t06; da1 (t05..t08, its tie cut at the clock end) holds t05 and
    t06 by da0's fix, so it ties only t07 and t08 (a fixed cell is held in every forecast by its fix)."""
    steps = run(tmp_path, wind_case, {"market": design("da", "rt"), "da": da(horizon=8.0, fixing_duration=6.0),
                                      "rt": rt()}, ["market"])
    assert tied_cells(steps["da_roll_0"]) == STEPS[:6]
    assert tied_cells(steps["da_roll_1"]) == STEPS[6:]
    assert sorted(utf8(steps["da_roll_1"].flex_data.p_fix_online.frame)["d"].unique().to_list()) == [
        "p1_high", "p1_low"]


def test_a_fixing_window_as_long_as_the_jump_ties_the_jump(tmp_path):
    steps = run(tmp_path, wind_case, {"market": design("da", "rt"), "da": da(horizon=8.0), "rt": rt()}, ["market"])
    assert tied_cells(steps["da_roll_0"]) == STEPS[:4]


def _objectives(steps: dict, prefix: str) -> list[float]:
    return [round(s.obj / YEAR, 6) for name, s in steps.items() if name.startswith(prefix)]


@pytest.mark.parametrize("horizon, first", [(4.0, 6250.0), (6.0, 7750.0)])
def test_two_stages_of_the_former_separate_dispatch(tmp_path, horizon, first):
    """The form the data version 89 upgrade gives a rolling separate_dispatch solve (jump 4; coal was
    ``integer_fix_in_uc``): [da (within_solve, fixes the units online of thermal), rt (the same jump and horizon,
    within_solve)].  Roll 0 (decided at t01): coal is off at t01 (no demand) and tied online at t02..t04 (start-up
    4 000), in da over the forecasts (high: coal 50 MW, low: 100 MW, weight 0.5 each), in rt on the realized wind
    (coal 75 MW): over t02..t04 the expected 0.5 · (1 500 + 3 000) = 2 250 equals the realized 75 · 3 · 10 = 2 250,
    so both are 6 250.  With horizon 6 both look ahead over t05..t06 with the forecasts made at t05, coal staying
    online (10 < 30 of gas): + 0.5 · (50 + 100) · 2 · 10 = 1 500, 7 750.  Roll 1 (t05..t08, the horizon cut at the
    clock end): coal online from the start, da 0.5 · (2 000 + 4 000) = 3 000 and rt 75 · 4 · 10 = 3 000."""
    real_time = rt(4.0, horizon, dispatch_realization_method="within_solve")
    market = run(tmp_path, wind_case, {"market": design("da", "rt"), "da": da(horizon=horizon),
                                       "rt": real_time}, ["market"])
    assert _objectives(market, "da_roll_") == [first, 3000.0]
    assert _objectives(market, "rt_roll_") == [first, 3000.0]


def test_a_fixed_flow_is_the_same_in_every_forecast(tmp_path):
    """da also fixes the flows of thermal: the coal flow F is one value in both forecasts (t02..t04).  Online, F ≥ 50
    (min load) and F ≤ 50 under ``high`` (residual 50, more spills at 10 000): F = 50, gas 50 under ``low``:
    4 000 + 3 · 500 + 0.5 · 3 · 1 500 = 7 750 > 6 750 = 0.5 · 3 · (1 500 + 3 000) with coal off.  So coal stays
    off, its flow 0 in both forecasts; rt holds it (gas 75 MW at t02: 2 250)."""
    two = tmap({"online": "thermal", "flow": "thermal"}, "decision_type")
    steps = run(tmp_path, wind_case, {"market": design("da", "rt"), "da": da(fixes=two), "rt": rt()}, ["market"])
    step = steps["da_roll_0"]
    assert step.obj / YEAR == pytest.approx(6750.0)
    assert tied_cells(step, "non_anticipativity_flow") == STEPS[:4]
    assert tied_cells(step) == STEPS[:4]
    flows = utf8(step.solution.value("v_flow")).filter(pl.col("p") == "coal")
    assert flows["value"].abs().max() == pytest.approx(0.0, abs=1e-9)
    assert steps["rt_roll_1"].obj / YEAR == pytest.approx(2250.0)
    assert utf8(steps["rt_roll_1"].flex_data.p_fix_flow.frame)["value"].to_list() == [0.0]


def reserve_case():
    """wind_case with forecasts made every hour and the upward reserve ``primary`` at ``elec`` (group ``area``,
    10 MW, penalty 50 CUR/MWh) that coal and gas can both provide (max_share 1)."""
    entities, values, active = wind_case(times=tuple(STEPS))
    entities += [("reserve", "primary"), ("group", "area"), ("group__node", ("area", "elec")),
                 ("reserve__upDown__group", ("primary", "up", "area")),
                 ("reserve__upDown__unit__node", ("primary", "up", "coal", "elec")),
                 ("reserve__upDown__unit__node", ("primary", "up", "gas", "elec"))]
    values += [("reserve__upDown__group", ("primary", "up", "area"), "reserve_method", "timeseries_only"),
               ("reserve__upDown__group", ("primary", "up", "area"), "reservation", series([10.0] * 8)),
               ("reserve__upDown__group", ("primary", "up", "area"), "penalty_reserve", 50.0),
               ("reserve__upDown__unit__node", ("primary", "up", "coal", "elec"), "max_share", 1.0),
               ("reserve__upDown__unit__node", ("primary", "up", "gas", "elec"), "max_share", 1.0)]
    return entities, values, active


def test_reserve_awards_are_tied_and_held_in_every_forecast(tmp_path):
    """da fixes the reserve awards of thermal: only coal's awards are tied across its forecasts (gas is not fixed),
    over t01..t04.  The realization stage looks ahead (within_solve, jump 1, horizon 2): each roll holds coal's award
    at its realized step (the period label) and at the next step in each forecast copy, at the value da fixed."""
    every = tuple(STEPS)
    real_time = rt(1.0, 2.0, stochastic_branches=branches(every), dispatch_realization_method="within_solve")
    steps = run(tmp_path, reserve_case, {"market": design("da", "rt"),
                                         "da": da(fixes=fixes("reserve", "thermal"),
                                                  stochastic_branches=branches(every)),
                                         "rt": real_time}, ["market"])
    rows = row_terms(build(steps["da_roll_0"].flex_data), "non_anticipativity_reserve")
    assert sorted(name[:-1].split(",")[-1] for name in rows) == STEPS[:4]
    assert all(name.startswith("non_anticipativity_reserve[coal,") for name in rows)
    award = utf8(steps["da_roll_0"].solution.value("v_reserve")).filter(
        (pl.col("p") == "coal") & (pl.col("d") == "p1_high")).sort("t")
    fixed = utf8(steps["rt_roll_1"].flex_data.p_fix_reserve.frame).sort("d", "t")
    assert fixed.select("d", "t").rows() == [("p1", "t02"), ("p1_high", "t03"), ("p1_low", "t03")]
    by_step = dict(zip(award["t"].to_list(), award["value"].to_list()))
    assert fixed["value"].to_list() == pytest.approx([by_step["t02"], by_step["t03"], by_step["t03"]])


def test_a_group_without_units_ties_nothing(tmp_path):
    """``fixes`` names a group with only a node: the stage fixes nothing, so its forecasts are tied nowhere (not
    every decision, as a solve without a market role would)."""
    def case():
        entities, values, active = wind_case()
        return [*entities, ("group", "nodes_only"), ("group__node", ("nodes_only", "elec"))], values, active

    steps = run(tmp_path, case, {"market": design("da", "rt"), "da": da(fixes=fixes("online", "nodes_only")),
                                 "rt": rt()}, ["market"])
    data = steps["da_roll_0"].flex_data
    assert data.na_market_ties is not None and data.na_market_ties.height == 0
    assert tied_cells(steps["da_roll_0"]) == []


def test_an_arc_with_a_fixed_profile_is_not_tied(tmp_path):
    """wind follows a ``fixed`` profile (0.5 / 0 by forecast): its flow cannot be one value in both forecasts and a
    later stage releases a fix below its own fixed profile anyway, so it is not tied; coal's flow is."""
    def case():
        entities, values, active = wind_case()
        values = [v for v in values if v[:3] != ("unit__node__profile", ("wind", "elec", "wp"), "profile_method")]
        return entities, [*values, ("unit__node__profile", ("wind", "elec", "wp"), "profile_method", "fixed")], active

    steps = run(tmp_path, case, {"market": design("da", "rt"),
                                 "da": da(fixes=tmap({"online": "all", "flow": "all"}, "decision_type")),
                                 "rt": rt()}, ["market"])
    rows = row_terms(build(steps["da_roll_0"].flex_data), "non_anticipativity_flow")
    assert {name.split("[")[1].split(",")[0] for name in rows} == {"coal", "gas"}


def lowered_case():
    """wind (upper limit) and gas only; forecasts ``a_low`` / ``b_high`` (``a_low`` sorts first: the reference
    forecast): 0.4 / 0.6 made at t01, 0.2 / 0.6 made at t05; realized 0.5."""
    def made(values: dict[str, float]) -> api.Map:
        return api.Map(list(TIMES), [tmap({t: values[at] for t in STEPS[STEPS.index(at):]}) for at in TIMES],
                       index_name="analysis_time")

    series_of = {"a_low": {"t01": 0.4, "t05": 0.2}, "b_high": {"t01": 0.6, "t05": 0.6}, "real": {"t01": 0.5,
                                                                                                "t05": 0.5}}
    profile = api.Map(list(series_of), [made(v) for v in series_of.values()], index_name="branch")
    entities = [("unit", "gas"), ("unit", "wind"), ("unit__outputNode", ("gas", "elec")),
                ("unit__outputNode", ("wind", "elec")), ("profile", "wp"), ("unit__node__profile", ("wind", "elec", "wp")),
                ("group", "res"), ("group__unit", ("res", "wind")), ("group", "sg"), ("group__unit", ("sg", "wind"))]
    values = [("node", "elec", "inflow", series([-100.0] * 8)),
              ("unit", "gas", "existing", 100.0), ("unit", "gas", "efficiency", 1.0),
              ("unit__outputNode", ("gas", "elec"), "other_operational_cost", 30.0),
              ("unit", "wind", "existing", 100.0), ("unit", "wind", "efficiency", 1.0),
              ("profile", "wp", "profile", profile),
              ("unit__node__profile", ("wind", "elec", "wp"), "profile_method", "upper_limit"),
              ("group", "sg", "include_stochastics", "yes")]
    return entities, values, [("unit", "gas"), ("unit", "wind"), ("profile", "wp")]


def lowered_branches() -> api.Map:
    def made(realized: str, weight: float) -> api.Map:
        return api.Map(list(TIMES), [api.Map([realized], [weight], index_name="realized") for _ in TIMES],
                       index_name="analysis_time")

    return api.Map(["p1"], [api.Map(["a_low", "b_high", "real"], [made("no", 1.0), made("no", 1.0),
                                                                  made("yes", 0.0)], index_name="branch")],
                   index_name="period")


def test_a_fix_lowered_in_one_forecast_is_not_written_back(tmp_path):
    """da (jump 4, horizon 8, fixing 6) fixes the wind flow.  da0 ties t01..t06: wind ≤ 40 MW in ``a_low`` → 40.
    da1 holds 40 at t05, t06; its ``a_low`` (0.2 from t05) lowers its own copy to 20, ``b_high`` keeps 40.  The
    ledger keeps 40 there (a forecast's lowering is its own), so real time (0.5 realized) holds wind 40 at t05."""
    solves = {"market": design("da", "rt"),
              "da": {**stage(4.0, 8.0, fixes=fixes("flow", "res"), stochastic_branches=lowered_branches(),
                             dispatch_realization_method="within_solve"), "fixing_duration": 6.0},
              "rt": {**stage(1.0, 1.0, stochastic_branches=lowered_branches())}}
    steps = run(tmp_path, lowered_case, solves, ["market"])
    fixed = utf8(steps["da_roll_1"].flex_data.p_fix_flow.frame).sort("d", "t")
    assert fixed.filter(pl.col("d") == "p1_a_low")["value"].to_list() == pytest.approx([20.0, 20.0])
    assert fixed.filter(pl.col("d") == "p1_b_high")["value"].to_list() == pytest.approx([40.0, 40.0])
    assert utf8(steps["rt_roll_4"].flex_data.p_fix_flow.frame)["value"].to_list() == pytest.approx([40.0])


def test_a_stochastic_realization_stage_with_delayed_units_realizes_without_look_ahead(tmp_path):
    """gas has a delay: the stochastic realization stage rt (jump 4, horizon 6, within_solve) realizes each jump on
    the realized branch without look-ahead (as the realization of a rolling stochastic solve with delayed units):
    each rt roll holds exactly its jump (t01-t04, t05-t08) under the period label alone, no forecast, and W-0594
    names gas once, for rt; da still solves its forecasts."""
    from tests._support.coded_warnings import capture_coded

    def case():
        entities, values, active = wind_case()
        return entities, [*values, ("unit", "gas", "delay", 1.0)], active

    with capture_coded() as got:
        steps = run(tmp_path, case, {"market": design("da", "rt"), "da": da(),
                                     "rt": rt(4.0, 6.0, dispatch_realization_method="within_solve")}, ["market"])
    rolls = [name for name in steps if name.startswith("rt_roll_")]
    assert len(rolls) == 2
    for name, jump in zip(rolls, (STEPS[:4], STEPS[4:])):
        flows = utf8(steps[name].solution.value("v_flow"))
        assert set(flows["d"]) == {"p1"} and sorted(set(flows["t"])) == jump, name
    assert any(d != "p1" for d in utf8(steps["da_roll_0"].solution.value("v_flow"))["d"])
    assert got.names("W-0594") == ["gas"] and len(got.lines("W-0594")) == 1 and "'rt'" in got.lines("W-0594")[0]
    assert "W-0593" not in got.codes()
