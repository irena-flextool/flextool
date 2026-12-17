"""Fix lowering of a market design: a fix the reading stage's data cannot meet is lowered to them, and the ramp and
minimum up/down rows between two fixed values are left out (``specs/market_simulation/m2a/spec.md``, hand
derivations there).

Tiny models built from the schema JSON (never a checked-in ``.sqlite``), with the helpers of
``test_market_fixes``.  Timeline t01..t08, 1 h, one period p1; node ``elec`` (penalty 10 000 CUR/MWh both ways);
``gas`` 100 MW at 30 CUR/MWh without online variables.  The cases use t01..t04 of the demand (t05..t08 repeat it).
"""
from __future__ import annotations

import polars as pl
import pytest
import spinedb_api as api

from tests._support.coded_warnings import capture_coded
from tests.engine._lp_rows import row_terms
from tests.engine._unit_db import build, utf8
from tests.engine.test_market_fixes import (
    STEPS,
    design,
    fixes,
    flow_mw,
    online_of,
    realized,
    run,
    series,
    stage,
    tmap,
)

pytestmark = pytest.mark.solver


def _gas() -> tuple[list, list]:
    return ([("unit", "gas"), ("unit__outputNode", ("gas", "elec"))],
            [("unit", "gas", "existing", 100.0), ("unit", "gas", "efficiency", 1.0),
             ("unit__outputNode", ("gas", "elec"), "other_operational_cost", 30.0)])


def _repeat(four: list[float]) -> api.Map:
    return series(four + four)


def wind_case():
    """wind 100 MW, upper_limit profile 1.0, 0.2, … ; demand 100."""
    g_ent, g_val = _gas()
    entities = [("unit", "wind"), ("unit__outputNode", ("wind", "elec")), ("profile", "wp"),
                ("unit__node__profile", ("wind", "elec", "wp")), ("group", "res"), ("group__unit", ("res", "wind")),
                *g_ent]
    values = [("node", "elec", "inflow", _repeat([-100.0] * 4)),
              ("unit", "wind", "existing", 100.0), ("unit", "wind", "efficiency", 1.0),
              ("profile", "wp", "profile", _repeat([1.0, 0.2, 1.0, 0.2])),
              ("unit__node__profile", ("wind", "elec", "wp"), "profile_method", "upper_limit"), *g_val]
    return entities, values, [("unit", "wind"), ("unit", "gas"), ("profile", "wp")]


def _coal(availability: list[float] | None, demand: list[float]):
    g_ent, g_val = _gas()
    entities = [("unit", "coal"), ("unit__outputNode", ("coal", "elec")), ("group", "thermal"),
                ("group__unit", ("thermal", "coal")), *g_ent]
    values = [("node", "elec", "inflow", _repeat([-x for x in demand])),
              ("unit", "coal", "existing", 100.0), ("unit", "coal", "efficiency", 1.0),
              ("unit", "coal", "startup_method", "integer"), ("unit", "coal", "min_load", 0.5),
              ("unit__outputNode", ("coal", "elec"), "other_operational_cost", 10.0), *g_val]
    if availability is not None:
        values.append(("unit", "coal", "availability", _repeat(availability)))
    return entities, values, [("unit", "coal"), ("unit", "gas")]


def outage_case():
    return _coal([1.0, 0.2, 1.0, 1.0], [50.0] * 4)


def min_load_case():
    return _coal(None, [0.0, 80.0, 0.0, 80.0])


def ramp_case():
    """gen 100 MW at 10, ramp limit 0.005 / min on its output (30 MW in one hour); demand 0, 30, 60, 90."""
    g_ent, g_val = _gas()
    entities = [("unit", "gen"), ("unit__outputNode", ("gen", "elec")), ("group", "slow"),
                ("group__unit", ("slow", "gen")), *g_ent]
    values = [("node", "elec", "inflow", _repeat([0.0, -30.0, -60.0, -90.0])),
              ("unit", "gen", "existing", 100.0), ("unit", "gen", "efficiency", 1.0),
              ("unit__outputNode", ("gen", "elec"), "other_operational_cost", 10.0),
              ("unit__outputNode", ("gen", "elec"), "ramp_method", "ramp_limit"),
              ("unit__outputNode", ("gen", "elec"), "ramp_speed_up", 0.005),
              ("unit__outputNode", ("gen", "elec"), "ramp_speed_down", 0.005), *g_val]
    return entities, values, [("unit", "gen"), ("unit", "gas")]


def _two_hour_day_ahead(decision: str, group: str) -> dict:
    return stage(4.0, 4.0, "full2", new_stepduration=2.0, fixes=fixes(decision, group))


def _cells(param) -> dict[str, float]:
    if param is None:
        return {}
    frame = utf8(param.frame).sort("t")
    return dict(zip(frame["t"].to_list(), (round(v, 6) for v in frame["value"].to_list())))


def test_a_wind_fix_above_the_real_time_forecast_is_capped_to_it(tmp_path):
    """da at 2 h steps sees the profile mean 0.6: wind 60 MW.  rt hourly holds 60 where the profile allows 100 and
    20 where it allows 20; gas covers the rest."""
    solves = {"market": design("da", "rt"), "rt": stage(1.0, 1.0), "da": _two_hour_day_ahead("flow", "res")}
    with capture_coded() as got:
        steps = run(tmp_path, wind_case, solves, ["market"], timesets=("full", "full2"))
    assert flow_mw(steps["da_roll_0"], "wind") == {"t01": 60.0, "t03": 60.0}
    assert realized(steps, "rt", lambda s: flow_mw(s, "wind")) == dict(zip(STEPS, [60.0, 20.0] * 4))
    assert realized(steps, "rt", lambda s: flow_mw(s, "gas")) == dict(zip(STEPS, [40.0, 80.0] * 4))
    assert _cells(steps["rt_roll_1"].flex_data.p_fix_flow) == {"t02": 20.0}
    assert got.names("W-0599") == ["wind"]
    assert "rt decided at 1 h: step (p1, t02) wind (wind -> elec): 60 -> 20 MW (profile upper limit)" in got.detail(
        "W-0599", "wind")


def test_an_online_fix_above_the_units_an_outage_leaves_is_lowered(tmp_path):
    """da at 2 h steps sees availability 0.6 ≥ min load 0.5 over t01–t02: coal online 1.  rt1 (t02, t03): the
    derated capacity holds 0.2 / 0.5 = 0.4 units at t02 → 0 whole units; t03 keeps its fix (the outage does not
    release the later fixes)."""
    solves = {"market": design("da", "rt"), "rt": stage(1.0, 2.0), "da": _two_hour_day_ahead("online", "thermal")}
    steps = run(tmp_path, outage_case, solves, ["market"], timesets=("full", "full2"))
    assert online_of(steps["da_roll_0"], "coal") == {"t01": 1.0, "t03": 1.0}
    assert _cells(steps["rt_roll_1"].flex_data.p_fix_online) == {"t02": 0.0, "t03": 1.0}
    assert realized(steps, "rt", lambda s: online_of(s, "coal")) == dict(zip(STEPS, [1.0, 0.0, 1.0, 1.0] * 2))
    assert realized(steps, "rt", lambda s: flow_mw(s, "gas")) == dict(zip(STEPS, [0.0, 50.0, 0.0, 0.0] * 2))


def test_a_flow_fix_below_min_load_lowers_the_fixed_units_online(tmp_path):
    """da hourly: coal online 0, 1 and 0, 80 MW.  rt at 2 h steps reads online 0.5 (→ 1 unit) and 40 MW < 50 MW of
    min load: the units online fall to floor(40 / 50) = 0 and the flow to what 0 units hold, 0; gas serves 40."""
    solves = {"market": design("da", "rt"), "rt": stage(2.0, 2.0, "full2", new_stepduration=2.0),
              "da": stage(4.0, 4.0, fixes=tmap({"online": "thermal", "flow": "thermal"}, "decision_type"))}
    steps = run(tmp_path, min_load_case, solves, ["market"], timesets=("full", "full2"))
    assert online_of(steps["da_roll_0"], "coal") == dict(zip(STEPS[:4], [0.0, 1.0, 0.0, 1.0]))
    assert flow_mw(steps["da_roll_0"], "coal") == dict(zip(STEPS[:4], [0.0, 80.0, 0.0, 80.0]))
    assert _cells(steps["rt_roll_0"].flex_data.p_fix_online) == {"t01": 0.0}
    assert _cells(steps["rt_roll_0"].flex_data.p_fix_flow) == {"t01": 0.0}
    assert realized(steps, "rt", lambda s: flow_mw(s, "gas")) == {"t01": 40.0, "t03": 40.0, "t05": 40.0, "t07": 40.0}


def _ramp_rows(step) -> set[str]:
    return {name.split(",")[-1].rstrip("]") for name in row_terms(build(step.flex_data), "ramp_sink_up_constraint")}


def test_ramp_rows_between_two_fixed_steps_are_left_out(tmp_path):
    """da0 fixes gen 0, 30 for t01, t02 (jump 2); rt0 (t01..t03, before da1 fixes t03): no row at t01 (first step),
    none at t02 (t01 and t02 fixed), one at t03 (t02 fixed, t03 free).  The rolling rt alone has rows at t02 and
    t03."""
    solves = {"market": design("da", "rt"), "rt": stage(1.0, 3.0),
              "da": stage(2.0, 4.0, fixes=fixes("flow", "slow"))}
    steps = run(tmp_path, ramp_case, solves, ["market"])
    assert _cells(steps["rt_roll_0"].flex_data.p_fix_flow) == {"t01": 0.0, "t02": 30.0}
    assert _ramp_rows(steps["rt_roll_0"]) == {"t03"}
    plain = run(tmp_path / "plain", ramp_case, {"rt": {"solve_mode": "rolling_window", **stage(1.0, 3.0)}}, ["rt"])
    assert _ramp_rows(plain["rt_roll_0"]) == {"t02", "t03"}


# ---------------------------------------------------------------------------
# The ledger keeps a lowered value (pure)
# ---------------------------------------------------------------------------


def test_the_ledger_keeps_a_lowered_value():
    """A 2 h writer fixes 60 MW over t01, t02.  A 2 h reader lowers its step to 20: both clock steps scale by 1/3,
    so an hourly reader then gets 20, 20 (never the 60 again)."""
    from flextool.engine.solve._fix_ledger import FixLedger
    from tests.engine.test_market_fixes import _flow, _ledger_time, _read, _roll

    ledger = FixLedger([("p1", t, float(i), 1.0) for i, t in enumerate(STEPS)])
    coarse = [("t01", 2.0)]
    ledger.write(_roll(0.0, 2.0), _flow({"t01": 60.0}), _ledger_time(coarse))
    lowered = pl.DataFrame({"process": ["u"], "source": ["u"], "sink": ["n"], "period": ["p1"], "step": ["t01"],
                            "before": [60.0], "after": [20.0]})
    ledger.lower({"flow": lowered}, _ledger_time(coarse))
    assert _read(ledger, [("t01", 1.0), ("t02", 1.0)]) == {"t01": 20.0, "t02": 20.0}


def test_min_time_rows_between_fixed_online_are_left_out():
    """Steps t1..t4 in a row; min up-time look-back of 2 steps (row t: back t−1, t; t1: back t1).  Online fixed at
    t1..t3: the rows at t1, t2, t3 read only fixed values (t1 has no predecessor: a free or carried start) and go;
    t4 (free) stays.  Fixed at t2, t3 only: the row at t2 reads the start-up at t1 (free), the row at t3 the start-up
    at t2 relative to t1 (free): both stay."""
    from types import SimpleNamespace

    from polar_high import Param

    from flextool.engine.preprocess.flex_data._fix_caps import market_min_time_rows_between_fixes

    steps = ["t1", "t2", "t3", "t4"]
    link = pl.DataFrame({"d": ["p"] * 3, "t": steps[1:], "d_previous": ["p"] * 3, "t_previous": steps[:-1]})
    backs = [("t1", "t1"), ("t2", "t1"), ("t2", "t2"), ("t3", "t2"), ("t3", "t3"), ("t4", "t3"), ("t4", "t4")]
    lookback = pl.DataFrame({"p": ["u"] * 7, "d": ["p"] * 7, "t": [b[0] for b in backs], "d_back": ["p"] * 7,
                             "t_back": [b[1] for b in backs]})

    def rows_left(fixed: list[str]) -> list[str]:
        fd = SimpleNamespace(
            p_fix_online=Param(("p", "d", "t"), pl.DataFrame({"p": ["u"] * len(fixed), "d": ["p"] * len(fixed),
                                                             "t": fixed, "value": [1.0] * len(fixed)})),
            dt_ramp_link=link, dt_online_wrap=None, uptime_lookback=lookback,
            pdt_uptime_set=lookback.select("p", "d", "t").unique(maintain_order=True),
            downtime_lookback=None, pdt_downtime_set=None)
        market_min_time_rows_between_fixes(fd)
        return [] if fd.pdt_uptime_set is None else fd.pdt_uptime_set["t"].to_list()

    assert rows_left(["t1", "t2", "t3"]) == ["t4"]
    assert rows_left(["t2", "t3"]) == steps


def test_a_whole_unit_fix_that_rounds_within_the_limit_is_stored_as_its_count():
    """A 3 h step reads an hourly integer fix 0, 0, 1 as 0.333 (held as 0 units) where the outage limit is 0 units:
    nothing is lowered, but the stored fix becomes 0 so the outage rule (W-0592, on the stored value) does not
    release the later fixes; the ledger keeps the mean (before = after)."""
    from flextool.engine.preprocess.flex_data._fix_caps import _Lowering, _online_caps

    online = pl.DataFrame({"p": ["coal", "coal"], "d": ["p1", "p1"], "t": ["t01", "t04"], "value": [1 / 3, 1.25]})
    online = online.with_columns(__before=pl.col("value"))
    units = pl.DataFrame({"p": ["coal", "coal"], "d": ["p1", "p1"], "t": ["t01", "t04"], "cap": [0.0, 1.2],
                          "integer": [True, True]})
    log = _Lowering()
    out = _online_caps(online, units, log)
    assert out["value"].to_list() == [0.0, 1.0]
    assert out["__before"].to_list() == out["value"].to_list()
    assert log.lines == {}
