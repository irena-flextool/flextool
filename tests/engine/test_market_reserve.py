"""Reserve awards of a market design: a planning stage fixes them, the later stages hold them, and a realization
releases a reserve whose ``realization_release_method`` is ``release`` (``specs/market_simulation/m3/spec.md``, hand
derivations there).

Tiny models built from the schema JSON (never a checked-in ``.sqlite``), with the helpers of ``test_market_fixes``.
Timeline t01..t08, 1 h, one period p1 (the four-hour pattern repeats); node ``elec`` (penalty 10 000 CUR/MWh both
ways).  ``coal`` 100 MW at 10 CUR/MWh (group ``thermal``) is the only provider of the upward reserve ``primary`` at
``elec`` (max_share 1); ``gas`` 100 MW at 30.  Group ``area`` = {elec} has a ``timeseries_only`` requirement at
``penalty_reserve`` 50 CUR/MWh.  A roll's objective is its cost × 8 760 / 8 (the 8 h timeline is one year).
"""
from __future__ import annotations

import functools

import polars as pl
import pytest

from tests._support.coded_warnings import capture_coded
from tests.engine._lp_rows import row_terms
from tests.engine._unit_db import build, utf8
from tests.engine.test_market_fixes import STEPS, design, fixes, flow_mw, realized, run, series, stage, tmap
from tests.engine.test_market_lowering import ramp_case

pytestmark = pytest.mark.solver

YEAR = 8760.0 / 8.0


def _repeat(four: list[float]):
    return series(four + four)


def reserve_rows(unit: str, reservation: list[float], penalty: float = 50.0) -> tuple[list, list]:
    """The reserve ``primary`` (up) of group ``area`` = {elec}, provided by *unit* alone."""
    entities = [("reserve", "primary"), ("group", "area"), ("group__node", ("area", "elec")),
                ("reserve__upDown__group", ("primary", "up", "area")),
                ("reserve__upDown__unit__node", ("primary", "up", unit, "elec"))]
    values = [("reserve__upDown__group", ("primary", "up", "area"), "reserve_method", "timeseries_only"),
              ("reserve__upDown__group", ("primary", "up", "area"), "reservation", _repeat(reservation)),
              ("reserve__upDown__group", ("primary", "up", "area"), "penalty_reserve", penalty),
              ("reserve__upDown__unit__node", ("primary", "up", unit, "elec"), "max_share", 1.0)]
    return entities, values


def coal_case(demand: float, reservation: list[float], availability: "list[float] | None" = None,
              release: "str | None" = None) -> tuple[list, list, list]:
    r_ent, r_val = reserve_rows("coal", reservation)
    entities = [("unit", "coal"), ("unit", "gas"), ("unit__outputNode", ("coal", "elec")),
                ("unit__outputNode", ("gas", "elec")), ("group", "thermal"), ("group__unit", ("thermal", "coal")),
                *r_ent]
    values = [("node", "elec", "inflow", _repeat([-demand] * 4)), *r_val]
    for unit, cost in (("coal", 10.0), ("gas", 30.0)):
        values += [("unit", unit, "existing", 100.0), ("unit", unit, "efficiency", 1.0),
                   ("unit__outputNode", (unit, "elec"), "other_operational_cost", cost)]
    if availability is not None:
        values.append(("unit", "coal", "availability", _repeat(availability)))
    if release is not None:
        values.append(("reserve", "primary", "realization_release_method", release))
    return entities, values, [("unit", "coal"), ("unit", "gas")]


def _da(decisions: "dict[str, str] | None" = None) -> dict:
    """The day-ahead stage at 2 h steps (own timeset), jump 4, horizon 4."""
    return stage(4.0, 4.0, "full2", new_stepduration=2.0,
                 fixes=tmap(decisions, "decision_type") if decisions else fixes("reserve", "thermal"))


def _run(tmp_path, case, rt: dict, **da) -> dict:
    solves = {"market": design("da", "rt"), "rt": rt, "da": _da(**da)}
    return run(tmp_path, case, solves, ["market"], timesets=("full", "full2"))


def _cells(param) -> dict[str, float]:
    if param is None:
        return {}
    frame = utf8(param.frame).sort("t")
    return dict(zip(frame["t"].to_list(), (round(v, 6) for v in frame["value"].to_list())))


def award_mw(step, unit: str = "coal") -> dict[str, float]:
    us = float(utf8(step.flex_data.p_unitsize.frame).filter(pl.col("p") == unit)["value"][0])
    rows = utf8(step.solution.value("v_reserve")).filter(pl.col("p") == unit).sort("d", "t")
    return dict(zip(rows["t"].to_list(), (round(v * us, 6) for v in rows["value"].to_list())))


def realization_cost(steps: dict) -> float:
    """The objective of the realization rolls, in CUR per hour of the timeline."""
    return sum(s.solution.obj for name, s in steps.items() if name.startswith("rt_roll_")) / YEAR


HOLD = functools.partial(coal_case, 90.0, [40.0, 0.0, 40.0, 0.0])


@pytest.fixture(scope="module")
def held(tmp_path_factory) -> dict:
    return _run(tmp_path_factory.mktemp("held"), HOLD, stage(1.0, 1.0))


def test_day_ahead_fixes_the_award_of_the_thermal_group(held):
    """da at 2 h steps sees the mean requirement 20: coal 80 + award 20 (a short MW costs 50 > the 20 a coal MWh
    saves), gas 10."""
    assert award_mw(held["da_roll_0"]) == {"t01": 20.0, "t03": 20.0}
    assert flow_mw(held["da_roll_0"], "coal") == {"t01": 80.0, "t03": 80.0}


def test_real_time_holds_the_award_whatever_its_requirement(held):
    """rt holds 20 MW at every hour: at t01 (requirement 40) 20 MW are short (1 000), at t02 (requirement 0) coal
    still stops at 80.  Per four hours 2 · (800 + 300 + 1 000) + 2 · (800 + 300) = 6 400."""
    assert realized(held, "rt", award_mw) == dict.fromkeys(STEPS, 20.0)
    assert realized(held, "rt", lambda s: flow_mw(s, "coal")) == dict.fromkeys(STEPS, 80.0)
    assert _cells(held["rt_roll_1"].flex_data.p_fix_reserve) == {"t02": 20.0}
    assert realization_cost(held) == pytest.approx(2 * 6400.0, rel=1e-9)


def test_without_the_design_real_time_decides_its_own_award(tmp_path):
    """The rolling rt alone: t01 coal 60 + award 40, gas 30 (1 500); t02 coal 90 (900): 4 800 per four hours."""
    steps = run(tmp_path, HOLD, {"rt": {"solve_mode": "rolling_window", **stage(1.0, 1.0)}}, ["rt"])
    assert sum(s.solution.obj for s in steps.values()) / YEAR == pytest.approx(2 * 4800.0, rel=1e-9)


@pytest.mark.parametrize("method", ["keep", "release"])
def test_the_realization_keeps_or_releases_the_award(tmp_path, method):
    """keep (as no value): 6 400 per four hours.  release: rt has no requirement and holds no award, coal 90 every
    hour: 3 600, 2 800 less.  The day-ahead stage is not the realization: its award stays 20."""
    steps = _run(tmp_path, functools.partial(HOLD, release=method), stage(1.0, 1.0))
    assert award_mw(steps["da_roll_0"]) == {"t01": 20.0, "t03": 20.0}
    if method == "keep":
        assert realization_cost(steps) == pytest.approx(2 * 6400.0, rel=1e-9)
        return
    # t01, t03: held at 0; t02, t04: no requirement and no fix, so no award columns at all
    assert {t: v for name, step in steps.items() if name.startswith("rt_roll_")
            for t, v in award_mw(step).items()} == dict.fromkeys(STEPS[::2], 0.0)
    assert realized(steps, "rt", lambda s: flow_mw(s, "coal")) == dict.fromkeys(STEPS, 90.0)
    assert realization_cost(steps) == pytest.approx(2 * 3600.0, rel=1e-9)
    assert steps["rt_roll_0"].flex_data.p_fix_reserve is None


def test_only_the_realized_steps_are_released(tmp_path):
    """rt with horizon 2: roll 0 realizes t01 only, so t02 keeps its fixed award and its requirement row."""
    steps = _run(tmp_path, functools.partial(HOLD, release="release"), stage(1.0, 2.0))
    fd = steps["rt_roll_0"].flex_data
    assert utf8(fd.reserve_released_dt).rows() == [("primary", "p1", "t01")]
    assert _cells(fd.p_fix_reserve) == {"t02": 20.0}
    assert {name.split(",")[-1].rstrip("]") for name in row_terms(build(fd), "reserveBalance_timeseries_eq")} == {
        "t02"}
    assert {name.split(",")[-1].rstrip("]") for name in row_terms(build(fd), "reserve_fix_eq")} == {"t01", "t02"}


OUTAGE = functools.partial(coal_case, 80.0, [20.0] * 4, availability=[1.0, 0.1, 1.0, 1.0])


def test_an_award_above_the_reserve_capability_is_lowered(tmp_path):
    """da (mean availability 0.55 over t01–t02): coal 35 + award 20, gas 45.  rt at t02 can hold 1 · 0.1 · 100 = 10
    MW: the award is lowered to 10 (W-0599), coal runs 0 there and no slack is used."""
    with capture_coded() as got:
        steps = _run(tmp_path, OUTAGE, stage(1.0, 1.0))
    assert award_mw(steps["da_roll_0"]) == {"t01": 20.0, "t03": 20.0}
    assert flow_mw(steps["da_roll_0"], "coal") == {"t01": 35.0, "t03": 80.0}
    assert _cells(steps["rt_roll_1"].flex_data.p_fix_reserve) == {"t02": 10.0}
    assert award_mw(steps["rt_roll_1"]) == {"t02": 10.0}
    assert got.names("W-0599") == ["coal"]
    assert "rt decided at 1 h: step (p1, t02) coal primary up at elec: 20 -> 10 MW (reserve capability)" in (
        got.detail("W-0599", "coal"))
    assert got.names("W-0701") == []


def test_an_award_the_fixed_flow_leaves_no_room_for_takes_the_slack(tmp_path):
    """da fixes the flow too: coal 35 at t01–t02.  rt at t02: the flow is lowered to 10 and the award to 10, but flow +
    award ≤ 10: the award's slack takes 10 MW at the reserve penalty 50 (the flow's would cost 10 000), W-0701."""
    with capture_coded() as got:
        steps = _run(tmp_path, OUTAGE, stage(1.0, 1.0), decisions={"reserve": "thermal", "flow": "thermal"})
    assert _cells(steps["rt_roll_1"].flex_data.p_fix_flow) == {"t02": 10.0}
    assert award_mw(steps["rt_roll_1"]) == {"t02": 0.0}
    assert flow_mw(steps["rt_roll_1"], "coal") == {"t02": 10.0}
    assert got.names("W-0701") == ["coal"]
    assert "fixed 10 MW, held 0 MW (10 MW at the reserve penalty)" in got.detail("W-0701", "coal")
    # t02: coal 10 · 10 + gas 70 · 30 + award slack 10 · 50 + shortfall 20 · 50
    assert steps["rt_roll_1"].solution.obj / YEAR == pytest.approx(100.0 + 2100.0 + 500.0 + 1000.0, rel=1e-9)


def _ramp_reserve_case():
    entities, values, active = ramp_case()
    r_ent, r_val = reserve_rows("gen", [10.0] * 4, penalty=5000.0)
    return [*entities, *r_ent], [*values, *r_val], active


def test_a_ramp_row_between_two_fixed_steps_limits_the_reserve(tmp_path):
    """gen (ramp room 30 MW in an hour) holds 10 MW up: da fixes gen 0, 20 for t01, t02.  rt0 (t01..t03): the up row
    at t02 (both steps fixed) stays as a reserve-only row (no flow term), as the one at t01 (no predecessor); the down
    row at t02, which holds no reserve of gen, is left out."""
    solves = {"market": design("da", "rt"), "rt": stage(1.0, 3.0),
              "da": stage(2.0, 4.0, fixes=fixes("flow", "slow"))}
    steps = run(tmp_path, _ramp_reserve_case, solves, ["market"])
    fd = steps["rt_roll_0"].flex_data
    assert _cells(fd.p_fix_flow) == {"t01": 0.0, "t02": 20.0}
    up = row_terms(build(fd), "ramp_sink_up_constraint")
    assert {name.split(",")[-1].rstrip("]") for name in up} == {"t01", "t02", "t03"}
    t02 = next(terms for name, terms in up.items() if name.endswith("t02]"))
    assert [c for c in t02 if c.startswith("v_flow")] == []
    assert [c for c in t02 if c.startswith("v_reserve")] != []
    down = row_terms(build(fd), "ramp_sink_down_constraint")
    assert {name.split(",")[-1].rstrip("]") for name in down} == {"t03"}


def test_a_release_over_part_of_a_coarse_step_keeps_the_provider_fine():
    """A coarse provider u (one 2 h step t01–t02) of a reserve the realization releases at t01 only: one award per
    coarse step would also hold u's reserve at 0 at t02, which keeps its requirement — u keeps the solve's steps."""
    from types import SimpleNamespace

    from flextool.engine.preprocess.flex_data._coarse import coarse_pin_varies

    prundt = pl.DataFrame({"p": ["u", "u"], "r": ["primary"] * 2, "ud": ["up"] * 2, "n": ["elec"] * 2,
                           "d": ["p1"] * 2, "t": ["t01", "t02"]})
    steps = pl.DataFrame({"p": ["u", "u"], "d": ["p1"] * 2, "b_first": ["t01"] * 2, "t": ["t01", "t02"]})
    fd = SimpleNamespace(prundt=prundt, reserve_released_dt=pl.DataFrame({"r": ["primary"], "d": ["p1"],
                                                                          "t": ["t01"]}))
    assert coarse_pin_varies(fd, steps) == {"u"}
    fd.reserve_released_dt = pl.DataFrame({"r": ["primary"] * 2, "d": ["p1"] * 2, "t": ["t01", "t02"]})
    assert coarse_pin_varies(fd, steps) == set()
