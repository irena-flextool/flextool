"""The fix ledger of a market design: a planning stage's units online and flows hold in the later stages
(``specs/market_simulation/m1c/spec.md``, hand derivations there).

Tiny models built from the schema JSON (never a checked-in ``.sqlite``).  Timeline ``tl``: t01..t08, 1 h steps, one
period p1 (the clock: hour h is the start of step t(h+1)).  Node ``elec`` (penalty 10 000 CUR/MWh both ways).  The
realization stage ``rt`` rolls hourly with a one-hour horizon (myopic).

* Case 1 (online): ``coal`` and ``gas``, 100 MW each (one unit), integer start-ups, min load 0.5; coal costs 10 and
  starts for 4 000, gas 30 and 1 200.  Demand 0, 0, 100, 100, 100, 150, 100, 150.  ``da`` (jump 4, horizon 4) fixes
  the units online of group ``thermal`` = {coal}.
* Case 2 (flow): ``gas`` 100 MW at 30, storage ``res`` 50 MWh full at the start, ``hydro`` res → elec 100 MW at no
  cost.  Demand 50, 150 at t04.  ``id`` (jump 4, horizon 4) fixes the flows of group ``hydro``.
* Case 3 (expiry): case 1 with ``da`` horizon 6 and ``rt`` horizon 2.
* Case 4 (line with a floor): ``gas`` 100 MW at 30, demand 10; a line of 100 MW from elec to a market that charges 1 for
  each MWh it takes, with a *lower_limit* profile of 0.2 and 0.6 in turn, or the same line written from the market, with an
  *upper_limit* of −0.2 and −0.6 on its signed flow.  ``id`` (2 h steps) fixes the flow of the line.
* Case 5 (line with a limit): the line of case 4 with an *upper_limit* or a *fixed* profile of 0.2 and 0.6 in turn (from the
  market a *lower_limit* or *fixed* one of −0.2 and −0.6); the market pays −10 and 130 in turn.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
import spinedb_api as api

from flextool.engine.input._storage_view import NODE_PARAMETERS
from tests.db_utils import new_db, storage_rows
from tests.engine._unit_db import utf8

ALT, SCENARIO = "market", "market_s"
STEPS = [f"t{i:02d}" for i in range(1, 9)]


def tmap(data: dict, index_name: str = "time") -> api.Map:
    return api.Map(list(data), list(data.values()), index_name=index_name)


def series(values: list[float]) -> api.Map:
    return tmap(dict(zip(STEPS, values)))


def timed(timeset: str = "full", **extra) -> dict:
    return {"period_timeset": tmap({"p1": timeset}, "period"), "years_represented": tmap({"p1": 1.0}, "period"),
            "realized_periods": api.Array(["p1"]), **extra}


def stage(jump: float, horizon: float, timeset: str = "full", **extra) -> dict:
    return timed(timeset, rolling_solve_jump=jump, rolling_solve_horizon=horizon, **extra)


def design(*stages: str) -> dict:
    return timed(solve_mode="market_design", market_stages=api.Array(list(stages)))


def fixes(decision: str, group: str) -> api.Map:
    return tmap({decision: group}, "decision_type")


def online_case() -> tuple[list, list, list]:
    entities = [("unit", "coal"), ("unit", "gas"), ("unit__outputNode", ("coal", "elec")),
                ("unit__outputNode", ("gas", "elec")), ("group", "thermal"), ("group__unit", ("thermal", "coal"))]
    values = [("node", "elec", "inflow", series([0.0, 0.0, -100.0, -100.0, -100.0, -150.0, -100.0, -150.0]))]
    for unit, cost, startup in (("coal", 10.0, 40.0), ("gas", 30.0, 12.0)):
        values += [("unit", unit, "existing", 100.0), ("unit", unit, "efficiency", 1.0),
                   ("unit", unit, "startup_method", "integer"), ("unit", unit, "startup_cost", startup),
                   ("unit", unit, "min_load", 0.5),
                   ("unit__outputNode", (unit, "elec"), "other_operational_cost", cost)]
    return entities, values, [("unit", "coal"), ("unit", "gas")]


def flow_case() -> tuple[list, list, list]:
    entities = [("unit", "gas"), ("unit", "hydro"), ("node", "res"), ("unit__outputNode", ("gas", "elec")),
                ("unit__inputNode", ("hydro", "res")), ("unit__outputNode", ("hydro", "elec")),
                ("group", "hydro"), ("group__unit", ("hydro", "hydro"))]
    values = [("node", "elec", "inflow", series([-50.0, -50.0, -50.0, -150.0, -50.0, -50.0, -50.0, -50.0])),
              ("unit", "gas", "existing", 100.0), ("unit", "gas", "efficiency", 1.0),
              ("unit__outputNode", ("gas", "elec"), "other_operational_cost", 30.0),
              ("unit", "hydro", "existing", 100.0), ("unit", "hydro", "efficiency", 1.0)]
    res = {"unit_size_energy": 50.0, "number_of_existing_storages": 1.0, "storage_binding_method": "bind_forward_only",
           "storage_start_end_method": "fix_start", "storage_state_start": 1.0, "penalty_up": 20000.0,
           "penalty_down": 20000.0}
    values += [("node", "res", k, v) for k, v in res.items() if k not in NODE_PARAMETERS]
    s_entities, s_values = storage_rows("res", **{k: v for k, v in res.items() if k in NODE_PARAMETERS})
    entities += [tuple(e) for e in s_entities]
    values += [tuple(v) for v in s_values]
    return entities, values, [("unit", "gas"), ("unit", "hydro"), ("node", "res"), ("storage", "res")]


#: ``{line: (transfer_method, first node, second node, the sign of its flow towards mkt)}``.
LINES = {"one_way": ("unidirectional", "elec", "mkt", 1.0), "lossless": ("no_losses_no_variable_cost", "elec", "mkt", 1.0),
         "lossless_from_market": ("no_losses_no_variable_cost", "mkt", "elec", -1.0)}
#: A limit on the flow towards mkt is the opposite one on the signed flow of a line written from the market.
MIRRORED = {"lower_limit": "upper_limit", "upper_limit": "lower_limit", "fixed": "fixed"}


def line_case(transfer_method: str, first: str, second: str, sign: float, method: str = "lower_limit", price=-1.0,
              shares=None, **fees: float) -> tuple[list, list, list]:
    """The line with a *method* profile on its flow towards mkt: 0.2 and 0.6 in turn, or the map that *shares* makes of the
    *sign*; mkt pays *price*."""
    entities = [("unit", "gas"), ("unit__outputNode", ("gas", "elec")), ("node", "mkt"), ("commodity", "power"),
                ("commodity__node", ("power", "mkt")), ("connection", "line"),
                ("connection__node__node", ("line", first, second)), ("profile", "share"),
                ("connection__profile", ("line", "share")), ("group", "lines"), ("group__connection", ("lines", "line"))]
    values = [("node", "elec", "inflow", series([-10.0] * 8)), ("node", "mkt", "node_type", "commodity"),
              ("commodity", "power", "price", price),
              ("unit", "gas", "existing", 100.0), ("unit", "gas", "efficiency", 1.0),
              ("unit__outputNode", ("gas", "elec"), "other_operational_cost", 30.0),
              ("connection", "line", "existing", 100.0), ("connection", "line", "efficiency", 1.0),
              ("connection", "line", "transfer_method", transfer_method),
              ("profile", "share", "profile", series([0.2 * sign, 0.6 * sign] * 4) if shares is None else shares(sign)),
              ("connection__profile", ("line", "share"), "profile_method", method if sign > 0 else MIRRORED[method]),
              *(("connection__profile", ("line", "share"), fee, value) for fee, value in fees.items())]
    return entities, values, [("unit", "gas"), ("node", "mkt"), ("connection", "line")]


def build_db(tmp_dir: Path, case, solves: dict[str, dict], *, top: list[str], timesets=("full",)) -> str:
    case_entities, case_values, active = case()
    entities = [("model", "flextool"), ("timeline", "tl"), ("node", "elec"), *case_entities]
    entities += [("timeset", ts) for ts in timesets] + [("solve", s) for s in solves]
    values = [
        ("model", "flextool", "solves", api.Array(top)),
        ("timeline", "tl", "timestep_duration", tmap({t: 1.0 for t in STEPS})),
        ("node", "elec", "node_type", "balance"),
        ("node", "elec", "penalty_up", 10000.0),
        ("node", "elec", "penalty_down", 10000.0),
        *case_values,
    ]
    for ts in timesets:
        values += [("timeset", ts, "timeline", "tl"), ("timeset", ts, "timeset_duration", tmap({"t01": 8.0}))]
    for solve, params in solves.items():
        values += [("solve", solve, par, val) for par, val in params.items()]
    return new_db(Path(tmp_dir) / "market.sqlite", alternatives=[(ALT, "")], scenarios=[(SCENARIO, False, "")],
                  scenario_alternatives=[(SCENARIO, ALT, None)], entities=entities,
                  entity_alternatives=[(c, (e,), ALT, True) for c, e in [("node", "elec"), *active]],
                  parameter_values=[(c, e, p, v, ALT) for c, e, p, v in values])


def run(tmp_path: Path, case, solves: dict, top: list[str], **kw) -> dict:
    from flextool.engine import run_chain_from_db

    tmp_path.mkdir(parents=True, exist_ok=True)
    url = build_db(tmp_path, case, solves, top=top, **kw)
    steps = run_chain_from_db(url, SCENARIO, work_folder=tmp_path / "work", keep_solutions=True)
    for step in steps.values():
        assert step.solution is not None
    return steps


def online_of(step, unit: str) -> dict[str, float]:
    """``{step: units online}`` of *unit* in a solved sub-solve."""
    rows = utf8(step.solution.value("v_online_integer")).filter(pl.col("p") == unit).sort("d", "t")
    return dict(zip(rows["t"].to_list(), (round(v, 6) for v in rows["value"].to_list())))


def flow_mw(step, unit: str) -> dict[str, float]:
    """``{step: MW}`` of *unit*'s output flow in a solved sub-solve."""
    us = float(utf8(step.flex_data.p_unitsize.frame).filter(pl.col("p") == unit)["value"][0])
    rows = utf8(step.solution.value("v_flow")).filter((pl.col("p") == unit) & (pl.col("sink") == "elec"))
    rows = rows.sort("d", "t")
    return dict(zip(rows["t"].to_list(), (round(v * us, 6) for v in rows["value"].to_list())))


def line_mw(step, period: str | None = None) -> dict[str, float]:
    """``{step: MW}`` that ``line`` carries from elec to mkt, less what it carries back, in a solved sub-solve (in its
    forecast *period*)."""
    us = float(utf8(step.flex_data.p_unitsize.frame).filter(pl.col("p") == "line")["value"][0])
    net: dict[str, float] = {}
    for name in {"v_flow", "v_flow_back"} & set(step.solution._vars):
        rows = utf8(step.solution.value(name)).filter((pl.col("p") == "line") & (pl.col("d") == (period or pl.col("d"))))
        for source, t, value in rows.select("source", "t", "value").iter_rows():
            forward = (source == "elec") == (name == "v_flow")
            net[t] = net.get(t, 0.0) + (value if forward else -value) * us
    return {t: round(net[t], 6) for t in sorted(net)}


def realized(steps: dict, prefix: str, of) -> dict[str, float]:
    """The first step of each realization roll ``<prefix>_roll_<k>`` (its realized step when jump = 1) by *of*."""
    out: dict[str, float] = {}
    for name, step in steps.items():
        if name.startswith(f"{prefix}_roll_"):
            values = of(step)
            first = min(values)
            out[first] = values[first]
    return out


def fixed_cells(step, field: str = "p_fix_online") -> list[str]:
    param = getattr(step.flex_data, field)
    if param is None:
        return []
    return sorted(utf8(param.frame)["t"].to_list())


RT = stage(1.0, 1.0)
DA = stage(4.0, 4.0, fixes=fixes("online", "thermal"))
COAL_PLAN = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


@pytest.fixture(scope="module")
def online_two_stage(tmp_path_factory) -> dict:
    return run(tmp_path_factory.mktemp("online"), online_case, {"market": design("da", "rt"), "da": DA, "rt": RT},
               ["market"])


def test_real_time_holds_the_day_ahead_units_online(online_two_stage):
    steps = online_two_stage
    assert online_of(steps["da_roll_0"], "coal") == dict(zip(STEPS[:4], COAL_PLAN[:4]))
    assert online_of(steps["da_roll_1"], "coal") == dict(zip(STEPS[4:], COAL_PLAN[4:]))
    assert realized(steps, "rt", lambda s: online_of(s, "coal")) == dict(zip(STEPS, COAL_PLAN))


def test_a_unit_outside_the_group_is_decided_again(online_two_stage):
    """gas is not in ``thermal``: da1 keeps it online at t07 (restart 1 200 > 1 000), the myopic rt6 turns it off."""
    steps = online_two_stage
    assert online_of(steps["da_roll_1"], "gas") == dict(zip(STEPS[4:], [0.0, 1.0, 1.0, 1.0]))
    assert realized(steps, "rt", lambda s: online_of(s, "gas")) == dict(
        zip(STEPS, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0]))


def test_without_the_design_real_time_starts_gas(tmp_path):
    """The rolling ``rt`` alone starts gas at t03 (4 200 < 5 000): the fix is what holds coal."""
    steps = run(tmp_path, online_case, {"rt": {"solve_mode": "rolling_window", **RT}}, ["rt"])
    assert online_of(steps["rt_roll_2"], "coal") == {"t03": 0.0}
    assert online_of(steps["rt_roll_2"], "gas") == {"t03": 1.0}


def test_a_coarse_day_ahead_fix_splits_onto_hourly_steps(tmp_path):
    """da at 2 h steps (own timeset): plans coal 0, 1 / 1, 1; real time holds it hour by hour."""
    solves = {"market": design("da", "rt"), "rt": RT,
              "da": stage(4.0, 4.0, "full2", new_stepduration=2.0, fixes=fixes("online", "thermal"))}
    steps = run(tmp_path, online_case, solves, ["market"], timesets=("full", "full2"))
    assert online_of(steps["da_roll_0"], "coal") == {"t01": 0.0, "t03": 1.0}
    assert online_of(steps["da_roll_1"], "coal") == {"t05": 1.0, "t07": 1.0}
    assert realized(steps, "rt", lambda s: online_of(s, "coal")) == dict(zip(STEPS, COAL_PLAN))


def test_a_flow_fix_holds_the_intraday_hydro_schedule(tmp_path):
    solves = {"market": design("id", "rt"), "rt": RT, "id": stage(4.0, 4.0, fixes=fixes("flow", "hydro"))}
    steps = run(tmp_path, flow_case, solves, ["market"])
    plan = [0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.0]
    assert flow_mw(steps["id_roll_0"], "hydro") == dict(zip(STEPS[:4], plan[:4]))
    assert realized(steps, "rt", lambda s: flow_mw(s, "hydro")) == dict(zip(STEPS, plan))
    assert realized(steps, "rt", lambda s: flow_mw(s, "gas")) == dict(
        zip(STEPS, [50.0, 50.0, 50.0, 100.0, 50.0, 50.0, 50.0, 50.0]))


def test_without_the_design_real_time_spends_the_water_first(tmp_path):
    steps = run(tmp_path, flow_case, {"rt": {"solve_mode": "rolling_window", **RT}}, ["rt"])
    assert flow_mw(steps["rt_roll_0"], "hydro") == {"t01": 50.0}


def test_a_flow_fix_averages_onto_a_coarse_real_time(tmp_path):
    """rt at 2 h steps: its step t03 (t03, t04) holds (0 + 50) / 2 = 25 MW."""
    solves = {"market": design("id", "rt"), "id": stage(4.0, 4.0, fixes=fixes("flow", "hydro")),
              "rt": stage(2.0, 2.0, "full2", new_stepduration=2.0)}
    steps = run(tmp_path, flow_case, solves, ["market"], timesets=("full", "full2"))
    assert realized(steps, "rt", lambda s: flow_mw(s, "hydro")) == {"t01": 0.0, "t03": 25.0, "t05": 0.0, "t07": 0.0}
    assert realized(steps, "rt", lambda s: flow_mw(s, "gas")) == {"t01": 50.0, "t03": 75.0, "t05": 50.0, "t07": 50.0}


def test_a_fix_holds_only_in_its_fixing_window(tmp_path):
    """da horizon 6, rt horizon 2: rt3 (t04, t05) is fixed at t04 only — da0 fixed [0, 4), da1 runs at 4; da0's
    plan past its fixing window is no fix (da1 holds none)."""
    solves = {"market": design("da", "rt"), "rt": stage(1.0, 2.0),
              "da": stage(4.0, 6.0, fixing_duration=4.0, fixes=fixes("online", "thermal"))}
    steps = run(tmp_path, online_case, solves, ["market"])
    assert fixed_cells(steps["da_roll_0"]) == [] and fixed_cells(steps["da_roll_1"]) == []
    expected = {k: STEPS[k:k + 2] for k in range(8)}
    expected[3] = ["t04"]
    for k, cells in expected.items():
        assert fixed_cells(steps[f"rt_roll_{k}"]) == cells, k
    assert realized(steps, "rt", lambda s: online_of(s, "coal")) == dict(zip(STEPS, COAL_PLAN))


@pytest.mark.parametrize("line", LINES)
def test_a_flow_fix_below_a_lower_limit_profile_is_released(tmp_path, line):
    """Case 4: id sees the mean floor (20 + 60) / 2 = 40 MW and sends no more, since each MWh costs 30 + 1.  rt holds the 40
    MW where its own floor is 20; where it is 60 the fix is released and the line sends 60.  No fix is broken, so a roll costs
    its gas and what the market charges, (10 + MW) · 30 + MW: 1 540 and 2 160 per hour, as 8 760 / 8 = 1 095 of them."""
    solves = {"market": design("id", "rt"), "rt": RT,
              "id": stage(4.0, 4.0, "full2", new_stepduration=2.0, fixes=fixes("flow", "lines"))}
    steps = run(tmp_path, lambda: line_case(*LINES[line]), solves, ["market"], timesets=("full", "full2"))
    assert line_mw(steps["id_roll_0"]) == {"t01": 40.0, "t03": 40.0}
    assert realized(steps, "rt", line_mw) == dict(zip(STEPS, [40.0, 60.0] * 4))
    costs = [steps[f"rt_roll_{k}"].solution.obj / 1095.0 for k in range(8)]
    assert costs == pytest.approx([1540.0, 2160.0] * 4)


@pytest.mark.parametrize("line, method, sent, cost", [
    *((line, "upper_limit", 40.0, -3700.0) for line in LINES),
    pytest.param("regular", "upper_limit", 40.0, -3700.0, marks=pytest.mark.nightly_heavy),
    *((line, "fixed", 90.0, -7650.0) for line in LINES)])
def test_a_flow_fix_beyond_a_profile_limit_is_lowered(tmp_path, line, method, sent, cost):
    """Case 5: id sees the mean limit of 40 MW and the mean price of 60, more than the 30 of gas, and fixes 40.  In the first
    hour the limit of rt is 20: the fix is lowered to it and holds, (10 + 20) · 30 + 20 · 10 = 1 100 CUR/h.  Left to itself rt
    would buy at −10.  In the second hour an *upper_limit* of 60 leaves the 40: 50 · 30 − 40 · 130 = −3 700.

    The *fixed* profile has a fee of 35 on both sides, above the 30 that id would earn by sending more.  It also lowers the fix
    of the first hour, to 20; in the second the fix is below it and released: gas runs at 100 MW, 90 go to the market and 30
    of them pay the fee: 3 000 − 90 · 130 + 30 · 35 = −7 650."""
    solves = {"market": design("id", "rt"), "rt": RT,
              "id": stage(4.0, 4.0, "full2", new_stepduration=2.0, fixes=fixes("flow", "lines"))}
    ends = ("regular", *LINES["one_way"][1:]) if line == "regular" else LINES[line]
    fees = {"fee_above": 35.0, "fee_below": 35.0} if method == "fixed" else {}
    steps = run(tmp_path, lambda: line_case(*ends, method=method, price=series([-10.0, 130.0] * 4), **fees), solves,
                ["market"], timesets=("full", "full2"))
    assert line_mw(steps["id_roll_0"]) == {"t01": 40.0, "t03": 40.0}
    assert realized(steps, "rt", line_mw) == dict(zip(STEPS, [20.0, sent] * 4))
    costs = [steps[f"rt_roll_{k}"].solution.obj / 1095.0 for k in range(8)]
    assert costs == pytest.approx([1100.0, cost] * 4)


# ---------------------------------------------------------------------------
# The ledger (pure)
# ---------------------------------------------------------------------------


def _ledger_time(steps: list[tuple[str, float]], period: str = "p1") -> dict:
    from flextool.engine.input._solve_state import ActiveTimeEntry

    return {period: [ActiveTimeEntry(t, i, str(d)) for i, (t, d) in enumerate(steps)]}


def _roll(start: float, end: float):
    from flextool.engine.solve._run_model._market_clock import StageRoll

    return StageRoll(design="market", stage="da", rank=0, decision=start, delivery_start=start, delivery_end=end,
                     realization=False, jump_end=end)


def _flow(values: dict[str, float]) -> dict[str, pl.DataFrame]:
    return {"flow": pl.DataFrame({"process": ["u"] * len(values), "source": ["u"] * len(values),
                                  "sink": ["n"] * len(values), "period": ["p1"] * len(values),
                                  "step": list(values), "value": list(values.values())})}


def _store(steps: list[str] = STEPS, period: str = "p1"):
    """A realized timeline whose clock places the hourly steps *steps* of *period* at their index (hours), and the
    placed clock of a market design over those steps (``_market_clock.DesignClock``)."""
    from flextool.engine.solve._realized_timeline import Cell, RealizedTimeline
    from flextool.engine.solve._run_model._market_clock import DesignClock

    at = {t: float(i) for i, t in enumerate(steps)}
    timeline = RealizedTimeline(lambda p, t, d: Cell(p, 0, at[t], d) if t in at else None)
    clock = DesignClock(_ledger_time([(t, 1.0) for t in steps], period))
    clock.place(timeline.cell)
    return timeline, clock


def _write(timeline, clock, roll, schedule: dict, steps: dict) -> dict:
    """What the planning roll *roll* (steps *steps*) writes to the fixes (``_fix_ledger.close_market_roll``)."""
    return timeline.write_fixes(roll.design, schedule, [clock.cells[i] for i in clock.window(
        roll.delivery_start, roll.delivery_end)], clock.point(roll.delivery_end), steps=steps)


def _read(timeline, steps: list[tuple[str, float]]) -> dict[str, float]:
    frame = timeline.fixes("market", _ledger_time(steps))["flow"]
    return dict(zip(frame["step"].to_list(), frame["value"].to_list()))


def test_the_ledger_splits_averages_and_keeps_the_window():
    """Clock t01..t08 (1 h).  A 2 h writer (t01, t03, t05, t07: 10, 20, 30, 40 MW) over the window [2, 6): t03..t06
    hold 20, 20, 30, 30.  An hourly reader gets those four; a 2 h reader gets t03 20 and t05 30 (its t01 and t07 are
    outside the window); a 4 h reader at t05 (t05..t08) is half outside: free."""
    ledger, clock = _store()
    coarse = [("t01", 2.0), ("t03", 2.0), ("t05", 2.0), ("t07", 2.0)]
    _write(ledger, clock, _roll(2.0, 6.0), _flow({"t01": 10.0, "t03": 20.0, "t05": 30.0, "t07": 40.0}),
           _ledger_time(coarse))
    assert _read(ledger, [(t, 1.0) for t in STEPS]) == {"t03": 20.0, "t04": 20.0, "t05": 30.0, "t06": 30.0}
    assert _read(ledger, coarse) == {"t03": 20.0, "t05": 30.0}
    assert _read(ledger, [("t01", 4.0), ("t05", 4.0)]) == {}
    # An hourly writer over [3, 5) (t04 0, t05 50) replaces those hours; the 2 h reader averages t03 (20, 0) and
    # t05 (50, 30).
    _write(ledger, clock, _roll(3.0, 5.0), _flow({"t04": 0.0, "t05": 50.0}),
           _ledger_time([("t04", 1.0), ("t05", 1.0)]))
    assert _read(ledger, coarse) == {"t03": 10.0, "t05": 40.0}
    # At hour 4 the rows of t01..t04 expire.
    ledger.expire("market", clock.point(4.0))
    assert _read(ledger, [(t, 1.0) for t in STEPS]) == {"t05": 50.0, "t06": 30.0}


def test_a_group_selects_its_units_and_connections_only():
    """``input/group__process`` holds group__unit and group__connection; a node of the group (here none: the group
    ``g`` has only a storage named like the unit ``res``) selects nothing."""
    from flextool.engine.solve._fix_ledger import _members

    gp = pl.DataFrame({"group": ["thermal", "thermal", "hydro"], "entity": ["coal", "line", "hydro"]})
    assert _members(gp, "thermal") == ["coal", "line"]
    assert _members(gp, "g") == []
    assert _members(gp, "all") is None
