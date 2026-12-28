"""The stage clock of a market design: roll order, windows and start states (``specs/market_simulation/m1b/spec.md``).

A tiny model built from the schema JSON (never a checked-in ``.sqlite``).  Timeline ``tl``: t01..t12, 1 h steps, one
period p1 (the clock: hour h is the start of step t(h+1)).  Node ``load`` takes 5 MW in t05..t08 (penalty 10 000
CUR/MWh).  Storage ``tank`` (100 MWh, ``bind_forward_only``, ``fix_start`` 0.1 = 10 MWh, no loss) feeds ``load``
through ``dis`` (100 MW, efficiency 1); ``gen`` charges the tank (10 MW, 1 CUR/MWh), available in t03 and t04 only.

Stages (the day-ahead 24 / 36 / 12 / 12 / 24 of design.md §2 scaled by 1/6 to this 12 h clock):

* ``da``: jump 4, horizon 6, decision_offset 2, lead_time 2, fixing_duration 4: decisions at 2, 6 and 10; at 10 the
  delivery would start at 12, the end of the clock, so that roll is left out.  da0 holds t03..t08, da1 t07..t12.
* ``id`` (three-stage case): jump 2, horizon 3, lead_time 1: decisions at 0, 2, …, 10; id5 holds t11..t12 (cut at the
  clock end).
* ``rt`` (the realization): jump 1, horizon 1: decisions at 0..11, each realizes its hour.

``da`` and ``id`` fix nothing (an empty ``fixes`` map), so the realization is the rolling ``rt`` alone.

Hand derivation of the realization (``rt`` sees one hour, so it never charges: the charge would pay off only after its
horizon): the tank stays at 10 through t04, serves t05 (→ 5) and t06 (→ 0); t07 and t08 are 5 MWh short each.
Realized end states: t01..t04 10, t05 5, t06..t12 0.

``da0`` starts from the realized 10 MWh (end of t02), sees the 20 MWh of t05..t08 and buys 10 MWh in t03..t04 (1 <
10 000): its plan ends t06 at 10.  ``da1`` starts from the realized end of t06, 0 MWh — not its own earlier plan's 10 —
and, with no charge after t04, keeps 0 MWh with 10 MWh short.
"""
from __future__ import annotations

import logging
from pathlib import Path

import polars as pl
import pytest
import spinedb_api as api

from flextool.engine.input._market_config import ONCE, MarketDesign, MarketStage
from flextool.engine.input._solve_state import ActiveTimeEntry, FlexToolConfigError
from flextool.engine.input._storage_view import NODE_PARAMETERS
from flextool.engine.solve._run_model._market_clock import plan_stage_rolls, tie_end
from tests.db_utils import new_db, storage_rows
from tests.engine._unit_db import build, utf8

ALT, SCENARIO = "market", "market_s"
STEPS = [f"t{i:02d}" for i in range(1, 13)]


def tmap(data: dict, index_name: str = "time") -> api.Map:
    return api.Map(list(data), list(data.values()), index_name=index_name)


def arr(values: list[str]) -> api.Array:
    return api.Array(list(values))


def series(values: dict, default: float) -> api.Map:
    return tmap({t: values.get(t, default) for t in STEPS})


def timed(**extra) -> dict:
    return {"period_timeset": tmap({"p1": "full"}, "period"), "years_represented": tmap({"p1": 1.0}, "period"),
            "realized_periods": arr(["p1"]), **extra}


def stage(jump: float, horizon: float, **extra) -> dict:
    return timed(rolling_solve_jump=jump, rolling_solve_horizon=horizon, **extra)


# The planning stages fix nothing here (an empty ``fixes`` map): the clock alone (the fixes: test_market_fixes.py).
NO_FIXES = api.Map([], [], index_type=str, index_name="decision_type")
DA = stage(4.0, 6.0, decision_offset=2.0, lead_time=2.0, fixing_duration=4.0, fixes=NO_FIXES)
ID = stage(2.0, 3.0, lead_time=1.0, fixes=NO_FIXES)
RT = stage(1.0, 1.0)


def design(*stages: str) -> dict:
    return timed(solve_mode="market_design", market_stages=arr(list(stages)))


def build_db(tmp_dir: Path, solves: dict[str, dict], *, top: list[str]) -> str:
    entities = [("model", "flextool"), ("timeline", "tl"), ("timeset", "full"), ("node", "tank"), ("node", "load"),
                ("unit", "dis"), ("unit", "gen"), ("unit__inputNode", ("dis", "tank")),
                ("unit__outputNode", ("dis", "load")), ("unit__outputNode", ("gen", "tank"))]
    entities += [("solve", s) for s in solves]
    tank = {"unit_size_energy": 100.0, "number_of_existing_storages": 1.0,
            "storage_binding_method": "bind_forward_only", "storage_start_end_method": "fix_start",
            "storage_state_start": 0.1, "penalty_up": 20000.0, "penalty_down": 20000.0}
    values = [
        ("model", "flextool", "solves", arr(top)),
        ("timeline", "tl", "timestep_duration", tmap({t: 1.0 for t in STEPS})),
        ("timeset", "full", "timeline", "tl"),
        ("timeset", "full", "timeset_duration", tmap({"t01": 12.0})),
        ("node", "load", "node_type", "balance"),
        ("node", "load", "inflow", series({t: -5.0 for t in ("t05", "t06", "t07", "t08")}, 0.0)),
        ("node", "load", "penalty_up", 10000.0),
        ("node", "load", "penalty_down", 10000.0),
        ("unit", "dis", "existing", 100.0),
        ("unit", "dis", "efficiency", 1.0),
        ("unit", "gen", "existing", 10.0),
        ("unit", "gen", "efficiency", 1.0),
        ("unit", "gen", "availability", series({"t03": 1.0, "t04": 1.0}, 0.0)),
        ("unit__outputNode", ("gen", "tank"), "other_operational_cost", 1.0),
    ] + [("node", "tank", k, v) for k, v in tank.items() if k not in NODE_PARAMETERS]
    s_entities, s_values = storage_rows("tank", **{k: v for k, v in tank.items() if k in NODE_PARAMETERS})
    entities += [tuple(e) for e in s_entities]
    values += [tuple(v) for v in s_values]
    for solve, params in solves.items():
        for par, val in params.items():
            values.append(("solve", solve, par, val))
    return new_db(Path(tmp_dir) / "market.sqlite", alternatives=[(ALT, "")], scenarios=[(SCENARIO, False, "")],
                  scenario_alternatives=[(SCENARIO, ALT, None)], entities=entities,
                  entity_alternatives=[(c, (e,), ALT, True) for c, e in (("node", "tank"), ("storage", "tank"),
                                                                         ("node", "load"), ("unit", "dis"), ("unit", "gen"))],
                  parameter_values=[(c, e, p, v, ALT) for c, e, p, v in values])


def run(tmp_path: Path, solves: dict, top: list[str]) -> dict:
    from flextool.engine import run_chain_from_db

    tmp_path.mkdir(parents=True, exist_ok=True)
    url = build_db(tmp_path, solves, top=top)
    steps = run_chain_from_db(url, SCENARIO, work_folder=tmp_path / "work", keep_solutions=True)
    for step in steps.values():
        assert step.solution is not None
    return steps


def carry(step) -> float | None:
    """The tank level (MWh) the sub-solve continues from (``p_roll_continue_state``), None without a carry."""
    frame = step.flex_data.p_roll_continue_state
    if frame is None:
        return None
    rows = utf8(frame.frame).filter(pl.col("n") == "tank")
    return float(rows["value"][0]) if rows.height else None


def state(step) -> dict[str, float]:
    """``{step: MWh}`` of the tank in a solved sub-solve."""
    su = float(utf8(step.flex_data.p_state_unitsize.frame).filter(pl.col("n") == "tank")["value"][0])
    rows = utf8(step.solution.value("v_state")).filter(pl.col("n") == "tank").sort("d", "t")
    return {t: v * su for t, v in zip(rows["t"].to_list(), rows["value"].to_list())}


def steps_of(step) -> list[str]:
    return utf8(step.flex_data.dt)["t"].to_list()


def gen_mwh(step) -> float:
    rows = utf8(step.solution.value("v_flow")).filter(pl.col("p") == "gen")
    us = float(utf8(step.flex_data.p_unitsize.frame).filter(pl.col("p") == "gen")["value"][0])
    return float(rows["value"].sum()) * us


@pytest.mark.parametrize(("offset", "duration", "lacks"), [
    pytest.param(2.0, None, "p1: t01-t02", id="the_last_stage_decides_later"),
    pytest.param(0.0, 8.0, None, id="the_duration_cuts_t09_to_t12"),
    pytest.param(2.0, 8.0, "p1: t01-t02", id="both"),
])
def test_the_hours_that_the_last_stage_does_not_realize_are_in_the_log(tmp_path, monkeypatch, caplog, offset, duration,
                                                                       lacks) -> None:
    """The last stage realizes from its decision_offset on.  What the rolling_duration of the design cuts off is no loss."""
    from flextool.engine import run_chain_from_db
    from flextool.engine.solve._run_model import _native_run_model

    class Stop(Exception):
        """The run stops where the warnings have been written, before the first solve."""

    def stop(*_args, **_kwargs):
        raise Stop

    monkeypatch.setattr(_native_run_model, "split_period_hours", stop)
    market = design("rt") if duration is None else {**design("rt"), "rolling_duration": duration}
    url = build_db(tmp_path, {"mk": market, "rt": stage(1.0, 1.0, decision_offset=offset)}, top=["mk"])
    with caplog.at_level(logging.DEBUG, logger="flextool.warnings"), pytest.raises(Stop):
        run_chain_from_db(url, SCENARIO, work_folder=tmp_path / "work")
    found = [r.getMessage() for r in caplog.records if "W-0560" in r.getMessage()]
    assert bool(found) == (lacks is not None)
    assert lacks is None or any(lacks in text for text in found)


# Realized end states of the tank (hand derivation in the module docstring), t01..t12.
REALIZED_END = dict(zip(STEPS, [10.0, 10.0, 10.0, 10.0, 5.0] + [0.0] * 7))


# ---------------------------------------------------------------------------
# The clock (pure)
# ---------------------------------------------------------------------------


def _stage(name: str, jump: float, horizon: float, offset: float = 0.0, lead: float = 0.0,
           fixing: float | None = None) -> MarketStage:
    return MarketStage(name=name, jump=jump, horizon=horizon, decision_offset=offset, lead_time=lead,
                       fixing_duration=jump if fixing is None else fixing, fixes={})


def _time(steps: list[str], period: str = "p1") -> dict:
    return {period: [ActiveTimeEntry(t, i, "1") for i, t in enumerate(steps)]}


def _plan(*stages: MarketStage, clock: list[str] = STEPS) -> list:
    d = MarketDesign(name="market", stages=stages)
    return plan_stage_rolls(d, _time(clock), {s.name: _time(clock) for s in stages})


def test_three_stages_run_in_time_then_rank_order():
    """(time, rank): da (rank 0), id (1), rt (2); da at 10 is left out (its delivery starts at the clock end)."""
    plan = _plan(_stage("da", 4, 6, 2, 2, 4), _stage("id", 2, 3, 0, 1), _stage("rt", 1, 1))
    got = [(p.roll.stage, p.roll.decision) for p in plan]
    expected = []
    for h in range(12):
        if h in (2, 6):
            expected.append(("da", h))
        if h % 2 == 0:
            expected.append(("id", h))
        expected.append(("rt", h))
    assert got == expected
    windows = {(p.roll.stage, p.roll.decision): [e.timestep for e in p.active["p1"]] for p in plan}
    assert windows[("da", 2)] == STEPS[2:8] and windows[("da", 6)] == STEPS[6:12]
    assert windows[("id", 10)] == ["t11", "t12"]
    da0 = next(p.roll for p in plan if p.roll.stage == "da")
    assert (da0.delivery_start, da0.delivery_end, da0.realization) == (4.0, 8.0, False)
    # Only the realization realizes: rt at hour h realizes t(h+1).
    assert all(p.realized == {} for p in plan if p.roll.stage != "rt")
    assert [p.realized["p1"][0].timestep for p in plan if p.roll.stage == "rt"] == STEPS


def test_a_planning_roll_after_the_last_realization_roll_is_left_out():
    """id (jump 2, lead 0) decides at 0..10, rt (jump 4) at 0, 4, 8: id at 10 would run after rt's last roll."""
    plan = _plan(_stage("id", 2, 4), _stage("rt", 4, 4))
    assert [(p.roll.stage, p.roll.decision) for p in plan] == [
        ("id", 0), ("rt", 0), ("id", 2), ("id", 4), ("rt", 4), ("id", 6), ("id", 8), ("rt", 8)]


def test_a_stage_step_off_the_clock_stops():
    d = MarketDesign(name="market", stages=(_stage("rt", 1, 1),))
    with pytest.raises(FlexToolConfigError, match="'rt'.*'t13'"):
        plan_stage_rolls(d, _time(STEPS), {"rt": _time(STEPS + ["t13"])})


def test_a_decision_time_off_the_step_starts_stops():
    """da decides at 2.5 h (offset 2.5): no step of the 1 h clock starts there."""
    with pytest.raises(FlexToolConfigError, match="'da'.*2.5 h"):
        _plan(_stage("da", 4, 6, 2.5, 2, 4), _stage("rt", 1, 1))


def _two_periods() -> dict:
    """p1 = t01-t06, p2 = t07-t12 (1 h steps): the clock of a single solve with a look-ahead period."""
    return {"p1": [ActiveTimeEntry(t, i, "1") for i, t in enumerate(STEPS[:6])],
            "p2": [ActiveTimeEntry(t, i, "1") for i, t in enumerate(STEPS[6:])]}


def test_a_single_stage_decides_at_its_first_step_and_realizes_its_realized_periods():
    """Single-solve stages (jump = horizon = ONCE) over p1 + p2, realized_periods [p1] (p2 the look-ahead): the
    stochastic stage uc decides at 0 h over both periods; its decision interval, its fixes (no fixing_duration) and so
    its tie end at the end of p1 (6 h).  The realization rt has p2 only (its period_timeset): it decides at its first
    step, 6 h (offset 0 meets no step of it), and realizes all of p2 (its realized_periods [p2], to 12 h)."""
    d = MarketDesign(name="market", stages=(_stage("uc", ONCE, ONCE), _stage("rt", ONCE, ONCE)))
    clock = _two_periods()
    plan = plan_stage_rolls(d, clock, {"uc": clock, "rt": {"p2": clock["p2"]}},
                            realized_periods={"uc": {"p1"}, "rt": {"p2"}})
    assert [(p.roll.stage, p.roll.decision) for p in plan] == [("uc", 0.0), ("rt", 6.0)]
    uc, rt = plan
    assert sorted(uc.active) == ["p1", "p2"] and uc.realized == {}
    assert (uc.roll.jump_end, uc.roll.delivery_end, tie_end(uc.roll)) == (6.0, 6.0, 6.0)
    assert [e.timestep for e in rt.realized["p2"]] == STEPS[6:] and list(rt.realized) == ["p2"]
    assert rt.roll.jump_end == 12.0


def test_a_single_stage_without_realized_periods_decides_to_the_end():
    d = MarketDesign(name="market", stages=(_stage("uc", ONCE, ONCE), _stage("rt", ONCE, ONCE)))
    clock = _two_periods()
    plan = plan_stage_rolls(d, clock, {"uc": clock, "rt": clock}, realized_periods={"rt": {"p1", "p2"}})
    assert tie_end(plan[0].roll) == 12.0 and plan[0].roll.delivery_end == 12.0


def test_the_design_rolling_duration_ends_the_clock():
    """rolling_duration 5 on the design (as on a rolling solve: the steps that start before 5 h): rt (jump 2,
    horizon 4) decides at 0, 2, 4 and sees t01-t05 at most; the steps after are not on the clock (no error)."""
    d = MarketDesign(name="market", stages=(_stage("rt", 2, 4),))
    plan = plan_stage_rolls(d, _time(STEPS), {"rt": _time(STEPS)}, duration=5.0)
    assert [p.roll.decision for p in plan] == [0.0, 2.0, 4.0]
    assert [[e.timestep for e in p.active["p1"]] for p in plan] == [STEPS[0:4], STEPS[2:5], STEPS[4:5]]
    assert [[e.timestep for e in p.realized["p1"]] for p in plan] == [STEPS[0:2], STEPS[2:4], STEPS[4:5]]


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def plain_rt(tmp_path_factory) -> dict:
    """The realization stage alone, as a rolling solve."""
    return run(tmp_path_factory.mktemp("plain"), {"rt": {"solve_mode": "rolling_window", **RT}}, ["rt"])


@pytest.fixture(scope="module")
def two_stage(tmp_path_factory) -> tuple[dict, Path]:
    tmp = tmp_path_factory.mktemp("two")
    return run(tmp, {"market": design("da", "rt"), "da": DA, "rt": RT}, ["market"]), tmp / "work"


def test_two_stage_order_and_windows(two_stage):
    steps, _work = two_stage
    rt = [f"rt_roll_{k}" for k in range(12)]
    assert list(steps) == rt[:2] + ["da_roll_0"] + rt[2:6] + ["da_roll_1"] + rt[6:]
    assert steps_of(steps["da_roll_0"]) == STEPS[2:8]
    assert steps_of(steps["da_roll_1"]) == STEPS[6:12]
    for k in range(12):
        assert steps_of(steps[f"rt_roll_{k}"]) == [STEPS[k]]


def test_every_roll_starts_from_the_realized_state(two_stage):
    steps, _work = two_stage
    assert carry(steps["rt_roll_0"]) is None    # the first roll starts from fix_start
    for k in range(1, 12):
        assert carry(steps[f"rt_roll_{k}"]) == pytest.approx(REALIZED_END[STEPS[k - 1]], abs=1e-6)
    assert carry(steps["da_roll_0"]) == pytest.approx(10.0, abs=1e-6)      # end of t02
    da0 = state(steps["da_roll_0"])
    assert gen_mwh(steps["da_roll_0"]) == pytest.approx(10.0, abs=1e-6)
    assert da0["t06"] == pytest.approx(10.0, abs=1e-6)                      # da0's own plan at the end of t06 ...
    assert carry(steps["da_roll_1"]) == pytest.approx(0.0, abs=1e-6)       # ... is not where da1 starts
    assert all(v == pytest.approx(0.0, abs=1e-6) for v in state(steps["da_roll_1"]).values())


def test_realization_equals_the_rolling_solve_alone(two_stage, plain_rt):
    """Without fixes the planning stage changes nothing the realization sees: each rt roll has the objective and
    the realized tank level of the plain rolling ``rt``."""
    steps, _work = two_stage
    for k in range(12):
        name = f"rt_roll_{k}"
        assert float(steps[name].solution.obj) == pytest.approx(float(plain_rt[name].solution.obj), rel=1e-9)
        assert state(steps[name])[STEPS[k]] == pytest.approx(REALIZED_END[STEPS[k]], abs=1e-6)
        assert state(plain_rt[name])[STEPS[k]] == pytest.approx(REALIZED_END[STEPS[k]], abs=1e-6)


def test_planning_rolls_write_no_outputs(two_stage):
    """A planning roll writes only its market parts (schedule, prices: engine.output._market_report), no results."""
    _steps, work = two_stage
    raw = work / "output_raw"
    assert {p.name.split("__")[0] for p in raw.glob("*__da_roll_*.parquet")} <= {"market_schedule", "market_prices"}
    assert list(raw.glob("*__rt_roll_0.parquet"))
    order = (raw / "_solve_order.txt").read_text(encoding="utf-8").split()
    assert order == [f"rt_roll_{k}" for k in range(12)]


def test_one_stage_design_builds_the_rolling_lps(tmp_path, plain_rt):
    """A design whose only stage is ``rt`` runs the rolls of the rolling solve ``rt``: the same names, the same LP
    (MPS) and objective."""
    steps = run(tmp_path, {"market": design("rt"), "rt": RT}, ["market"])
    assert list(steps) == list(plain_rt)
    for name, step in steps.items():
        a, b = tmp_path / f"{name}_design.mps", tmp_path / f"{name}_rolling.mps"
        build(step.flex_data).write_mps(a, emit_names=True)
        build(plain_rt[name].flex_data).write_mps(b, emit_names=True)
        assert a.read_bytes() == b.read_bytes(), name
        assert float(step.solution.obj) == pytest.approx(float(plain_rt[name].solution.obj), rel=1e-9)


def test_three_stages_run(tmp_path):
    steps = run(tmp_path, {"market": design("da", "id", "rt"), "da": DA, "id": ID, "rt": RT}, ["market"])
    order = []
    for h in range(12):
        if h in (2, 6):
            order.append(f"da_roll_{(h - 2) // 4}")
        if h % 2 == 0:
            order.append(f"id_roll_{h // 2}")
        order.append(f"rt_roll_{h}")
    assert list(steps) == order
    assert steps_of(steps["id_roll_5"]) == ["t11", "t12"]
    assert carry(steps["id_roll_3"]) == pytest.approx(REALIZED_END["t06"], abs=1e-6)
