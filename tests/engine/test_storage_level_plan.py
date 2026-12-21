"""Storage level plan of a representative-period investment solve, handed to the rolling dispatch it contains.

An investment solve on representative periods (RP) with ``plans_to_lower_solve_periods`` hands each blended-weight
storage with ``storage_nested_method`` *fix_quantity* a chronological level plan on the base timeline: the level its
base-period chain starts the period from, and the rebuilt level of every base-period step
(``v_state_inter[b] + Σ_r w[b,r]·(v_state[r,t] − v_state[r,last])``).  Each roll of the dispatch ends its horizon at
the planned level of that instant (``node_balance_fix_quantity_eq_lower``).  Before, the block-relative states were
matched to the dispatch by compressed time.

Toy U (tiny model from the schema JSON): 96 h of 1 h steps, one period p1; demand 10 MW; PV 15 MW; gas 20 MW at
100 CUR/MWh; a built-in storage S (round_trip_combined_limit) of 120 MWh / 20 MW, efficiency 1,
``bind_within_period_blended_weights``.
RP blocks of 24 h: t0001 stands for base periods t0001 and t0025, t0049 for t0049 and t0073.  PV availability 1.0 in
t1-12 and t25-36 (surplus 5 MW), 2/3 in t13-24 and t37-48 (PV = demand), 0.5 in t49-96 (deficit 2.5 MW): the data of
each base period is its block.  Each surplus block stores 60 MWh, each deficit block needs 60 MWh, and with 120 MWh the
chain can only start empty: the investment solve's path is unique.  Dispatch: rolling, horizon 30 h, jump 24 h.

B1 plan: start of p1 0 MWh; the level 5 MWh/h up in t1-12 (60 at t0012, flat to t0024), up again in t25-36 (120 at
t0036, flat to t0048), down 2.5 MWh/h in t49-96 (60 at t0072, 0 at t0096).  Horizon ends: t0030 = 60 + 6·5 = 90
(a straight line between the base-period ends would give 75), t0054 = 120 − 6·2.5 = 105, t0078 = 60 − 6·2.5 = 45.
B2 dispatch with *fix_quantity*: every roll can reach its target, so no gas and no slack.
B4 clipping (unit test of the target): a planned level above the capacity of the solve in the period is clipped to
it, one below 0 to 0 (warning W-0645).
B5 a stochastic investment solve without a realized branch of p1 has no plan for it: configuration error.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
import spinedb_api as api

REPO = Path(__file__).resolve().parents[2]
SCHEMA_JSON = REPO / "flextool" / "schemas" / "spinedb_schema.json"
N = 96
TOL = 1e-6
STATE = "S|state"


def _m(data: dict, name: str) -> api.Map:
    return api.Map(list(data), list(data.values()), index_name=name)


def _steps(n: int = N, prefix: str = "t") -> list[str]:
    return [f"{prefix}{i:04d}" for i in range(1, n + 1)]


def _pv_availability(prefix: str = "t", swapped: bool = False) -> dict[str, float]:
    """Toy U: surplus halves (1.0 in hours 1-12 of a day, 2/3 in 13-24) for hours 1-48, then 0.5; ``swapped``
    (toy V): 0.5 for hours 1-48, then the surplus days."""
    out = {}
    for i, t in enumerate(_steps(prefix=prefix)):
        hour = i + 1
        sunny = hour > 48 if swapped else hour <= 48
        out[t] = (1.0 if (hour - 1) % 24 < 12 else 2.0 / 3.0) if sunny else 0.5
    return out


def _rp_weights(prefix: str) -> api.Map:
    """Blocks of 24 h: the first day stands for days 1 and 2, the third for days 3 and 4."""
    first, third = f"{prefix}0001", f"{prefix}0049"
    return _m({f"{prefix}0001": _m({first: 1.0}, "representative_period"),
               f"{prefix}0025": _m({first: 1.0}, "representative_period"),
               f"{prefix}0049": _m({third: 1.0}, "representative_period"),
               f"{prefix}0073": _m({third: 1.0}, "representative_period")}, "base_period")


def _build(tmp_path_factory, *, method: str = "fix_quantity", stochastic_unrealized: bool = False,
           second_period: bool = False, swapped: bool = False, cloudy: tuple[int, int] | None = None,
           gas: float = 20.0, price: float | None = None, node_storage_off: bool = False, flow: float = 20.0,
           upper_full: bool = False, plans: bool = True, user_end: float | None = None, horizon: float = 30.0,
           jump: float = 24.0):
    """The toy U database; returns its URL and work folder."""
    from flextool.update_flextool.db_handle import open_database_mapping
    from flextool.update_flextool.initialize_database import initialize_database

    work = tmp_path_factory.mktemp("storage_plan")
    db_path = work / "tiny.sqlite"
    initialize_database(str(SCHEMA_JSON), str(db_path))
    url = f"sqlite:///{db_path.resolve().as_posix()}"
    names = _steps()
    entities = [("model", "flextool"), ("timeline", "tl"), ("timeset", "ts_rp"), ("timeset", "ts_full"),
                ("node", "e"), ("unit", "pv"), ("unit", "gas"), ("unit__outputNode", ("pv", "e")),
                ("unit__outputNode", ("gas", "e")), ("profile", "pvp"), ("unit__node__profile", ("pv", "e", "pvp")),
                ("storage", "S"), ("storage__node", ("S", "e")), ("solve", "inv"), ("solve", "disp")]
    values = [
        ("model", "flextool", "solves", api.Array(["inv"])),
        ("timeline", "tl", "timestep_duration", _m({t: 1.0 for t in names}, "time")),
        ("timeset", "ts_rp", "timeline", "tl"),
        ("timeset", "ts_rp", "timeset_duration", _m({"t0001": 24.0, "t0049": 24.0}, "time")),
        ("timeset", "ts_rp", "representative_period_weights", _rp_weights("t")),
        ("timeset", "ts_full", "timeline", "tl"),
        ("timeset", "ts_full", "timeset_duration", _m({"t0001": float(N)}, "time")),
        ("node", "e", "node_type", "balance"),
        ("node", "e", "inflow", -10.0),
        ("node", "e", "penalty_up", 10000.0),
        ("node", "e", "penalty_down", 10000.0),
        ("unit", "pv", "existing", 15.0), ("unit", "pv", "efficiency", 1.0),
        ("unit", "gas", "existing", gas), ("unit", "gas", "efficiency", 1.0),
        ("unit__outputNode", ("gas", "e"), "other_operational_cost", 100.0),
        ("unit__node__profile", ("pv", "e", "pvp"), "profile_method", "upper_limit"),
        ("profile", "pvp", "profile", _m({**_pv_availability(swapped=swapped),
                                          **({f"t{h:04d}": 2.0 / 3.0 for h in range(cloudy[0], cloudy[1] + 1)}
                                             if cloudy else {}),
                                          **(_pv_availability("u", swapped=True) if second_period else {})},
                                         "time")),
        ("storage", "S", "storage_method", "round_trip_combined_limit"),
        ("storage", "S", "unit_size_energy", 120.0), ("storage", "S", "unit_size_flow", flow),
        ("storage", "S", "efficiency", 1.0),
        ("storage", "S", "storage_binding_method", "bind_within_period_blended_weights"),
        ("storage", "S", "storage_nested_method", method),
        ("storage", "S", "penalty_up", 10000.0),
        ("solve", "inv", "solve_mode", "single_solve"),
        ("solve", "inv", "period_timeset", _m({"p1": "ts_rp"}, "period")),
        ("solve", "inv", "years_represented", _m({"p1": 1.0}, "period")),
        ("solve", "inv", "invest_periods", api.Array(["p1"])),
        ("solve", "inv", "realized_invest_periods", api.Array(["p1"])),
        ("solve", "inv", "plans_to_lower_solve_periods", api.Array(["p1"])),
        ("solve", "inv", "contains_solves", api.Array(["disp"])),
        ("solve", "disp", "solve_mode", "rolling_window"),
        ("solve", "disp", "rolling_solve_horizon", horizon),
        ("solve", "disp", "rolling_solve_jump", jump),
        ("solve", "disp", "period_timeset", _m({"p1": "ts_full"}, "period")),
        ("solve", "disp", "years_represented", _m({"p1": 1.0}, "period")),
        ("solve", "disp", "realized_periods", api.Array(["p1"])),
    ]
    values.append(("storage", "S", "number_of_existing_storages", 1.0))
    if price is not None:
        values.append(("storage", "S", "storage_nested_shortfall_penalty", price))
    if upper_full:
        # The investment solve on the full timeline (no representative periods): follow_quantity reads its levels.
        values = [("solve", "inv", "period_timeset", _m({"p1": "ts_full"}, "period"))
                  if v[:3] == ("solve", "inv", "period_timeset") else v for v in values]
    if not plans:
        values = [v for v in values if v[:3] != ("solve", "inv", "plans_to_lower_solve_periods")]
    if user_end is not None:
        values += [("storage", "S", "storage_start_end_method", "fix_end"),
                   ("storage", "S", "storage_state_end", user_end)]
    if node_storage_off:
        # The storage is its node e (node_is_the_storage), and e has no balance slack.
        values = [v for v in values if not (v[0] == "storage" and v[2] in (
            "storage_method", "unit_size_flow", "efficiency", "penalty_up"))]
        values += [("storage", "S", "storage_method", "node_is_the_storage"), ("node", "e", "penalty_method", "off")]
    if second_period:
        # p2 on its own timeline (steps u0001-u0096) with the data of toy V: its chain starts full.
        entities += [("timeline", "tl2"), ("timeset", "ts_rp2"), ("timeset", "ts_full2")]
        values += [("timeline", "tl2", "timestep_duration", _m({u: 1.0 for u in _steps(prefix="u")}, "time")),
                   ("timeset", "ts_rp2", "timeline", "tl2"),
                   ("timeset", "ts_rp2", "timeset_duration", _m({"u0001": 24.0, "u0049": 24.0}, "time")),
                   ("timeset", "ts_rp2", "representative_period_weights", _rp_weights("u")),
                   ("timeset", "ts_full2", "timeline", "tl2"),
                   ("timeset", "ts_full2", "timeset_duration", _m({"u0001": float(N)}, "time"))]
        two = {("inv", "period_timeset"): _m({"p1": "ts_rp", "p2": "ts_rp2"}, "period"),
               ("disp", "period_timeset"): _m({"p1": "ts_full", "p2": "ts_full2"}, "period"),
               **{(s, "years_represented"): _m({"p1": 1.0, "p2": 1.0}, "period") for s in ("inv", "disp")},
               **{("inv", k): api.Array(["p1", "p2"]) for k in ("invest_periods", "realized_invest_periods",
                                                                  "plans_to_lower_solve_periods")},
               ("disp", "realized_periods"): api.Array(["p1", "p2"])}
        values = [(c, e, k, two.get((e, k), v)) if c == "solve" else (c, e, k, v) for c, e, k, v in values]
    if stochastic_unrealized:
        values += [("solve", "inv", "stochastic_branches",
                    _m({"p1": _m({b: _m({"t0001": _m({"no": 0.5}, "realized")}, "analysis_time")
                                  for b in ("b1", "b2")}, "branch")}, "period"))]
    with open_database_mapping(url) as db:
        _count, errors = api.import_data(
            db, alternatives=[("a", "")], scenarios=[("s", False, "")],
            scenario_alternatives=[("s", "a", None)], entities=entities,
            entity_alternatives=[(c, (n,) if isinstance(n, str) else n, "a", True)
                                 for c, n in entities if c in ("node", "unit", "storage")],
            parameter_values=[(c, e, p, v, "a") for c, e, p, v in values])
        assert not errors, errors[:5]
        db.commit_session("storage plan toy")
    return url, work


def _run(tmp_path_factory, **kwargs):
    from flextool.engine import run_chain_from_db

    url, work = _build(tmp_path_factory, **kwargs)
    return run_chain_from_db(url, "s", work_folder=work / "w", keep_solutions=True)


def _values(step, var: str) -> dict[tuple, float]:
    frame = step.solution.value(var)
    if frame is None or frame.height == 0:
        return {}
    frame = frame.with_columns([pl.col(c).cast(pl.Utf8) for c in frame.columns if c != "value"])
    keys = [c for c in frame.columns if c != "value"]
    return {tuple(r[:-1]): r[-1] for r in frame.select(*keys, "value").iter_rows()}


def _state_unitsize(step) -> float:
    frame = step.flex_data.p_state_unitsize.frame
    return float(frame.filter(pl.col("n").cast(pl.Utf8) == STATE)["value"][0])


def _rolls(steps) -> list:
    return [steps[name] for name in steps if name.startswith("disp")]


@pytest.fixture(scope="module")
def fix_quantity_run(tmp_path_factory):
    return _run(tmp_path_factory)


def test_plan_of_the_representative_period_solve(fix_quantity_run):
    """B1: the plan holds the chain start and the rebuilt level on the base timeline; no block states go down."""
    handoff = fix_quantity_run["inv"].handoff
    assert handoff.fix_storage_quantity is None
    assert handoff.storage_level is None
    plan = handoff.storage_level_plan
    assert plan is not None
    rows = {(r["step"], r["start"]): r["value"] for r in plan.filter(pl.col("node") == STATE).iter_rows(named=True)}
    assert rows[("t0001", True)] == pytest.approx(0.0, abs=TOL)
    expected = {"t0006": 30.0, "t0012": 60.0, "t0024": 60.0, "t0030": 90.0, "t0036": 120.0, "t0048": 120.0,
                "t0054": 105.0, "t0072": 60.0, "t0078": 45.0, "t0096": 0.0}
    for step, level in expected.items():
        assert rows[(step, False)] == pytest.approx(level, abs=TOL), step


def test_dispatch_follows_the_plan(fix_quantity_run):
    """B2: each roll ends its horizon at the planned level; the targets are reachable, so no gas and no slack."""
    rolls = _rolls(fix_quantity_run)
    assert len(rolls) == 4
    ends = {"t0030": 90.0, "t0054": 105.0, "t0078": 45.0, "t0096": 0.0}
    for roll in rolls:
        assert roll.solution is not None and roll.solution.optimal
        state = _values(roll, "v_state")
        su = _state_unitsize(roll)
        last = max(t for (n, _d, t) in state if n == STATE)
        assert state[(STATE, "p1", last)] * su == pytest.approx(ends[last], abs=1e-5), last
        gas = sum(v for k, v in _values(roll, "v_flow").items() if k[0] == "gas")
        assert gas == pytest.approx(0.0, abs=1e-6)
        for var in ("vq_state_up", "vq_state_down"):
            assert sum(_values(roll, var).values()) == pytest.approx(0.0, abs=1e-6), var


def _realised(roll, var: str, node: str, jump: int = 24) -> float:
    """The sum of ``var`` of ``node`` (the first key) over the realised steps of a roll: the first ``jump`` of its
    horizon."""
    order = sorted({(d, t) for (_n, d, t) in _values(roll, "v_state")})[:jump]
    keep = set(order)
    return sum(v for k, v in _values(roll, var).items() if k[0] == node and (k[-2], k[-1]) in keep)


def test_second_period_starts_from_its_plan(tmp_path_factory):
    """B3: two periods; p2 has the data of toy V (deficit days first), so its plan starts full (120 MWh) while p1
    ends empty.  The roll that starts p2 starts from the plan's start of p2, not from p1's end: 120 − 2.5 = 117.5
    at u0001.  Every realised step then follows the plan without gas (from p1's end, 0 MWh, the deficit of p2's
    first day would need gas)."""
    steps = _run(tmp_path_factory, second_period=True)
    rolls = _rolls(steps)
    assert len(rolls) == 8
    first_of_p2 = next(r for r in rolls if min(t for (_n, d, t) in _values(r, "v_state")) == "u0001"
                       and all(d == "p2" for (_n, d, _t) in _values(r, "v_state")))
    assert _values(first_of_p2, "v_state")[(STATE, "p2", "u0001")] * _state_unitsize(first_of_p2) == pytest.approx(
        117.5, abs=1e-5)
    for roll in rolls:
        assert _realised(roll, "v_flow", "gas") == pytest.approx(0.0, abs=1e-6)


def _roll_from(rolls, step: str):
    return next(r for r in rolls if min((d, t) for (_n, d, t) in _values(r, "v_state")) == ("p1", step))


def test_lookahead_period_starts_from_its_plan(tmp_path_factory):
    """Two periods, horizon 30 h, jump 24 h.  Roll 4 (t0073-u0006) closes p1 and looks 6 h into p2.  p2 begins in
    the look-ahead: it starts from the plan's start of p2 (120 MWh), not by wrapping to its own end in the roll (the
    horizon end, fixed at the plan's 105 MWh).  Deficit 2.5 MWh/h: u0001 = 117.5, u0006 = 120 - 6*2.5 = 105, so
    the roll needs no gas.  The balance row of u0001 has no term of the state at u0006 and the constant start 120
    on its right-hand side (prev - now = -inflow, the storage state node has no inflow: -120).  p1 is closed at its
    start (0 MWh) at t0096."""
    from tests.engine._lp_rows import row_bounds, row_terms
    from tests.engine._unit_db import build

    steps = _run(tmp_path_factory, second_period=True)
    roll = _roll_from(_rolls(steps), "t0073")
    state, su = _values(roll, "v_state"), _state_unitsize(roll)
    assert state[(STATE, "p2", "u0001")] * su == pytest.approx(117.5, abs=1e-5)
    assert state[(STATE, "p2", "u0006")] * su == pytest.approx(105.0, abs=1e-5)
    assert state[(STATE, "p1", "t0096")] * su == pytest.approx(0.0, abs=1e-5)
    assert sum(v for k, v in _values(roll, "v_flow").items() if k[0] == "gas") == pytest.approx(0.0, abs=1e-6)
    pb = build(roll.flex_data)
    row = f"nodeBalance_eq[{STATE},p2,u0001]"
    cols = row_terms(pb, "nodeBalance_eq", f"{STATE},p2,u0001")[row]
    assert f"v_state[{STATE},p2,u0006]" not in cols
    assert cols[f"v_state[{STATE},p2,u0001]"] == pytest.approx(-su, rel=1e-12)
    lower, upper = row_bounds(pb, "nodeBalance_eq", f"{STATE},p2,u0001")[row]
    assert lower == upper == pytest.approx(-120.0, abs=1e-9)


def test_period_begun_in_the_realised_part_starts_from_its_plan(tmp_path_factory):
    """Horizon 36 h, jump 30 h: roll 4 (t0091-u0030) realises t0091-u0024, so it realises p2's first steps.  p2
    starts there from the plan's start (120 MWh): realised u0001 = 117.5, u0024 = 120 - 24*2.5 = 60.  The plan is
    feasible without gas and every horizon end follows it, so no realised step burns gas."""
    steps = _run(tmp_path_factory, second_period=True, horizon=36.0, jump=30.0)
    rolls = _rolls(steps)
    roll = _roll_from(rolls, "t0091")
    state, su = _values(roll, "v_state"), _state_unitsize(roll)
    assert state[(STATE, "p2", "u0001")] * su == pytest.approx(117.5, abs=1e-5)
    assert state[(STATE, "p2", "u0024")] * su == pytest.approx(60.0, abs=1e-5)
    for each in rolls:
        assert _realised(each, "v_flow", "gas", jump=30) == pytest.approx(0.0, abs=1e-6)


def test_plan_target_clipped_to_the_capacity():
    """B4: a planned level above the capacity this solve has in the period (or below 0) is clipped to it, with
    warning W-0645 (a dispatch of a period whose investments the upper solve does not realise is refused before,
    so the capacities differ only where the data of the two solves differ)."""
    from types import SimpleNamespace

    from polar_high import Param

    from flextool.engine.model.core._storage_links import _plan_target
    from tests._support.coded_warnings import capture_coded

    d = SimpleNamespace(
        storage_roll_end=pl.DataFrame({"n": ["a", "b", "c"], "kind": ["plan_fix_quantity"] * 3,
                                       "value": [105.0, 90.0, -1.0], "period": [None, None, None]},
                                      schema={"n": pl.Utf8, "kind": pl.Utf8, "value": pl.Float64,
                                              "period": pl.Utf8}),
        period_last=pl.DataFrame({"d": ["p1"]}),
        nodeState_last_dt=pl.DataFrame({"n": ["a", "b", "c"], "d": ["p1"] * 3, "t": ["t0054"] * 3}),
        p_state_upper=Param(("n", "d"), pl.DataFrame({"n": ["a", "b", "c"], "d": ["p1"] * 3, "value": [1.0] * 3})),
        p_state_unitsize=Param(("n",), pl.DataFrame({"n": ["a", "b", "c"], "value": [100.0] * 3})))
    with capture_coded() as got:
        target = _plan_target(SimpleNamespace(d=d, has_storage=True, solve_name="disp"))
    assert dict(zip(target["n"].to_list(), target["value"].to_list())) == {"a": 100.0, "b": 90.0, "c": 0.0}
    assert got.codes() == ["W-0645"]
    assert sorted(got.names("W-0645")) == ["a", "c"]


def test_stochastic_upper_solve_without_realized_branch_refused(tmp_path_factory):
    """B5: a stochastic representative-period solve plans only the realised branch of a period."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match="realized: yes"):
        _run(tmp_path_factory, stochastic_unrealized=True)


# ── follow_quantity ────────────────────────────────────────────────────────────────────────────────────────────────
# C1 (toy U, mismatch: the real t25-36 is at 2/3, so p1's second day has no surplus; the plan is B1's), price 50:
#   roll 1 charges 60 by t0012 and nothing after: 60 at t0030 against 90, shortfall 30 (charging with gas costs 100);
#   roll 2 starts at 60, covers t49-54 from storage (gas 100 > 50): 45 at t0054 against 105, shortfall 60;
#   roll 3 starts at 60, empties by t0072 and ends t0078 at 0 against 45, shortfall 45; roll 4 starts empty and
#   covers t73-96 with gas: 60 MWh.  The floor at the end of the model is the plan's 0: it holds.  Total shortfall
#   135 MWh, realised gas 60 MWh.
# C2: C1 without a price: half the penalty_up 10000 = 5000 > gas, so gas charges what the sun misses: shortfall 0,
#   realised gas 60 MWh; note W-0646 names the storage.
# Toy V (deficit days first, the real t73-84 at 2/3: no surplus on the last day), price 50.  Plan: start 120, 60 / 0 /
#   60 / 120 at the day ends, t0030 45, t0054 30, t0078 90, floor 120 at t0096.
#   Roll 1 discharges 75 to 45 at t0030, roll 2 to 0 at t0048 and charges 30 to t0054, roll 3 charges 60 by t0060 and
#   misses 30 at t0078 (shortfall 30), roll 4 has no surplus and the floor 120 needs 60 MWh of gas (100 < penalty_up).
#   D1: gas 60, shortfall 30, no slack.  D2: no gas: roll 4 fills 60 MWh with the state slack (the storage's upward
#   slack), no infeasible LP.


def _gas(roll) -> float:
    """Realised gas MWh of a roll (1 h steps; v_flow × unitsize)."""
    unitsize = roll.flex_data.p_unitsize.frame.filter(pl.col("p").cast(pl.Utf8) == "gas")["value"]
    return _realised(roll, "v_flow", "gas") * (float(unitsize[0]) if unitsize.len() else 1.0)


def _short(steps) -> float:
    return sum(sum(_values(r, "vq_follow_quantity_short").values()) for r in _rolls(steps)
               if "vq_follow_quantity_short" in r.solution._vars)


def test_follow_quantity_prices_the_shortfall(tmp_path_factory):
    """C1."""
    steps = _run(tmp_path_factory, method="follow_quantity", price=50.0, cloudy=(25, 36))
    assert _short(steps) == pytest.approx(135.0, abs=1e-5)
    assert sum(_gas(r) for r in _rolls(steps)) == pytest.approx(60.0, abs=1e-5)


def test_follow_quantity_default_price(tmp_path_factory, coded_log):
    """C2."""
    steps = _run(tmp_path_factory, method="follow_quantity", cloudy=(25, 36))
    assert _short(steps) == pytest.approx(0.0, abs=1e-5)
    assert sum(_gas(r) for r in _rolls(steps)) == pytest.approx(60.0, abs=1e-5)
    assert "W-0646" in coded_log()


def test_follow_quantity_hard_floor(tmp_path_factory):
    """D1: the floor at the end of the model makes roll 4 charge with gas."""
    steps = _run(tmp_path_factory, method="follow_quantity", price=50.0, swapped=True, cloudy=(73, 84))
    rolls = _rolls(steps)
    assert _short(steps) == pytest.approx(30.0, abs=1e-5)
    assert sum(_gas(r) for r in rolls) == pytest.approx(60.0, abs=1e-5)
    assert _gas(rolls[-1]) == pytest.approx(60.0, abs=1e-5)
    for roll in rolls:
        assert sum(_values(roll, "vq_state_up").values()) == pytest.approx(0.0, abs=1e-6)


def test_follow_quantity_floor_filled_by_slack(tmp_path_factory):
    """D2: without gas the state slack fills the floor; the LP stays feasible."""
    steps = _run(tmp_path_factory, method="follow_quantity", price=50.0, swapped=True, cloudy=(73, 84), gas=0.0)
    last = _rolls(steps)[-1]
    assert last.solution.optimal
    slack = sum(v for k, v in _values(last, "vq_state_up").items() if k[0] == STATE)
    assert slack == pytest.approx(60.0, abs=1e-5)


def test_follow_quantity_without_upward_slack_refused(tmp_path_factory):
    """Q-A: a follow_quantity storage whose node has no upward slack is a configuration error."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match="no upward balance slack"):
        _run(tmp_path_factory, method="follow_quantity", node_storage_off=True)


# ── outputs ───────────────────────────────────────────────────────────────────────────────────────────────────────
# C1's horizon ends (the plan and the levels as derived above): t0030 target 90, level 60, shortfall 30; t0054 105 /
# 45 / 60; t0078 45 / 0 / 45; t0096 the floor 0 (the end of the model), level 0.  The investment solve realises no
# dispatch, so its rebuilt level (storage_state_rp__dt) is there for the period it hands plans for: 90 at t0030.


def test_plan_table_and_run_log(tmp_path_factory, caplog):
    """storage_plan__dt, the plan in storage_state_rp__dt and the run-log line of a shortfall."""
    import logging

    from flextool.engine import run_chain_from_db
    from flextool.lean_parquet import read_lean_parquet
    from tests.engine._unit_db import write_run_outputs

    caplog.set_level(logging.INFO)
    url, work = _build(tmp_path_factory, method="follow_quantity", price=50.0, cloudy=(25, 36))
    steps = run_chain_from_db(url, "s", work_folder=work / "w", keep_solutions=True)
    assert "ends its horizon below the storage plan of solve 'inv'" in caplog.text
    folder = write_run_outputs(steps, work / "w", "s", tmp_path_factory.mktemp("storage_plan_out"))
    plan = read_lean_parquet(folder / "storage_plan_dt_ep.parquet")
    plan = plan.droplevel(0, axis=1) if plan.columns.nlevels > 2 else plan
    # A row per solve: each roll of 'disp' reports the step it was planned to reach.
    assert list(plan.index.names) == ["solve", "period", "time"]
    assert [str(x) for x in plan.index.get_level_values("solve")] == [f"disp_p1_roll_{i}" for i in range(4)]
    by_time = plan.droplevel(["solve", "period"])
    expected = {"t0030": (90.0, 60.0, 30.0), "t0054": (105.0, 45.0, 60.0), "t0078": (45.0, 0.0, 45.0)}
    for time, (target, level, short) in expected.items():
        row = by_time.loc[time]
        assert row[("S", "target")] == pytest.approx(target, abs=1e-5), time
        assert row[("S", "level")] == pytest.approx(level, abs=1e-5), time
        assert row[("S", "shortfall")] == pytest.approx(short, abs=1e-5), time
    assert by_time.loc["t0096"][("S", "floor")] == pytest.approx(0.0, abs=1e-5)
    rp = read_lean_parquet(folder / "storage_state_rp_dt_e.parquet")
    rp = rp.droplevel(0, axis=1) if rp.columns.nlevels > 1 else rp
    # The level of the plan, one row per step of the timeline (the solve level is dropped, as for storage_state).
    assert list(rp.index.names) == ["period", "time"]
    assert len(rp) == 96 and not rp.index.duplicated().any()
    assert float(rp.loc[("p1", "t0030"), "S"]) == pytest.approx(90.0, abs=1e-5)
    # The result viewer's plot plans of both tables build from their declared row levels.
    for table in ("storage_plan_dt_ep", "storage_state_rp_dt_e"):
        assert (folder / "plot_plans" / f"{table}__default_plan.json").is_file(), table


def test_long_duration_storage_without_plan_noted(tmp_path_factory, coded_log):
    """W-0649: S with fix_nothing and 0.5 MW of flow holds 240 h (≥ 168) below the representative-period solve."""
    from flextool.engine import run_chain_from_db

    url, work = _build(tmp_path_factory, method="fix_nothing", flow=0.5)
    run_chain_from_db(url, "s", work_folder=work / "w", keep_solutions=True)
    assert "W-0649" in coded_log()



def test_user_end_wins_over_the_plan(tmp_path_factory):
    """Toy V (D1) with fix_end at 0.5 (60 MWh): the user's end wins at the end of the model over the floor and the
    horizon-end target, so the closing roll writes neither (only follow_floor_user_end, which W-0648 compares) and
    ends at 60.  (The investment solve reaches the end of the model too and ends there at 60, so its plan ends at
    the user's end as well.)"""
    steps = _run(tmp_path_factory, method="follow_quantity", price=50.0, swapped=True, cloudy=(73, 84),
                 user_end=0.5)
    last = _rolls(steps)[-1]
    state = _values(last, "v_state")
    assert state[(STATE, "p1", "t0096")] * _state_unitsize(last) == pytest.approx(60.0, abs=1e-5)
    kinds = set(last.flex_data.storage_roll_end["kind"].to_list())
    assert "follow_floor_user_end" in kinds
    assert "follow_floor" not in kinds and "follow_quantity" not in kinds


def test_follow_quantity_below_a_full_timeline_upper_solve(tmp_path_factory):
    """Design 8.4: below an upper solve without representative periods, follow_quantity reads its planned levels
    (storage_level).  Toy U on the full timeline: the investment solve's path is the plan B1, so the horizon ends
    are 90 / 105 / 45 / 0 and no roll falls short.  Without plans_to_lower_solve_periods it hands nothing: no
    follow_quantity rows."""
    steps = _run(tmp_path_factory, method="follow_quantity", price=50.0, upper_full=True)
    rolls = _rolls(steps)
    targets = {}
    for roll in rolls:
        sre = roll.flex_data.storage_roll_end
        hit = sre.filter(pl.col("kind") == "follow_quantity")
        if hit.height:
            targets[max(t for (n, _d, t) in _values(roll, "v_state") if n == STATE)] = float(hit["value"][0])
    # t0096: the end of the plan; the closing roll also has the floor there, which the model keeps instead.
    assert targets == pytest.approx({"t0030": 90.0, "t0054": 105.0, "t0078": 45.0, "t0096": 0.0}, abs=1e-5)
    assert _short(steps) == pytest.approx(0.0, abs=1e-5)
    none = _run(tmp_path_factory, method="follow_quantity", price=50.0, upper_full=True, plans=False)
    for roll in _rolls(none):
        sre = roll.flex_data.storage_roll_end
        assert sre is None or sre.filter(pl.col("kind").str.starts_with("follow")).height == 0


def test_follow_price_of_a_forecast_branch():
    """A per-period shortfall price reaches the forecast branch periods of the period (period_branch)."""
    from types import SimpleNamespace

    from polar_high import Param

    from flextool.engine.model.core._storage_links import _follow_price

    d = SimpleNamespace(
        storage_roll_end=pl.DataFrame({"n": ["S"], "kind": ["follow_price"], "value": [50.0], "period": ["p1"]}),
        period_branch=pl.DataFrame({"d_upper": ["p1", "p1"], "d": ["p1", "p1_b"]}),
        p_penalty_up=Param(("n", "d", "t"), pl.DataFrame({"n": ["S", "S"], "d": ["p1", "p1_b"],
                                                          "t": ["t0030", "t0030"], "value": [10000.0, 10000.0]})))
    target = pl.DataFrame({"n": ["S", "S"], "d": ["p1", "p1_b"], "t": ["t0030", "t0030"], "value": [90.0, 90.0]})
    price = _follow_price(SimpleNamespace(d=d, solve_name="disp"), target)
    assert dict(zip(price["d"].to_list(), price["value"].to_list())) == {"p1": 50.0, "p1_b": 50.0}


def test_later_period_rows_skip_the_first_period_and_a_period_held_whole(monkeypatch):
    """Which periods of a roll get a ``period_start`` row (``_later_period_starts``), on stub inputs: p2 begins in
    the roll and its last step is beyond the horizon: a row at the plan's start (stub 120).  Not: the forecast branch
    periods of the roll's first period (a fan at the roll's first step; they continue from the carry), an unhanded
    period, and a period whose path through a split realization roll (label p4, branch p4_f) reaches its last step.
    """
    from types import SimpleNamespace as NS

    from flextool.engine.solve._run_model import _nested_storage as ns

    def steps(*names):
        return [NS(timestep=n) for n in names]

    monkeypatch.setattr(ns, "_restart_nodes", lambda *_a: {"s"})
    monkeypatch.setattr(ns, "_node_methods", lambda *_a: {"s": "bind_within_period"})
    monkeypatch.setattr(ns, "plan_nodes", lambda _h: {"s"})
    monkeypatch.setattr(ns, "_upper_restart_level", lambda **_k: 120.0)
    time_index = NS(position=lambda period, step: (period, step))
    complete = {"p1": steps("a1", "a2", "a3"), "p2": steps("b1", "b2", "b3"), "p3": steps("c1", "c2"),
                "p4": steps("d1", "d2", "d3")}
    lower = {"p1_f1": steps("a1"), "p1_f2": steps("a1"), "p2": steps("b1", "b2"), "p3": steps("c1"),
             "p4": steps("d1"), "p4_f": steps("d2", "d3")}
    branch = [("p1", "p1_f1"), ("p1", "p1_f2"), ("p4", "p4_f")]
    rows = ns._later_period_starts(lower=lower, upper=[], parent_handoff=None, provider=None,
                                   time_index=time_index, store=None, period_branch=branch,
                                   complete_active_time_list=complete, handed=frozenset({"p1", "p2", "p4"}))
    assert rows == [("s", "period_start", 120.0, "p2")]
