"""Storage level plan of a representative-period investment solve, handed to the rolling dispatch it contains (SL-1).

An investment solve on representative periods (RP) with ``plans_to_lower_solve_periods`` hands each blended-weight
storage with ``storage_nested_method`` *fix_quantity* a chronological level plan on the base timeline: the level its
base-period chain starts the period from, and the rebuilt level of every base-period step
(``v_state_inter[b] + Σ_r w[b,r]·(v_state[r,t] − v_state[r,last])``).  Each roll of the dispatch ends its horizon at
the planned level of that instant (``node_balance_fix_quantity_eq_lower``).  Before, the block-relative states were
matched to the dispatch by compressed time.

Toy U (tiny model from the schema JSON): 96 h of 1 h steps, one period p1; demand 10 MW; PV 15 MW; gas 20 MW at
100 CUR/MWh; a round_trip storage S of 120 MWh / 20 MW, efficiency 1, ``bind_within_period_blended_weights``.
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
           second_period: bool = False):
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
        ("unit", "gas", "existing", 20.0), ("unit", "gas", "efficiency", 1.0),
        ("unit__outputNode", ("gas", "e"), "other_operational_cost", 100.0),
        ("unit__node__profile", ("pv", "e", "pvp"), "profile_method", "upper_limit"),
        ("profile", "pvp", "profile", _m({**_pv_availability(), **(_pv_availability("u", swapped=True)
                                                                    if second_period else {})}, "time")),
        ("storage", "S", "storage_method", "round_trip"),
        ("storage", "S", "unit_size_energy", 120.0), ("storage", "S", "unit_size_flow", 20.0),
        ("storage", "S", "round_trip_efficiency", 1.0),
        ("storage", "S", "storage_binding_method", "bind_within_period_blended_weights"),
        ("storage", "S", "storage_nested_method", method),
        ("solve", "inv", "solve_mode", "single_solve"),
        ("solve", "inv", "period_timeset", _m({"p1": "ts_rp"}, "period")),
        ("solve", "inv", "years_represented", _m({"p1": 1.0}, "period")),
        ("solve", "inv", "invest_periods", api.Array(["p1"])),
        ("solve", "inv", "realized_invest_periods", api.Array(["p1"])),
        ("solve", "inv", "plans_to_lower_solve_periods", api.Array(["p1"])),
        ("solve", "inv", "contains_solves", api.Array(["disp"])),
        ("solve", "disp", "solve_mode", "rolling_window"),
        ("solve", "disp", "rolling_solve_horizon", 30.0),
        ("solve", "disp", "rolling_solve_jump", 24.0),
        ("solve", "disp", "period_timeset", _m({"p1": "ts_full"}, "period")),
        ("solve", "disp", "years_represented", _m({"p1": 1.0}, "period")),
        ("solve", "disp", "realized_periods", api.Array(["p1"])),
    ]
    values.append(("storage", "S", "number_of_existing_storages", 1.0))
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


def _realised(roll, var: str, node: str) -> float:
    """The sum of ``var`` of ``node`` (the first key) over the realised steps of a roll: the first 24 of its horizon."""
    order = sorted({(d, t) for (_n, d, t) in _values(roll, "v_state")})[:24]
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
    """B5: a stochastic representative-period solve plans only the realised branch of a period (4.9.0 D4)."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match="realized: yes"):
        _run(tmp_path_factory, stochastic_unrealized=True)
