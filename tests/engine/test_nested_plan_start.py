"""A nested lower solve starts where its upper solve's plan starts.

Toy (the SL-1 toy U / V shapes of ``test_storage_level_plan``): two periods of 96 h at 1 h, each on its own timeline
(p1: steps t0001-t0096, p2: u0001-u0096).  Demand 10 MW, PV 15 MW, gas 20 MW at 100 CUR/MWh, a round_trip storage S
of 120 MWh / 20 MW, efficiency 1, ``storage_nested_method`` fix_quantity, ``storage_start_end_method`` fix_nothing.
p1 has data U (surplus days first: its plan starts and ends empty), p2 data V (deficit days first): PV 0.5 in hours
1-48 (deficit 2.5 MW), then 1.0 in the first 12 h of each day (surplus 5 MW) and 2/3 in the other 12 (PV = demand).
A per-period cyclic storage of 120 MWh can serve the 120 MWh deficit of p2's first two days only by starting full,
so the storage solve's plan of p2 is unique: 120 at the start, −2.5 MWh/h to 0 at u0048, +5 MWh/h to 60 at u0060,
flat to u0072, +5 MWh/h to 120 at u0084, flat to u0096.  Each storage solve ``sto_pX`` (single solve,
``plans_to_lower_solve_periods [pX]``) contains the rolling dispatch ``disp_pX`` (horizon 30 h, jump 24 h): its
realised rolls start at u0001, u0025, u0049, u0073, where the plan is at 120, 60, 0 and 60.  Following the plan
needs no gas.

Before, the dispatch of p2 continued from the level the dispatch of p1 ended at (0: p1's plan ends empty), and
fix_quantity pinned the year end at the plan's 120: the dispatch year was open (0 → 120) and paid 120 MWh of gas for
it.  Now a storage the upper solve fixes by quantity or usage starts from the upper's level where the upper's plan
restarts (the period start for bind_within_period, the upper's first step for bind_within_solve in a rolling
solve), also when it carries a level; a note (W-0651) names the jump.

Per commit, one case of each behaviour: the restart at a period start (siblings) and its W-0651 text, the carry
within a period, bind_within_solve, fix_usage, no restart (bind_forward_only) and the W-0652 notice.  The other
layouts and limits are ``release_only`` (run at each minor release).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
import spinedb_api as api

from tests.engine.test_storage_level_plan import _m, _pv_availability, _rp_weights, _steps, _values

REPO = Path(__file__).resolve().parents[2]
SCHEMA_JSON = REPO / "flextool" / "schemas" / "spinedb_schema.json"
STATE = "S|state"
TOL = 1e-5
#: The p2 plan at the realised roll starts (module docstring).
P2_STARTS = [120.0, 60.0, 0.0, 60.0]


def _build(tmp_path_factory, *, layout: str = "siblings", method: str = "fix_quantity",
           sbm: str = "bind_within_period_blended_weights", p1_data_v: bool = False,
           capacity: tuple[float, float] = (1.0, 1.0), marker: bool = False,
           handed: "list[str] | None" = None) -> tuple[str, Path]:
    """The toy database.  ``layout``: *siblings* (``sto_p1``, ``sto_p2`` at the top, each containing its dispatch),
    *rp_top* (the siblings contained in a representative-period investment solve ``inv`` that hands them no
    plans: the issue's chain), *one_upper_two_lower* (one storage solve over p1 and p2 containing ``disp_p1`` and
    ``disp_p2``), *one_upper_one_lower* (one storage solve containing one dispatch over p1 and p2).  ``handed``:
    the one storage solve's plans_to_lower_solve_periods (default: both periods)."""
    from flextool.update_flextool.db_handle import open_database_mapping
    from flextool.update_flextool.initialize_database import initialize_database

    work = tmp_path_factory.mktemp("plan_start")
    db_path = work / "tiny.sqlite"
    initialize_database(str(SCHEMA_JSON), str(db_path))
    url = f"sqlite:///{db_path.resolve().as_posix()}"
    entities = [("model", "flextool"), ("timeline", "tl"), ("timeline", "tl2"), ("timeset", "ts_full"),
                ("timeset", "ts_full2"), ("node", "e"), ("unit", "pv"), ("unit", "gas"),
                ("unit__outputNode", ("pv", "e")), ("unit__outputNode", ("gas", "e")), ("profile", "pvp"),
                ("unit__node__profile", ("pv", "e", "pvp")), ("storage", "S"), ("storage__node", ("S", "e"))]
    values = [
        ("timeline", "tl", "timestep_duration", _m({t: 1.0 for t in _steps()}, "time")),
        ("timeline", "tl2", "timestep_duration", _m({u: 1.0 for u in _steps(prefix="u")}, "time")),
        ("timeset", "ts_full", "timeline", "tl"),
        ("timeset", "ts_full", "timeset_duration", _m({"t0001": 96.0}, "time")),
        ("timeset", "ts_full2", "timeline", "tl2"),
        ("timeset", "ts_full2", "timeset_duration", _m({"u0001": 96.0}, "time")),
        ("node", "e", "node_type", "balance"), ("node", "e", "inflow", -10.0),
        ("node", "e", "penalty_up", 10000.0), ("node", "e", "penalty_down", 10000.0),
        ("unit", "pv", "existing", 15.0), ("unit", "pv", "efficiency", 1.0),
        ("unit", "gas", "existing", 20.0), ("unit", "gas", "efficiency", 1.0),
        ("unit__outputNode", ("gas", "e"), "other_operational_cost", 100.0),
        ("unit__node__profile", ("pv", "e", "pvp"), "profile_method", "upper_limit"),
        ("profile", "pvp", "profile", _m({**_pv_availability(swapped=p1_data_v),
                                          **_pv_availability("u", swapped=True)}, "time")),
        ("storage", "S", "storage_method", "round_trip_combined_limit"),
        ("storage", "S", "unit_size_energy", 120.0), ("storage", "S", "unit_size_flow", 20.0),
        ("storage", "S", "efficiency", 1.0),
        ("storage", "S", "storage_binding_method", sbm),
        ("storage", "S", "storage_start_end_method", "fix_nothing"),
        ("storage", "S", "storage_nested_method", method),
        ("storage", "S", "penalty_up", 10000.0),
        ("storage", "S", "number_of_existing_storages", _m({"p1": capacity[0], "p2": capacity[1]}, "period")),
    ]
    timeset = {"p1": "ts_full", "p2": "ts_full2"}

    def periods(names: list[str]) -> dict:
        return {"period_timeset": _m({p: timeset[p] for p in names}, "period"),
                "years_represented": _m({p: 1.0 for p in names}, "period"), "realized_periods": api.Array(names)}

    def dispatch(names: list[str]) -> dict:
        return {"solve_mode": "rolling_window", "rolling_solve_horizon": 30.0, "rolling_solve_jump": 24.0,
                **periods(names)}

    def storage_solve(names: list[str], contains: list[str]) -> dict:
        return {"solve_mode": "single_solve", **periods(names),
                "plans_to_lower_solve_periods": api.Array(names if handed is None else handed),
                "contains_solves": api.Array(contains)}

    if layout in ("siblings", "rp_top"):
        solves = {"sto_p1": storage_solve(["p1"], ["disp_p1"]), "sto_p2": storage_solve(["p2"], ["disp_p2"]),
                  "disp_p1": dispatch(["p1"]), "disp_p2": dispatch(["p2"])}
        top = ["sto_p1", "sto_p2"]
        if layout == "rp_top":
            entities += [("timeset", "ts_rp"), ("timeset", "ts_rp2")]
            values += [("timeset", "ts_rp", "timeline", "tl"),
                       ("timeset", "ts_rp", "timeset_duration", _m({"t0001": 24.0, "t0049": 24.0}, "time")),
                       ("timeset", "ts_rp", "representative_period_weights", _rp_weights("t")),
                       ("timeset", "ts_rp2", "timeline", "tl2"),
                       ("timeset", "ts_rp2", "timeset_duration", _m({"u0001": 24.0, "u0049": 24.0}, "time")),
                       ("timeset", "ts_rp2", "representative_period_weights", _rp_weights("u"))]
            solves["inv"] = {"solve_mode": "single_solve",
                             "period_timeset": _m({"p1": "ts_rp", "p2": "ts_rp2"}, "period"),
                             "years_represented": _m({"p1": 1.0, "p2": 1.0}, "period"),
                             "invest_periods": api.Array(["p1", "p2"]),
                             "realized_invest_periods": api.Array(["p1", "p2"]),
                             "contains_solves": api.Array(["sto_p1", "sto_p2"])}
            top = ["inv"]
    elif layout == "one_upper_two_lower":
        solves = {"up": storage_solve(["p1", "p2"], ["disp_p1", "disp_p2"]),
                  "disp_p1": dispatch(["p1"]), "disp_p2": dispatch(["p2"])}
        top = ["up"]
    else:
        solves = {"up": storage_solve(["p1", "p2"], ["disp"]), "disp": dispatch(["p1", "p2"])}
        top = ["up"]
    entities += [("solve", s) for s in solves]
    values.append(("model", "flextool", "solves", api.Array(top)))
    values += [("solve", s, k, v) for s, params in solves.items() for k, v in params.items()]
    with open_database_mapping(url) as db:
        _count, errors = api.import_data(
            db, alternatives=[("a", "")], scenarios=[("s", False, "")],
            scenario_alternatives=[("s", "a", None)], entities=entities,
            entity_alternatives=[(c, (n,) if isinstance(n, str) else n, "a", True)
                                 for c, n in entities if c in ("node", "unit", "storage")],
            parameter_values=[(c, e, p, v, "a") for c, e, p, v in values])
        assert not errors, errors[:5]
        if marker:
            db.add_item("metadata", name="flextool_behaviour_change:nested_storage_start_at_plan_start",
                        value='{"since": 86, "storages": ["S"]}')
        db.commit_session("plan start toy")
    return url, work


def _run(tmp_path_factory, **kwargs) -> dict:
    from flextool.engine import run_chain_from_db

    url, work = _build(tmp_path_factory, **kwargs)
    steps = run_chain_from_db(url, "s", work_folder=work / "w", keep_solutions=True)
    for step in steps.values():
        assert step.solution is not None and step.solution.optimal
    return steps


def _p2_rolls(steps: dict) -> list:
    """The dispatch rolls whose first step lies in p2, in time order."""
    rolls = [s for name, s in steps.items() if name.startswith("disp")]
    out = [r for r in rolls if min((d, t) for (_n, d, t) in _values(r, "v_state"))[0] == "p2"]
    return sorted(out, key=lambda r: min(t for (_n, d, t) in _values(r, "v_state") if d == "p2"))


def _start(roll) -> float:
    """The level (MWh) the roll's first step starts S from."""
    frame = roll.handoff.cycle_start_state
    return float(frame.filter(pl.col("node") == STATE)["value"][0])


def _state_unitsize(step) -> float:
    frame = step.flex_data.p_state_unitsize.frame
    return float(frame.filter(pl.col("n").cast(pl.Utf8) == STATE)["value"][0])


def _realised_gas(roll) -> float:
    """The gas MWh of the roll's realised steps (its first 24 steps)."""
    keep = set(sorted({(d, t) for (_n, d, t) in _values(roll, "v_state")})[:24])
    unitsize = roll.flex_data.p_unitsize.frame.filter(pl.col("p").cast(pl.Utf8) == "gas")["value"]
    flow = sum(v for k, v in _values(roll, "v_flow").items() if k[0] == "gas" and (k[-2], k[-1]) in keep)
    return flow * float(unitsize[0])


def _assert_follows_p2_plan(steps: dict) -> None:
    """The p2 rolls start at the plan (P2_STARTS), realise no gas and close the year at the plan's 120 MWh."""
    rolls = _p2_rolls(steps)
    assert [_start(r) for r in rolls] == pytest.approx(P2_STARTS, abs=TOL)
    assert sum(_realised_gas(r) for r in rolls) == pytest.approx(0.0, abs=TOL)
    last = rolls[-1]
    assert _values(last, "v_state")[(STATE, "p2", "u0096")] * _state_unitsize(last) == pytest.approx(120.0, abs=TOL)


def test_capacity_only_in_the_later_period(tmp_path_factory, coded_log):
    """Issue test 1: S has capacity only in p2.  The first p2 roll starts at sto_p2's planned 120 MWh, not at the
    carried 0, the year closes at 120 and the dispatch needs no gas (before: 120 MWh).  W-0651 names S."""
    steps = _run(tmp_path_factory, capacity=(0.0, 1.0))
    _assert_follows_p2_plan(steps)
    log = coded_log()
    assert "W-0651" in log
    assert f"{STATE}: carried 0 MWh, plan of solve 'sto_p2' 120 MWh" in log


@pytest.mark.parametrize("layout", ["siblings", pytest.param("rp_top", marks=pytest.mark.release_only)])
def test_later_period_starts_from_its_own_plan(tmp_path_factory, coded_log, layout):
    """Issue test 2: S in both periods, p1 ends empty (its plan), p2's plan starts full.  Also below a
    representative-period investment solve that hands the storage solves no plan (the UAE chain).  p1 is unchanged:
    its rolls need no gas and end at 0.  W-0651 names the jump from 0 to 120 MWh."""
    steps = _run(tmp_path_factory, layout=layout)
    _assert_follows_p2_plan(steps)
    assert "W-0651" in coded_log()
    p1 = [s for name, s in steps.items() if name.startswith("disp_p1")]
    assert sum(_realised_gas(r) for r in p1) == pytest.approx(0.0, abs=TOL)


@pytest.mark.parametrize("sbm", [pytest.param("bind_within_period", marks=pytest.mark.release_only),
                                 "bind_within_solve_blended_weights"])
def test_restart_for_the_binding_methods(tmp_path_factory, sbm):
    """Issue test 4: plain bind_within_period, and bind_within_solve_blended_weights (a rolling solve without
    representative periods uses it as bind_within_solve: it restarts at the storage solve's first step) behave as
    bind_within_period_blended_weights."""
    _assert_follows_p2_plan(_run(tmp_path_factory, sbm=sbm))


def test_restart_under_fix_usage(tmp_path_factory):
    """fix_usage: the p2 dispatch starts from sto_p2's planned 120 MWh as well.  The usage cap from the start of p2
    (the plan's net use) then lets the rolls serve the deficit days from the storage: no gas (before: 120 MWh)."""
    rolls = _p2_rolls(_run(tmp_path_factory, method="fix_usage"))
    assert _start(rolls[0]) == pytest.approx(120.0, abs=TOL)
    assert sum(_realised_gas(r) for r in rolls) == pytest.approx(0.0, abs=TOL)


@pytest.mark.release_only  # the restart at a period start is checked per commit by the sibling layout
@pytest.mark.parametrize("layout", ["one_upper_two_lower", "one_upper_one_lower"])
def test_restart_at_a_period_start_of_the_same_upper_solve(tmp_path_factory, layout):
    """One storage solve over p1 and p2 that closes S on each period: its plan restarts at p2's first step (120).
    Two contained dispatches: the second starts there (before: the carried 0, 120 MWh of gas).  One dispatch over
    both periods: the roll that starts p2 starts there (before: it wrapped to its horizon target, 45, and needed
    75 MWh of gas)."""
    _assert_follows_p2_plan(_run(tmp_path_factory, layout=layout))


def test_rolls_inside_a_period_keep_the_carry(tmp_path_factory, coded_log):
    """Issue test 3: both periods have data V, so p1 ends at 120 where p2's plan starts: the restart changes nothing
    (no note), and the later rolls continue from the previous roll (the plan's levels at their starts)."""
    steps = _run(tmp_path_factory, p1_data_v=True)
    _assert_follows_p2_plan(steps)
    assert "W-0651" not in coded_log()


@pytest.mark.parametrize("case", [
    {"sbm": "bind_forward_only"},
    *(pytest.param(case, marks=pytest.mark.release_only) for case in (
        {"sbm": "bind_forward_only", "layout": "one_upper_two_lower"}, {"method": "fix_price"},
        {"method": "fix_nothing"}, {"layout": "one_upper_two_lower", "handed": ["p1"]}))])
def test_unchanged_without_a_restart(tmp_path_factory, coded_log, case):
    """Issue test 5 and the rule's limits: a forward chain keeps the carry (sto_p2, or the one storage solve over
    both periods, continued from it), fix_price (a price, no level) and fix_nothing take nothing from the plan, and
    a storage solve that hands its plans for p1 only (plans_to_lower_solve_periods) gives p2 no restart: the first
    p2 roll starts at the carried 0 and no note is given."""
    steps = _run(tmp_path_factory, **case)
    assert _start(_p2_rolls(steps)[0]) == pytest.approx(0.0, abs=TOL)
    assert "W-0651" not in coded_log()


def test_behaviour_notice_with_the_marker(tmp_path_factory, coded_log):
    """An upgraded database (marker nested_storage_start_at_plan_start) names S in the behaviour notice W-0652."""
    _run(tmp_path_factory, capacity=(0.0, 1.0), marker=True)
    assert "W-0652" in coded_log()
