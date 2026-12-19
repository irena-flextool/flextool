"""Per-roll CO2 limits of a nested rolling solve from the upper solve's plan (``co2_max_nested_method``).

A group with ``co2_max_nested_method`` *cap_from_upper_level* under a solve that lists the period in its
``plans_to_lower_solve_periods`` gets, in each roll of the rolling solve it contains, the CO2 the upper solve planned
up to the roll's horizon end, plus the upper solve's unused allowance spread by hours, minus the CO2 realised so far.
*evenly_over_time* (the default) keeps the rule of the solve alone: the cap pro rata by hours reached.

Toy C (tiny model from the schema JSON): 96 h of 1 h steps, one period p1; demand 10 MW; PV 15 MW with availability
0.2 in t1-48 and 1.0 in t49-96, so gas must give 7 MW in t1-48 (336 MWh) and nothing after.  Gas: efficiency 1, input
node ``fuel`` (commodity with ``co2_content`` 1 t/MWh), 100 CUR/MWh; group ``cg`` on ``fuel``.  Unmet demand costs
10000 CUR/MWh, so each roll burns all the CO2 it may.  ``up``: single solve over the 96 h, contains ``disp``, hands
plans for p1.  ``disp``: rolling, horizon 30 h, jump 24 h.  s = 96/8760 (1/s = 91.25), y = 1.

A1 ``co2_max_period`` 21900 t/a (240 t): ``up`` burns 240 t in t1-48 (P(30) ∈ [114, 210], P(48) = 240).  Roll 0
  may burn P(30) by t30, so it realises at least P(30) − 42 ≥ 72 t; roll 1 may burn 240 − r0 ≤ 168 = the need in
  t25-48: realised 240 t.  evenly_over_time: 240·30/96 = 75 by t30, 240·54/96 = 135 by t54: 135 t.
A2 ``co2_max_period`` 32850 t/a (360 t): ``up`` is unique, P(h) = 7·min(h, 48), unused allowance M = 360 − 336 = 24.
  Roll 0 quota 210 + 24·30/96 = 217.5 t (row RHS 217.5·91.25 = 19846.875), roll 1 quota 336 + 24·54/96 = 349.5 t
  (RHS (349.5 − 168)·91.25 = 16561.875): gas 336 t.  evenly_over_time: 112.5 by t30, 202.5 by t54: 202.5 t.
    A stochastic ``disp`` that forks at the start of p2 (p2 like p1): each forecast period's row in roll 0 ends at
    the forecast's last step u0006, limit 42 + 24·6/96 = 43.5 t.
A3 two periods p1 (as above) and p2 (availability 1.0: no need), ``co2_max_total`` 21900 t represented (240 t).
  ``up`` burns 240 t in p1; the lower realises 240 t in p1.  evenly_over_time: 240·(54/96)/2 = 67.5 t.
    With ``disp`` over p1 only, the plan exempts it from seeing every period (``up`` does): 240 t.
A4 three levels: a representative-period solve ``inv`` without ``plans_to_lower_solve_periods`` contains ``up``, which
  contains ``disp`` as in A1: ``disp`` follows ``up``'s plan (240 t), ``inv`` hands no CO2 plan.
A5 (a) the representative-period ``inv`` directly containing ``disp`` and listing p1: configuration error naming
  ``inv``, p1 and ``cg``.  (b) the same without ``plans_to_lower_solve_periods``, (c) A1 with ``up`` listing no period,
  (d) ``disp`` alone: evenly_over_time (135 t) and warning W-0650 naming ``cg``.  (e) A1 with evenly_over_time: 135 t,
  no warning.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
import spinedb_api as api

pytestmark = pytest.mark.solver

REPO = Path(__file__).resolve().parents[2]
SCHEMA_JSON = REPO / "flextool" / "schemas" / "spinedb_schema.json"
N = 96
SHARE = N / 8760.0
TOL = 1e-5


def _m(data: dict, name: str) -> api.Map:
    return api.Map(list(data), list(data.values()), index_name=name)


def _steps(prefix: str = "t") -> list[str]:
    return [f"{prefix}{i:04d}" for i in range(1, N + 1)]


def _rp_weights() -> api.Map:
    """Blocks of 24 h: the first day stands for days 1 and 2, the third for days 3 and 4."""
    return _m({"t0001": _m({"t0001": 1.0}, "representative_period"),
               "t0025": _m({"t0001": 1.0}, "representative_period"),
               "t0049": _m({"t0049": 1.0}, "representative_period"),
               "t0073": _m({"t0049": 1.0}, "representative_period")}, "base_period")


def _build(tmp_path_factory, *, cap_period: float | None = 21900.0, cap_total: float | None = None,
           method: str = "cap_from_upper_level", second_period: bool = False, plans: bool = True,
           shape: str = "nested", rp_plans: bool = False, lower_periods: "list[str] | None" = None,
           stochastic_p2: bool = False):
    """Toy C; ``shape``: ``nested`` (up ⊃ disp), ``alone`` (disp top-level), ``rp_direct`` (RP inv ⊃ disp),
    ``three`` (RP inv ⊃ up ⊃ disp).  ``stochastic_p2``: p2 has p1's data (gas 7 MW in u1-48), and ``disp`` forks
    into two forecasts (no realised one) at the start of p2."""
    from flextool.update_flextool.db_handle import open_database_mapping
    from flextool.update_flextool.initialize_database import initialize_database

    work = tmp_path_factory.mktemp("co2_plan")
    db_path = work / "tiny.sqlite"
    initialize_database(str(SCHEMA_JSON), str(db_path))
    url = f"sqlite:///{db_path.resolve().as_posix()}"
    periods = ["p1", "p2"] if second_period else ["p1"]
    lower = lower_periods or periods
    timesets = {"p1": "ts_full", "p2": "ts_full2"}
    entities = [("model", "flextool"), ("timeline", "tl"), ("timeset", "ts_full"),
                ("node", "e"), ("node", "fuel"), ("commodity", "gasc"), ("commodity__node", ("gasc", "fuel")),
                ("unit", "pv"), ("unit", "gas"), ("unit__inputNode", ("gas", "fuel")),
                ("unit__outputNode", ("pv", "e")), ("unit__outputNode", ("gas", "e")),
                ("profile", "pvp"), ("unit__node__profile", ("pv", "e", "pvp")),
                ("group", "cg"), ("group__node", ("cg", "fuel")), ("solve", "disp")]
    availability = {t: (0.2 if i < 48 else 1.0) for i, t in enumerate(_steps())}
    values = [
        ("timeline", "tl", "timestep_duration", _m({t: 1.0 for t in _steps()}, "time")),
        ("timeset", "ts_full", "timeline", "tl"),
        ("timeset", "ts_full", "timeset_duration", _m({"t0001": float(N)}, "time")),
        ("node", "e", "node_type", "balance"),
        ("node", "e", "inflow", -10.0),
        ("node", "e", "penalty_up", 10000.0),
        ("node", "e", "penalty_down", 10000.0),
        ("node", "fuel", "node_type", "commodity"),
        ("commodity", "gasc", "co2_content", 1.0),
        ("unit", "pv", "existing", 15.0), ("unit", "pv", "efficiency", 1.0),
        ("unit", "gas", "existing", 20.0), ("unit", "gas", "efficiency", 1.0),
        ("unit__outputNode", ("gas", "e"), "other_operational_cost", 100.0),
        ("unit__node__profile", ("pv", "e", "pvp"), "profile_method", "upper_limit"),
        ("profile", "pvp", "profile", _m({**availability,
                                          **({u: (0.2 if stochastic_p2 and i < 48 else 1.0)
                                              for i, u in enumerate(_steps("u"))} if second_period else {})},
                                         "time")),
        ("group", "cg", "co2_method", "period" if cap_total is None else "total"),
        ("group", "cg", "co2_max_nested_method", method),
        ("solve", "disp", "solve_mode", "rolling_window"),
        ("solve", "disp", "rolling_solve_horizon", 102.0 if stochastic_p2 else 30.0),
        ("solve", "disp", "rolling_solve_jump", 96.0 if stochastic_p2 else 24.0),
        ("solve", "disp", "period_timeset", _m({p: timesets[p] for p in lower}, "period")),
        ("solve", "disp", "years_represented", _m({p: 1.0 for p in lower}, "period")),
        ("solve", "disp", "realized_periods", api.Array(lower)),
    ]
    if cap_total is None:
        values.append(("group", "cg", "co2_max_period", cap_period))
    else:
        values.append(("group", "cg", "co2_max_total", cap_total))
    top = "disp"
    if shape in ("nested", "three"):
        entities.append(("solve", "up"))
        values += [("solve", "up", "solve_mode", "single_solve"),
                   ("solve", "up", "period_timeset", _m({p: timesets[p] for p in periods}, "period")),
                   ("solve", "up", "years_represented", _m({p: 1.0 for p in periods}, "period")),
                   ("solve", "up", "contains_solves", api.Array(["disp"]))]
        if plans:
            values.append(("solve", "up", "plans_to_lower_solve_periods", api.Array(periods)))
        top = "up"
    if shape in ("rp_direct", "three"):
        entities += [("solve", "inv"), ("timeset", "ts_rp")]
        values += [("timeset", "ts_rp", "timeline", "tl"),
                   ("timeset", "ts_rp", "timeset_duration", _m({"t0001": 24.0, "t0049": 24.0}, "time")),
                   ("timeset", "ts_rp", "representative_period_weights", _rp_weights()),
                   ("solve", "inv", "solve_mode", "single_solve"),
                   ("solve", "inv", "period_timeset", _m({"p1": "ts_rp"}, "period")),
                   ("solve", "inv", "years_represented", _m({"p1": 1.0}, "period")),
                   ("solve", "inv", "invest_periods", api.Array(["p1"])),
                   ("solve", "inv", "realized_invest_periods", api.Array(["p1"])),
                   ("solve", "inv", "contains_solves", api.Array(["up" if shape == "three" else "disp"]))]
        if rp_plans:
            values.append(("solve", "inv", "plans_to_lower_solve_periods", api.Array(["p1"])))
        top = "inv"
    values.append(("model", "flextool", "solves", api.Array([top])))
    if stochastic_p2:
        values += [("solve", "disp", "stochastic_branches",
                    _m({"p2": _m({b: _m({"u0001": _m({"no": 1.0}, "realized")}, "analysis_time")
                                  for b in ("fa", "fb")}, "branch")}, "period")),
                   ("solve", "disp", "dispatch_realization_method", "within_solve")]
    if second_period:
        entities += [("timeline", "tl2"), ("timeset", "ts_full2")]
        values += [("timeline", "tl2", "timestep_duration", _m({u: 1.0 for u in _steps("u")}, "time")),
                   ("timeset", "ts_full2", "timeline", "tl2"),
                   ("timeset", "ts_full2", "timeset_duration", _m({"u0001": float(N)}, "time"))]
    with open_database_mapping(url) as db:
        _count, errors = api.import_data(
            db, alternatives=[("a", "")], scenarios=[("s", False, "")],
            scenario_alternatives=[("s", "a", None)], entities=entities,
            entity_alternatives=[(c, (n,) if isinstance(n, str) else n, "a", True)
                                 for c, n in entities if c in ("node", "unit")],
            parameter_values=[(c, e, p, v, "a") for c, e, p, v in values])
        assert not errors, errors[:5]
        db.commit_session("co2 plan toy")
    return url, work


def _run(tmp_path_factory, **kwargs):
    from flextool.engine import run_chain_from_db

    url, work = _build(tmp_path_factory, **kwargs)
    return run_chain_from_db(url, "s", work_folder=work / "w", keep_solutions=True)


def _rolls(steps) -> list:
    return [steps[name] for name in steps if name.startswith("disp")]


def _realised_gas(roll) -> float:
    """Gas output (MWh = t CO2) of a roll's realised steps."""
    realized = roll.flex_data.realized_dispatch
    keep = {(str(d), str(t)) for d, t in realized.select(realized.columns[0], realized.columns[1]).iter_rows()}
    unitsize = roll.flex_data.p_unitsize.frame.filter(pl.col("p").cast(pl.Utf8) == "gas")["value"]
    size = float(unitsize[0]) if unitsize.len() else 1.0
    frame = roll.solution.value("v_flow")
    frame = frame.with_columns([pl.col(c).cast(pl.Utf8) for c in frame.columns if c != "value"])
    rows = frame.filter((pl.col("p") == "gas") & (pl.col("sink") == "e"))
    return sum(v for d, t, v in rows.select("d", "t", "value").iter_rows() if (d, t) in keep) * size


def _gas(steps) -> float:
    rolls = _rolls(steps)
    assert rolls and all(r.solution is not None and r.solution.optimal for r in rolls)
    return sum(_realised_gas(r) for r in rolls)


def _quota(roll, total: bool = False) -> dict:
    param = getattr(roll.flex_data, "p_co2_plan_quota_total" if total else "p_co2_plan_quota_period")
    if param is None:
        return {}
    frame = param.frame.with_columns([pl.col(c).cast(pl.Utf8) for c in param.frame.columns if c != "value"])
    keys = [c for c in frame.columns if c != "value"]
    return {tuple(r[:-1]): r[-1] for r in frame.select(*keys, "value").iter_rows()}


def _period_rhs(roll, period: str = "p1") -> float:
    """The right-hand side of the roll's co2_max_period row of (cg, period), from the roll's own data."""
    from flextool.engine.model.core._co2 import _co2_period_cap_with_carry

    frame = _co2_period_cap_with_carry(roll.flex_data).frame
    frame = frame.with_columns(pl.col("g").cast(pl.Utf8), pl.col("d").cast(pl.Utf8))
    return float(frame.filter((pl.col("g") == "cg") & (pl.col("d") == period))["value"][0])


def test_period_cap_follows_the_plan(tmp_path_factory, coded_log):
    """A1."""
    steps = _run(tmp_path_factory)
    assert _gas(steps) == pytest.approx(240.0, abs=TOL)
    assert steps["up"].handoff.co2_plan is not None
    assert "W-0650" not in coded_log()


def test_unused_allowance_spread_by_hours(tmp_path_factory):
    """A2: the quota of roll 0 and roll 1, and the row's RHS (Q − realised) / s."""
    steps = _run(tmp_path_factory, cap_period=32850.0)
    rolls = _rolls(steps)
    assert _quota(rolls[0])[("cg", "p1")] == pytest.approx(217.5, abs=TOL)
    assert _quota(rolls[1])[("cg", "p1")] == pytest.approx(349.5, abs=TOL)
    realised = rolls[1].flex_data.p_co2_cum_realized_tonnes.frame
    r0 = float(realised.filter(pl.col("g").cast(pl.Utf8) == "cg")["value"][0])
    assert r0 == pytest.approx(168.0, abs=TOL)
    assert _period_rhs(rolls[0]) == pytest.approx(19846.875, abs=1e-3)
    assert _period_rhs(rolls[1]) == pytest.approx(16561.875, abs=1e-3)
    assert _gas(steps) == pytest.approx(336.0, abs=TOL)


def test_unused_allowance_evenly_over_time(tmp_path_factory):
    """A2 with evenly_over_time."""
    assert _gas(_run(tmp_path_factory, cap_period=32850.0, method="evenly_over_time")) == pytest.approx(
        202.5, abs=TOL)


def test_forecast_branches_follow_the_plan(tmp_path_factory):
    """A2 over two periods with p2 like p1 (``up`` unique: P_p2(h) = 7·min(h, 48), M_p2 = 360 − 336 = 24) and a
    stochastic ``disp`` (horizon 102 h, jump 96 h) that forks into forecasts fa, fb at the start of p2.  Roll 0
    holds p1 (t1-96) and the forecasts' u1-6: the row of each forecast period ends at u0006, so its limit is
    P_p2(6) + 24·6/96 = 42 + 1.5 = 43.5 t, RHS 43.5·91.25 = 3969.375 (the hours share would give 32850·6/96 =
    2053.125); p1: (336 + 24)·91.25 = 32850.  Roll 1 (u1-96 per forecast): (336 + 24)·91.25 = 32850 each."""
    steps = _run(tmp_path_factory, cap_period=32850.0, second_period=True, stochastic_p2=True)
    rolls = _rolls(steps)
    assert len(rolls) == 2 and all(r.solution is not None and r.solution.optimal for r in rolls)
    for branch in ("p2_fa", "p2_fb"):
        assert _quota(rolls[0])[("cg", branch)] == pytest.approx(43.5, abs=TOL)
        assert _period_rhs(rolls[0], branch) == pytest.approx(3969.375, abs=1e-3)
        assert _period_rhs(rolls[1], branch) == pytest.approx(32850.0, abs=1e-3)
    assert _period_rhs(rolls[0], "p1") == pytest.approx(32850.0, abs=1e-3)


def test_total_cap_follows_the_plan(tmp_path_factory):
    """A3."""
    assert _gas(_run(tmp_path_factory, cap_total=21900.0, second_period=True)) == pytest.approx(240.0, abs=TOL)


def test_total_cap_evenly_over_time(tmp_path_factory):
    """A3 with evenly_over_time."""
    assert _gas(_run(tmp_path_factory, cap_total=21900.0, second_period=True,
                     method="evenly_over_time")) == pytest.approx(67.5, abs=TOL)


def test_total_cap_of_a_lower_solve_without_every_period(tmp_path_factory):
    """A3 with ``disp`` over p1 only: its co2_max_total follows ``up``'s plan, so it need not see p2 (``up`` does):
    240 t.  With evenly_over_time it cannot tell its share of the limit: configuration error."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    assert _gas(_run(tmp_path_factory, cap_total=21900.0, second_period=True,
                     lower_periods=["p1"])) == pytest.approx(240.0, abs=TOL)
    with pytest.raises(FlexToolConfigError, match="co2_max_total"):
        _run(tmp_path_factory, cap_total=21900.0, second_period=True, lower_periods=["p1"],
             method="evenly_over_time")


def test_three_levels_the_containing_solve_plans(tmp_path_factory):
    """A4."""
    steps = _run(tmp_path_factory, shape="three")
    assert _gas(steps) == pytest.approx(240.0, abs=TOL)
    assert steps["inv"].handoff.co2_plan is None


def test_representative_period_upper_refused(tmp_path_factory):
    """A5 (a)."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match=r"'inv'.*p1.*'cg'|'cg'.*'inv'"):
        _run(tmp_path_factory, shape="rp_direct", rp_plans=True)


def test_representative_period_upper_without_a_cap_in_its_periods(tmp_path_factory):
    """A5 (a) with co2_max_period inf (no limit in p1): no group is capped in the listed period, so the
    representative-period ``inv`` may list it (e.g. for its storage plans); nothing limits the gas: 336 t."""
    assert _gas(_run(tmp_path_factory, shape="rp_direct", rp_plans=True,
                     cap_period=float("inf"))) == pytest.approx(336.0, abs=TOL)


@pytest.mark.parametrize("kwargs", [dict(shape="rp_direct"), dict(plans=False), dict(shape="alone")],
                         ids=["rp_without_plans", "upper_lists_nothing", "top_level"])
def test_no_plan_falls_back_with_a_warning(tmp_path_factory, coded_log, kwargs):
    """A5 (b), (c), (d)."""
    steps = _run(tmp_path_factory, **kwargs)
    assert _gas(steps) == pytest.approx(135.0, abs=TOL)
    log = coded_log()
    assert log.count("[W-0650]") == 1
    assert "'disp'" in log and "W-0650 cg: no CO2 plan for period(s) p1" in log


def test_evenly_over_time_unchanged(tmp_path_factory, coded_log):
    """A5 (e)."""
    steps = _run(tmp_path_factory, method="evenly_over_time")
    assert _gas(steps) == pytest.approx(135.0, abs=TOL)
    assert "W-0650" not in coded_log()


def test_co2_plan_table(tmp_path_factory):
    """group__co2_plan__period__t on A2: ``up`` planned 7 t/h to t48 (210 at t0030, 336 at t0048 and after);
    roll 0 realised 168 by t0024, roll 1 336 by t0048; the limits 217.5 at t0030 (roll 0) and 349.5 at t0054
    (roll 1)."""
    from flextool.engine import run_chain_from_db
    from flextool.lean_parquet import read_lean_parquet
    from tests.engine._unit_db import write_run_outputs

    url, work = _build(tmp_path_factory, cap_period=32850.0)
    steps = run_chain_from_db(url, "s", work_folder=work / "w", keep_solutions=True)
    folder = write_run_outputs(steps, work / "w", "s", tmp_path_factory.mktemp("co2_plan_out"))
    table = read_lean_parquet(folder / "group_co2_plan_dt_gp.parquet")
    table = table.droplevel(0, axis=1) if table.columns.nlevels > 2 else table
    long = table.stack(["group", "parameter"], future_stack=True).dropna()
    got = {(str(s), str(t), str(p)): float(v) for (s, _d, t, _g, p), v in long.items()}

    def at(solve_prefix: str, time: str, parameter: str) -> float:
        hits = [v for (s, t, p), v in got.items() if s.startswith(solve_prefix) and t == time and p == parameter]
        assert len(hits) == 1, (solve_prefix, time, parameter, hits)
        return hits[0]

    assert at("up", "t0030", "planned") == pytest.approx(210.0, abs=TOL)
    assert at("up", "t0096", "planned") == pytest.approx(336.0, abs=TOL)
    rolls = sorted({s for s, _t, _p in got if s.startswith("disp")})
    assert at(rolls[0], "t0024", "realised") == pytest.approx(168.0, abs=TOL)
    assert at(rolls[1], "t0048", "realised") == pytest.approx(336.0, abs=TOL)
    assert at(rolls[0], "t0030", "limit") == pytest.approx(217.5, abs=TOL)
    assert at(rolls[1], "t0054", "limit") == pytest.approx(349.5, abs=TOL)
