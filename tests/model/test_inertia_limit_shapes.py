"""``group.inertia_limit`` and ``group.non_synchronous_limit`` per time step (C-5).

Both limits take a constant, a period map, a time map or a period + time map.  The reader keeps the authored dims
(``pdtGroup_inertia_limit`` / ``pdtGroup_non_synchronous_limit``, dims ⊆ ``(g, d, t)``) and the rows read

    Σ inertia[g,d,t] + vq_inertia[g,d,t] · L[g,d,t] ≥ L[g,d,t]
    in_ns[g,d,t] − vq_non_synchronous[g,d,t] · Δt ≤ ns_limit[g,d,t] · out[g,d,t]

Each shape (a map with Spine's silent ``x`` index too) gives every period and step a value of its own, and every row has
the value of its cell, in a single, a rolling and a stochastic solve; the two parameters take the shapes in turn
(:data:`SHAPES`).  A time map (or the time level of a period + time map) must give a value for every time step of the solve:
a gap stops the run before its first solve, naming the group, the parameter and the missing time steps.

Vehicles (databases built from JSON, never a checked-in ``.sqlite``):
- ``coal_wind_inertia`` (``tests/fixtures/tests.json``): group electricity (west) with the inertia of coal_plant
  (coal_chp and water_pump also carry an inertia constant, but are not in the scenario); wind_plant made
  non-synchronous.  Two periods of 12 h, as a single solve and in rolls of 12 h with a jump of 8 h; and one of 48 h, single,
  rolled 24 h / 12 h, and with the solve's ``new_stepduration`` = 2 h.
- ``2_day_stochastic_dispatch`` (``stochastics.json``): ``period1`` and four branch periods; a group ``sys``
  (demand_node) with coal_plant's inertia and wind_plant non-synchronous.  The branch periods carry the anchor's
  value.
- Two toys in one model.  The binding hour: ``tests.json`` init / west / coal (coal_plant 500 MW, the only supply) with a
  demand of 600 MW, so coal_plant runs at its full 500 MW in every hour and cannot run up to buy inertia (no spare
  capacity: the over-production route through the downward slack is closed).  inertia_constant 1 → 500 MWs of inertia.
  electricity's limit is a time map with an authored 0 at t0010 (no requirement there); a second group g2 (west)
  has a constant limit (mixed shapes).  The units online: plant_b (a linear online variable) meets 300 MW on a node of
  its own, so the inertia comes from the units online, not from the flow.
"""
from __future__ import annotations

import csv
from pathlib import Path

import polars as pl
import pytest

from flextool.engine.input._param_shapes import ResolvedShape, Shape, promote_param_to_dt
from flextool.engine.input._limit_coverage import require_time_coverage
from flextool.engine.input._solve_state import FlexToolConfigError
from tests.db_utils import FIXTURES, b64_map, scenario_chain
from tests.engine._lp_rows import lp_by_name
from tests.engine._unit_db import RunCache, b64, flow, utf8, write_run_outputs
from tests.model._weekly_rolling import BRANCH_PERIODS, PERIOD, ptmap

pytestmark = pytest.mark.solver

STOCHASTICS_JSON = FIXTURES / "stochastics.json"
SOLVE = "y2020_2day_dispatch"
T48 = [f"t{i:04d}" for i in range(1, 49)]
_RUNS = RunCache()


def tmap(values: dict) -> list:
    return b64_map(values, "time")


DET_CHAIN = scenario_chain(FIXTURES / "tests.json", "coal_wind_inertia")
ROLLING = [["solve", SOLVE, "solve_mode", b64("rolling_window", "str")],
           ["solve", SOLVE, "rolling_solve_horizon", b64(24.0)],
           ["solve", SOLVE, "rolling_solve_jump", b64(12.0)]]
STEP2 = [["solve", SOLVE, "new_stepduration", b64(2.0)]]


def _det_values(inertia: list, ns: list) -> list:
    """coal_wind_inertia (electricity = west) with a non-synchronous limit on wind_plant."""
    return [["group", "electricity", "inertia_limit", inertia],
            ["group", "electricity", "has_non_synchronous", b64("yes", "str")],
            ["group", "electricity", "non_synchronous_limit", ns],
            ["group", "electricity", "penalty_non_synchronous", b64(4000.0)],
            ["unit__outputNode", ["wind_plant", "west"], "is_non_synchronous", b64("yes", "str")]]


# Stochastic vehicle: 2_day_stochastic_dispatch with a group sys (demand_node).
STOCH_CHAIN = scenario_chain(STOCHASTICS_JSON, "2_day_stochastic_dispatch")
STOCH_ENTITIES = [["group", "sys", None], ["group__node", ["sys", "demand_node"], None]]


def _stoch_values(inertia: list, ns: list) -> list:
    return [["group", "sys", "has_inertia", b64("yes", "str")],
            ["group", "sys", "inertia_limit", inertia],
            ["group", "sys", "penalty_inertia", b64(5000.0)],
            ["unit__outputNode", ["coal_plant", "demand_node"], "inertia_constant", b64(4.0)],
            ["group", "sys", "has_non_synchronous", b64("yes", "str")],
            ["group", "sys", "non_synchronous_limit", ns],
            ["group", "sys", "penalty_non_synchronous", b64(4000.0)],
            ["unit__outputNode", ["wind_plant", "demand_node"], "is_non_synchronous", b64("yes", "str")]]


def _run(tmp_path_factory, alt: str, values: list, chain: list[str] = DET_CHAIN, **options) -> dict:
    steps, _, _ = _RUNS.get(tmp_path_factory, alt=alt, values=values, base_chain=chain, **options)
    assert steps and all(step.solution is not None for step in steps.values())
    return steps


def _families(lp: tuple[dict, dict]) -> set[str]:
    return {nm.split("[", 1)[0] for nm in lp[0]}


def _cells(fd, field: str) -> dict[tuple[str, str, str], float]:
    """``(g, d, t) -> value`` of a group limit promoted onto the solve's ``dt``; fails on a duplicate cell."""
    f = utf8(promote_param_to_dt(getattr(fd, field), fd.dt).collect()).select("g", "d", "t", "value")
    assert not f.select("g", "d", "t").is_duplicated().any(), f"{field}: duplicate (g, d, t) cells"
    return {(g, d, t): float(v) for g, d, t, v in f.iter_rows()}


# ---------------------------------------------------------------------------
# Every shape: the value of each cell

TWO_PERIODS = ["p2020", "p2025"]
SHORT = [["timeset", "2day", "timeset_duration", b64_map({"t0001": 12.0}, None)],
         ["solve", SOLVE, "period_timeset", b64_map({d: "2day" for d in TWO_PERIODS})],
         ["solve", SOLVE, "realized_periods", b64(TWO_PERIODS)],
         ["solve", SOLVE, "years_represented", b64_map({d: 5.0 for d in TWO_PERIODS})]]
SHORT_ROLLS = [["solve", SOLVE, "solve_mode", b64("rolling_window")], ["solve", SOLVE, "rolling_solve_horizon", b64(12.0)],
               ["solve", SOLVE, "rolling_solve_jump", b64(8.0)]]
#: Demand of electricity in the first 12 h of west's inflow in tests.json, MW: the group's supply, as no flow leaves west.
WEST_DEMAND = [589.0, 537.0, 506.0, 482.0, 472.0, 454.0, 423.0, 438.0, 474.0, 518.0, 538.0, 558.0]
STOCH_DEMAND = 3000.0


def _cell(shape: str, base: float, periods: list[str], d: str, t: str) -> float:
    """The value of the cell: *base* times a factor of its period, its step or both."""
    period, step = 1.0 + periods.index(d) / 4.0, 1.0 + T48.index(t) / 100.0
    kind = shape.removesuffix("_x")
    return base * {"constant": 1.0, "period": period, "time": step, "period_time": period * step}[kind]


def _shaped(shape: str, base: float, periods: list[str], steps: list[str]) -> list:
    """The value of *shape* (``_x``: without an index name) as a packed value."""
    if shape == "constant":
        return b64(base)
    if shape == "period_time":
        return ptmap({d: {t: _cell(shape, base, periods, d, t) for t in steps} for d in periods})
    name = None if shape.endswith("_x") else shape
    if shape.startswith("period"):
        return b64_map({d: _cell(shape, base, periods, d, steps[0]) for d in periods}, name)
    return b64_map({t: _cell(shape, base, periods, periods[0], t) for t in steps}, name)


#: case -> (solves, shape of the inertia limit, shape of the non-synchronous limit)
SHAPES = {"single_1": (1, "period", "period_time"), "single_2": (1, "constant", "time"),
          "rolling_1": (3, "period_time", "period_x"), "rolling_2": (3, "time_x", "constant"),
          "stochastic_1": (1, "period", "period_time"), "stochastic_2": (1, "time", "period")}
L_INERTIA = 200.0           # MWs
L_NS = 0.4                  # share
#: group -> the inertia that coal_plant gives when it runs at its whole capacity, MWs, and the arc of its flow: existing 500 MW
#: and inertia_constant 5 s in tests.json (alternatives coal and inertia); 2000 MW and the 4 s of :func:`_stoch_values`.
SUPPLY = {"electricity": (500.0 * 5.0, "coal_plant,coal_market,west"), "sys": (2000.0 * 4.0, "coal_plant,coal_market,demand_node")}


def _assert_each_row_has_its_cell(step, group: str, inertia, ns, demand) -> set[tuple[str, str]]:
    """By hand, with one-hour steps: the inertia row is Σ inertia + vq · L ≥ L with coal_plant as the only supply, the
    non-synchronous row wind's infeed − vq ≤ share · demand.  *inertia*, *ns*, *demand*: functions of the cell (d, t).
    Returns the cells."""
    fd = step.flex_data
    cells = set(utf8(fd.dt).select("d", "t").iter_rows())
    rows = lp_by_name(fd)[0]
    for family, field, limit in (("inertia_constraint", "pdtGroup_inertia_limit", inertia),
                                 ("non_sync_constraint", "pdtGroup_non_synchronous_limit", ns)):
        assert {row for row in rows if row.startswith(family)} == {f"{family}[{group},{d},{t}]" for d, t in cells}
        assert _cells(fd, field) == {(group, d, t): pytest.approx(limit(d, t), rel=1e-12) for d, t in cells}
    for d, t in cells:
        lower, upper, terms = rows[f"inertia_constraint[{group},{d},{t}]"]
        assert (lower, upper) == (pytest.approx(inertia(d, t), rel=1e-12), float("inf")), (d, t)
        supply, arc = SUPPLY[group]
        assert terms == {f"vq_inertia[{group},{d},{t}]": lower, f"v_flow[{arc},{d},{t}]": pytest.approx(supply, rel=1e-12)}, (d, t)
        lower, upper, terms = rows[f"non_sync_constraint[{group},{d},{t}]"]
        assert (lower, upper) == (float("-inf"), pytest.approx(ns(d, t) * demand(d, t), rel=1e-12)), (d, t)
        assert terms[f"vq_non_synchronous[{group},{d},{t}]"] == pytest.approx(-1.0, rel=1e-12), (d, t)
    return cells


@pytest.mark.parametrize("case", list(SHAPES))
def test_every_row_has_the_limit_of_its_cell(tmp_path_factory, case) -> None:
    """In rolls each window has its own hours (a map joined to the wrong ones fails); a branch period takes the value of
    its anchor."""
    solves, of_inertia, of_ns = SHAPES[case]
    if case.startswith("stochastic"):
        periods, steps, group = [PERIOD], T48, "sys"
    else:
        periods, steps, group = TWO_PERIODS, T48[:12], "electricity"
    limits = [_shaped(shape, base, periods, steps) for shape, base in ((of_inertia, L_INERTIA), (of_ns, L_NS))]
    if group == "sys":
        run = _run(tmp_path_factory, case, _stoch_values(*limits), STOCH_CHAIN, entities=STOCH_ENTITIES,
                   fixture_json=STOCHASTICS_JSON)
    else:
        run = _run(tmp_path_factory, case, SHORT + (SHORT_ROLLS if solves > 1 else []) + _det_values(*limits))
    assert len(run) == solves, list(run)
    seen = set()
    for step in run.values():
        seen |= _assert_each_row_has_its_cell(
            step, group, lambda d, t: _cell(of_inertia, L_INERTIA, periods, d.split("_")[0], t),
            lambda d, t: _cell(of_ns, L_NS, periods, d.split("_")[0], t),
            lambda d, t: STOCH_DEMAND if group == "sys" else WEST_DEMAND[T48.index(t)])
    assert seen == {(d, t) for d in (BRANCH_PERIODS if group == "sys" else periods) for t in steps}


def test_an_authored_zero_is_a_limit_of_zero(tmp_path_factory) -> None:
    """A non-synchronous time map with a 0 at t0008: the row is there with a right-hand side of 0 · demand = 0, so any
    wind infeed there is slack; its neighbours keep 0.4 of the demand."""
    (step,) = _run(tmp_path_factory, "ns_zero_hour", SHORT + _det_values(b64(L_INERTIA), tmap(
        {t: 0.0 if t == "t0008" else L_NS for t in T48[:12]}))).values()
    _assert_each_row_has_its_cell(step, "electricity", lambda d, t: L_INERTIA, lambda d, t: 0.0 if t == "t0008" else L_NS,
                                  lambda d, t: WEST_DEMAND[T48.index(t)])


def test_solve_step_aggregation_takes_the_step_mean(tmp_path_factory) -> None:
    """With the solve's ``new_stepduration`` = 2 h, an hourly map alternating 100 / 300 MWs (inertia) and
    0.2 / 0.6 (non-synchronous) gives, on each 2 h step, the Δt-weighted mean: (1·100 + 1·300)/2 = 200 MWs and
    (0.2 + 0.6)/2 = 0.4 (the solve-level new_stepduration description: the other time series are averaged).  In MWh of
    the step: the first may take 0.4 · (589 + 537) = 450.4 from wind.  Before C-13 the 2 h step took the first hour's
    value (100 MWs / 0.2)."""
    (step,) = _run(tmp_path_factory, "step2", STEP2 + SHORT + _det_values(
        tmap({t: 100.0 if i % 2 == 0 else 300.0 for i, t in enumerate(T48[:12])}),
        tmap({t: 0.2 if i % 2 == 0 else 0.6 for i, t in enumerate(T48[:12])}))).values()
    rows = lp_by_name(step.flex_data)[0]
    cells = set(utf8(step.flex_data.dt).select("d", "t").iter_rows())
    assert cells == {(d, t) for d in TWO_PERIODS for t in T48[:12:2]}
    for d, t in cells:
        lower, _upper, terms = rows[f"inertia_constraint[electricity,{d},{t}]"]
        assert (lower, terms[f"vq_inertia[electricity,{d},{t}]"]) == pytest.approx((200.0, 200.0), rel=1e-12)
        i = T48.index(t)
        _lower, upper, terms = rows[f"non_sync_constraint[electricity,{d},{t}]"]
        assert upper == pytest.approx(0.4 * (WEST_DEMAND[i] + WEST_DEMAND[i + 1]), rel=1e-12)
        assert terms[f"vq_non_synchronous[electricity,{d},{t}]"] == pytest.approx(-2.0, rel=1e-12)


# ---------------------------------------------------------------------------
# A time map must cover every time step of the solve


def _run_expecting_error(tmp_path_factory, monkeypatch, alt: str, values: list,
                         entities: list | None = None) -> tuple[str, int]:
    """Run ``values`` on coal_wind_inertia; return the FlexToolConfigError's message and how many LPs were built."""
    import flextool.engine.model.core as core
    from flextool.engine import run_chain_from_db
    from tests.engine._unit_db import make_db

    built = []
    real = core.build_flextool
    monkeypatch.setattr(core, "build_flextool", lambda *a, **k: built.append(1) or real(*a, **k))
    url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=DET_CHAIN, entities=entities)
    with pytest.raises(FlexToolConfigError) as err:
        run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp(f"{alt}_out"))
    return str(err.value), len(built)


def test_rolling_time_map_gap_stops_the_run_before_the_first_roll(tmp_path_factory, monkeypatch) -> None:
    """A non_synchronous_limit time map 0.5 on t0001-t0012 only, in the 48 h solve rolled with a 24 h horizon and a
    12 h jump.  The first roll (t0001-t0024) already misses t0013-t0024, the later rolls every hour: the run stops
    before any LP is built, naming the group, the parameter, the first five missing hours and their count
    (48 - 12 = 36)."""
    msg, built = _run_expecting_error(tmp_path_factory, monkeypatch, "c13_ns_partial_rolling",
                                      ROLLING + _det_values(b64(L_INERTIA), tmap({t: 0.5 for t in T48[:12]})))
    assert built == 0, msg
    assert "group 'electricity', parameter 'non_synchronous_limit'" in msg
    assert "36 time step(s) used by solve 'y2020_2day_dispatch': t0013, t0014, t0015, t0016, t0017 and 31 more" in msg


def test_rolling_time_map_gap_in_a_later_roll_stops_the_run_before_the_first_roll(tmp_path_factory,
                                                                                   monkeypatch) -> None:
    """The same rolling solve (rolls t0001-t0024, t0013-t0036, t0025-t0048, t0037-t0048) with a time map that leaves
    out only t0040: the first roll is covered, so the per-solve check of the first roll passes and only the run's
    check of every roll, before the first one, can stop the run before any LP is built."""
    lim = tmap({t: 0.5 for t in T48 if t != "t0040"})
    msg, built = _run_expecting_error(tmp_path_factory, monkeypatch, "c13_ns_gap_later_roll",
                                      ROLLING + _det_values(b64(L_INERTIA), lim))
    assert built == 0, msg
    assert ("group 'electricity', parameter 'non_synchronous_limit': the map has no value for 1 time step(s) used "
            "by solve 'y2020_2day_dispatch': t0040.") in msg


# A second solve after the 48 h one, on the next day of the same timeline (t0049-t0072).
LATE_DAY_ENTITIES = [["solve", "late_day", None], ["timeset", "late_day_ts", None]]
LATE_DAY = [
    ["model", "flexTool", "solves",
     b64({"value_type": "str", "data": ["y2020_2day_dispatch", "late_day"]}, "array")],
    ["solve", "late_day", "solve_mode", b64("single_solve", "str")],
    ["solve", "late_day", "period_timeset", b64({"index_type": "str", "index_name": "period",
                                                 "data": [["p2020", "late_day_ts"]]}, "map")],
    ["solve", "late_day", "realized_periods", b64({"value_type": "str", "data": ["p2020"]}, "array")],
    ["timeset", "late_day_ts", "timeline", b64("y2020", "str")],
    ["timeset", "late_day_ts", "timeset_duration", b64({"index_type": "str", "data": [["t0049", 24.0]]}, "map")],
]


def test_silent_x_time_map_without_a_key_in_a_later_solve_is_an_error(tmp_path_factory, monkeypatch) -> None:
    """A non_synchronous_limit map with Spine's silent ``x`` index on t0001-t0048, in a run of the 48 h solve and a
    second solve on t0049-t0072.  The map is read as a time map against the steps of the whole run, so the second
    solve, which holds none of its keys, misses all 24 hours (before: the group had no value there, a limit of 0
    without a word)."""
    lim = b64_map({t: 0.5 for t in T48}, None)
    msg, built = _run_expecting_error(tmp_path_factory, monkeypatch, "c13_ns_silent_late_solve",
                                      LATE_DAY + _det_values(b64(L_INERTIA), lim), entities=LATE_DAY_ENTITIES)
    assert built == 0, msg
    assert ("group 'electricity', parameter 'non_synchronous_limit': the map has no value for 24 time step(s) used "
            "by solve 'late_day': t0049, t0050, t0051, t0052, t0053 and 19 more") in msg
    assert "give 1 for a time step without a limit" in msg


def test_a_solve_that_leaves_the_limits_out_is_not_checked(tmp_path_factory) -> None:
    """Gaps in both time maps (inertia without t0007, non-synchronous without t0040) in a rolling solve with
    reduce_system_detail_method = inertia_non_synchronous: the solve never builds either limit, so neither the check of the
    run nor that of a roll stops it, and it solves with no inertia or non-synchronous rows."""
    steps = _run(tmp_path_factory, "reduced_gap", ROLLING + [
        ["solve", SOLVE, "reduce_system_detail_method", b64("inertia_non_synchronous", "str")]] + _det_values(
        tmap({t: L_INERTIA for t in T48 if t != "t0007"}), tmap({t: 0.5 for t in T48 if t != "t0040"})))
    for name, step in steps.items():
        fams = _families(lp_by_name(step.flex_data))
        assert not {"inertia_constraint", "non_sync_constraint"} & fams, f"{name}: {sorted(fams)}"


def test_inertia_time_map_gap_is_an_error(tmp_path_factory, monkeypatch) -> None:
    """An inertia_limit time map without t0007 and t0030 in a solve with new_stepduration = 2 h: the check is on the
    original hours, so both are named (count 2; t0007 is inside the 2 h step t0007-t0008, t0030 not one of its labels)."""
    lim = tmap({t: L_INERTIA for t in T48 if t not in ("t0007", "t0030")})
    msg, built = _run_expecting_error(tmp_path_factory, monkeypatch, "c5_gap_inertia_step2",
                                      STEP2 + _det_values(lim, b64(L_NS)))
    assert built == 0, msg
    assert ("group 'electricity', parameter 'inertia_limit': the map has no value for 2 time step(s) used by "
            "solve 'y2020_2day_dispatch': t0007, t0030.") in msg


def test_period_time_map_gap_is_an_error(tmp_path_factory, monkeypatch) -> None:
    """The time level of a period + time map must cover the solve too: p2020 without t0048 is named as p2020/t0048."""
    lim = ptmap({"p2020": {t: L_NS for t in T48[:-1]}})
    msg, _ = _run_expecting_error(tmp_path_factory, monkeypatch, "c5_gap_ns_pt", _det_values(b64(L_INERTIA), lim))
    assert "parameter 'non_synchronous_limit': the map has no value for 1 time step(s)" in msg
    assert "p2020/t0048" in msg


def _resolved_time_map(values: dict[str, dict[str, float]]) -> ResolvedShape:
    rows = [(g, t, v) for g, tv in values.items() for t, v in tv.items()]
    frame = pl.DataFrame(rows, schema={"name": pl.Utf8, "t": pl.Utf8, "value": pl.Float64}, orient="row")
    return ResolvedShape(Shape.MAP_TIME, frame, ("name",), None, "t")


def test_time_coverage_checks_only_the_flagged_groups_and_counts_zero_as_a_value() -> None:
    """g1 gives every step (one of them an authored 0), g2 leaves out t3 and has a NaN at t2, g3 leaves out
    everything but is not flagged: only g2 is named, with t2 and t3."""
    steps = pl.DataFrame({"d": ["p"] * 3, "t": ["t1", "t2", "t3"]})
    resolved = _resolved_time_map({"g1": {"t1": 1.0, "t2": 0.0, "t3": 1.0}, "g2": {"t1": 1.0, "t2": float("nan")},
                                   "g3": {"t1": 1.0}})
    require_time_coverage(resolved, steps, entity_class="group", parameter_name="inertia_limit", active={"g1"})
    with pytest.raises(FlexToolConfigError) as err:
        require_time_coverage(resolved, steps, entity_class="group", parameter_name="inertia_limit",
                              active={"g1", "g2"}, solve="s_roll_2")
    assert str(err.value).startswith("group 'g2', parameter 'inertia_limit': the map has no value for 2 time "
                                     "step(s) used by solve 's', roll 2: t2, t3.")


# ---------------------------------------------------------------------------
# The two toys (hand-derived), one model

HOUR = "t0005"
NO_LIMIT = "t0010"          # authored 0 in electricity's time map: no requirement there
PENALTY = 5000.0            # CUR/MWs
G2_LIMIT = 300.0            # MWs, constant: met by coal_plant's 500 MWs in every hour
ONLINE_LIMIT = 1500.0       # MWs
ONLINE_CONSTANT = 2.0       # s
TOY_ENTITIES = [["group", "g2", None], ["group__node", ["g2", "west"], None], ["node", "island", None],
                ["unit", "plant_b", None], ["unit__inputNode", ["plant_b", "coal_market"], None],
                ["unit__outputNode", ["plant_b", "island"], None], ["group", "online", None],
                ["group__node", ["online", "island"], None]]
TOY_VALUES = [
    ["node", "west", "inflow", b64(-600.0)],
    ["group", "electricity", "inertia_limit",
     tmap({t: 0.0 if t == NO_LIMIT else 800.0 if t == HOUR else 200.0 for t in T48})],
    ["group", "g2", "inertia_limit", b64(G2_LIMIT)], ["group", "online", "inertia_limit", b64(ONLINE_LIMIT)],
    *(["group", g, name, b64(value)] for g in ("electricity", "g2", "online")
      for name, value in (("has_inertia", "yes"), ("penalty_inertia", PENALTY))),
    ["unit__outputNode", ["coal_plant", "west"], "inertia_constant", b64(1.0)],
    ["node", "island", "node_type", b64("balance")], ["node", "island", "inflow", b64(-300.0)],
    *(["unit", "plant_b", name, b64(value)] for name, value in (
        ("existing", 500.0), ("efficiency", 0.4), ("conversion_method", "min_load_efficiency"),
        ("efficiency_at_min_load", 0.3), ("min_load", 0.5), ("startup_cost", 100.0), ("startup_method", "linear"))),
    ["unit__outputNode", ["plant_b", "island"], "inertia_constant", b64(ONLINE_CONSTANT)]]


@pytest.fixture(scope="module")
def toys(tmp_path_factory) -> tuple:
    """``(the step, the folder of its CSV results)``."""
    steps, folder, scenario = _RUNS.get(tmp_path_factory, alt="c5_toys", values=TOY_VALUES, entities=TOY_ENTITIES,
                                        base_chain=["init", "west", "coal"], results=True)
    out = tmp_path_factory.mktemp("c5_toys_out")
    write_run_outputs(steps, folder, scenario, out, write_methods=("parquet", "csv"))
    (step,) = steps.values()
    return step, out / "output_csv" / scenario


def _csv(folder: Path, name: str) -> list[dict]:
    with open(folder / name, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _unit_inertia(folder: Path) -> dict[tuple[str, str, str], dict[str, float]]:
    """``{(group, unit, node): {time: MWs}}`` of group__unit__node_inertia__dt, whose header has three lines."""
    with open(folder / "group__unit__node_inertia__dt.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    return {column: {r[2]: float(r[3 + j]) for r in rows[3:]}
            for j, column in enumerate(zip(rows[0][3:], rows[1][3:], rows[2][3:]))}


def _vq(step) -> dict[tuple[str, str], float]:
    return {(g, t): float(v) for g, t, v in
            utf8(step.solution.value("vq_inertia")).select("g", "t", "value").iter_rows()}


def test_time_map_binds_in_one_hour_only(toys) -> None:
    """Hand derivation: coal_plant gives 1 · 500 MW = 500 MWs in every hour.
    Outside t0005: 500 + vq · 200 ≥ 200 → vq = 0.  At t0005: 500 + vq · 800 ≥ 800 → vq = 300/800 = 0.375, a
    shortfall of 300 MWs, priced 300 · 5000 · Δt (1 h) · timestep_weight (1) = 1.5e6 CUR in that hour.
    At t0010 the map gives 0: no requirement, the slack is reported as 0 MWs (not blank) and costs 0.
    g2 (constant 300 MWs ≤ 500 MWs) has no shortfall."""
    step, out = toys
    coal = flow(step, "coal_plant", "coal_market", "west")
    assert coal.len() == 48 and all(v == pytest.approx(500.0, rel=1e-9) for v in coal.to_list())
    vq = {(g, t): v for (g, t), v in _vq(step).items() if g != "online"}
    assert set(vq) == {(g, t) for g in ("electricity", "g2") for t in T48}
    assert vq[("electricity", HOUR)] == pytest.approx(0.375, rel=1e-9)
    # vq at t0010 is in no row and has no cost (its value is arbitrary): left out here.
    assert all(abs(v) < 1e-9 for (g, t), v in vq.items() if (g, t) not in {("electricity", HOUR),
                                                                             ("electricity", NO_LIMIT)})
    slack = {r["time"]: (float(r["electricity"]), float(r["g2"])) for r in _csv(out, "slack__inertia_group__dt.csv")}
    assert set(slack) == set(T48)
    assert slack[HOUR][0] == pytest.approx(300.0, rel=1e-9)
    assert slack[NO_LIMIT] == (0.0, 0.0)
    assert all(abs(v) < 1e-6 for t, (e, g2) in slack.items() for v in ((e, g2) if t != HOUR else (g2,)))
    cost = {r["time"]: float(r["inertia slack penalty"]) for r in _csv(out, "costs__dt.csv")}
    other = 500.0 * PENALTY         # the shortfall of the other toy, in every hour
    assert cost == {t: pytest.approx(300.0 * PENALTY * 1.0 * 1.0 + other if t == HOUR else other, rel=1e-9) for t in T48}


def test_mixed_shapes_and_an_authored_zero_hour(toys) -> None:
    """One parameter, two shapes: g2's constant reaches every (d, t), electricity's time map its own hours (800 at
    t0005, 200 elsewhere, an authored 0 at t0010, dropped as no requirement).  The t0010 row of electricity is
    Σ inertia ≥ 0 without the slack."""
    fd = toys[0].flex_data
    cells = _cells(fd, "pdtGroup_inertia_limit")
    assert {t: v for (g, _, t), v in cells.items() if g == "g2"} == {t: G2_LIMIT for t in T48}
    assert {t: v for (g, _, t), v in cells.items() if g == "electricity"} == {
        t: (800.0 if t == HOUR else 200.0) for t in T48 if t != NO_LIMIT}
    rows = lp_by_name(fd)[0]
    lo, hi, terms = rows[f"inertia_constraint[electricity,p2020,{NO_LIMIT}]"]
    assert (lo, hi) == (0.0, float("inf"))
    assert f"vq_inertia[electricity,p2020,{NO_LIMIT}]" not in terms
    assert terms["v_flow[coal_plant,coal_market,west,p2020,t0010]"] == pytest.approx(500.0, rel=1e-12)
    lo, _, terms = rows[f"inertia_constraint[electricity,p2020,{HOUR}]"]
    assert lo == pytest.approx(800.0, rel=1e-12)
    assert terms[f"vq_inertia[electricity,p2020,{HOUR}]"] == pytest.approx(800.0, rel=1e-12)
    lo, _, terms = rows["inertia_constraint[g2,p2020,t0010]"]
    assert lo == pytest.approx(G2_LIMIT, rel=1e-12)
    assert terms["vq_inertia[g2,p2020,t0010]"] == pytest.approx(G2_LIMIT, rel=1e-12)


def test_inertia_output_tables(toys) -> None:
    """The group inertia tables hold the inertia the row counts: coal_plant's flow 500 MW · inertia_constant 1 =
    500 MWs in every hour, in group_inertia__dt (electricity, g2) and group__unit__node_inertia__dt
    ((electricity | g2), coal_plant, west).  Before the fix both tables were empty (the (process, node) columns
    were compared with the group's node names)."""
    _step, out = toys
    for g in ("electricity", "g2"):
        group = {r["time"]: float(r[g]) for r in _csv(out, "group_inertia__dt.csv")}
        assert set(group) == set(T48) and all(v == pytest.approx(500.0, rel=1e-9) for v in group.values()), g
    tables = _unit_inertia(out)
    assert sorted(tables) == [("electricity", "coal_plant", "west"), ("g2", "coal_plant", "west"),
                              ("online", "plant_b", "island")]
    for column in (("electricity", "coal_plant", "west"), ("g2", "coal_plant", "west")):
        assert tables[column] == {t: pytest.approx(500.0, rel=1e-9) for t in T48}


def test_inertia_output_of_units_online(toys) -> None:
    """plant_b (500 MW, one unit of 500 MW, linear online) meets a demand of 300 MW.  Its inertia counts the
    capacity online: the shortfall costs 5000 CUR/MWs, so the unit stays fully online (online = 1, 500 MW), far
    cheaper than the shortfall.  Inertia = online 1 · unitsize 500 MW · inertia_constant 2 s = 1000 MWs, in
    group_inertia__dt and group__unit__node_inertia__dt (a flow-based count would give 300 · 2 = 600 MWs);
    the shortfall is 1500 − 1000 = 500 MWs."""
    step, out = toys
    on = utf8(step.solution.value("v_online_linear")).filter(pl.col("p") == "plant_b")["value"]
    assert on.to_list() == pytest.approx([1.0] * 48, rel=1e-9)
    assert flow(step, "plant_b", "coal_market", "island").to_list() == pytest.approx([300.0] * 48, rel=1e-9)
    for name, value in (("group_inertia__dt.csv", 1000.0), ("slack__inertia_group__dt.csv", 500.0)):
        assert {r["time"]: float(r["online"]) for r in _csv(out, name)} == {
            t: pytest.approx(value, rel=1e-9) for t in T48}, name
    assert _unit_inertia(out)[("online", "plant_b", "island")] == {t: pytest.approx(1000.0, rel=1e-9) for t in T48}


# ---------------------------------------------------------------------------
# The output's limit lookup (calc_slacks)


def _frame(times: list, values: list, *, names=("period", "time")):
    import pandas as pd

    idx = pd.MultiIndex.from_tuples([("p2020", t) for t in times], names=list(names))
    return pd.DataFrame({"electricity": values}, index=idx)


def test_slack_limit_lookup_fills_only_the_steps_without_a_limit() -> None:
    """A step the limit leaves out reads 0; a step it gives keeps its value (the shortfall survives)."""
    from flextool.process_outputs.calc_slacks import inertia_limit_on_slack_cells
    from tests._support.result_frames import frame, table

    q = _frame(["t0001", "t0002", "t0003"], [0.0, 0.375, 0.5])
    got = frame(inertia_limit_on_slack_cells(table(_frame(["t0002", "t0003"], [800.0, 200.0])), table(q)))
    assert got["electricity"].tolist() == [0.0, 800.0, 200.0]
    assert q.mul(got)["electricity"].tolist() == [0.0, 300.0, 100.0]


@pytest.mark.parametrize("limit", [
    _frame([1, 2], [800.0, 200.0]),                                  # time labels of another type
    _frame(["T0001", "T0002"], [800.0, 200.0]),                      # another spelling
    _frame(["t0001", "t0002"], [800.0, 200.0], names=("d", "t")),    # other level names
], ids=["int_times", "spelling", "level_names"])
def test_slack_limit_lookup_rejects_a_misaligned_limit(limit) -> None:
    """A limit with values whose index does not line up with the slack's raises instead of reading 0 everywhere
    (which would report every shortfall as 0 MWs)."""
    from flextool.process_outputs.calc_slacks import inertia_limit_on_slack_cells
    from tests._support.result_frames import table

    with pytest.raises(ValueError, match="group_inertia_limit"):
        inertia_limit_on_slack_cells(table(limit), table(_frame(["t0001", "t0002"], [0.375, 0.0])))
