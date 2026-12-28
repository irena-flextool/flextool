"""A period map that names only some periods: the other periods take the parameter's default (item 79, pinning).

``availability`` (default 1) and ``efficiency`` (default 1) given as a period map ``{d: v}`` for one of two
periods must give the default in the other period -- not 0, not the authored value spread over both periods --
in a single solve, in rolls, in nested sub-solves and on a stochastic branch period (which inherits its
anchor's value).  Audited without a defect (``_common._availability_factor``, ``_derived`` efficiency,
``PdtLookup`` DEF1); these tests pin it.

Vehicle (``tests/fixtures/tests.json`` + one override alternative on ``init, west, coal``; independent oracle
``specs/bugfix/v1/oracle.md`` item 79): periods p2020 and p2025, each on the 1-step timeset ``one_hour``
(t0001, 1 h); ``years_represented`` 5 each, ``social_discount_rate`` 0, timestep weight 1.  The three cases stand side
by side in one model per kind of solve, each a node ``town`` (inflow -100 MW, penalty_up 1e4) with units of its own, the
case's letter after their names; the fixture's west has no demand.  coal_market price 10 CUR/MWh, gas_market price 50.
coal 100 MW from coal_market; gas 100 MW from gas_market, efficiency 1.  Operating-cost weight of a period::

    w_op[d] = step_duration * timestep_weight * years_represented / period_share = 1 * 1 * 5 / (1 / 8760) = 43 800

    case A  coal availability {p2020: 0.8}: p2020 coal 80 + gas 20 = 800 + 1000; p2025 coal 100 = 1000
            objective 43 800 * 2800 = 122 640 000
    case B  coal efficiency {p2025: 0.5}:   p2020 slope 1, coal 100 = 1000; p2025 slope 2, coal 100 = 2000
            objective 43 800 * 3000 = 131 400 000
    case C  case A + coal2 (100 MW, coal_market, efficiency 0.8, no availability): p2020 coal 80 (800) + coal2 20
            (fuel 25 MWh, 250); p2025 coal 100 (1000)
            objective 43 800 * 2050 = 89 790 000
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.db_utils import b64_map, named_apart
from tests.engine._unit_db import b64, is_realization, make_db, run, unitsize, utf8

W_OP = 43_800.0
COST = {"A": {"p2020": 1800.0, "p2025": 1000.0},
        "B": {"p2020": 1000.0, "p2025": 2000.0},
        "C": {"p2020": 1050.0, "p2025": 1000.0}}
#: The MW of each unit per period.
FLOWS = {"coal_A": (80.0, 100.0), "gas_A": (20.0, 0.0), "coal_B": (100.0, 100.0), "gas_B": (0.0, 0.0),
         "coal_C": (80.0, 100.0), "coal2_C": (20.0, 0.0), "gas_C": (0.0, 0.0)}
PERIODS = ["p2020", "p2025"]
SOLVE = "y2020_2day_dispatch"
CHAIN = ["init", "west", "coal"]


def _base_values() -> list:
    return [
        ["model", "flexTool", "social_discount_rate", b64(0.0)],
        ["timeset", "one_hour", "timeline", b64("y2020")],
        ["timeset", "one_hour", "timeset_duration", b64({"type": "map", "index_type": "str",
                                                         "data": [["t0001", 1.0]]}, "map")],
        ["solve", SOLVE, "period_timeset", b64_map({p: "one_hour" for p in PERIODS})],
        ["solve", SOLVE, "realized_periods", b64(PERIODS)],
        ["solve", SOLVE, "years_represented", b64_map({p: 5.0 for p in PERIODS})],
        ["node", "west", "inflow", b64(0.0)],
        ["node", "gas_market", "node_type", b64("commodity")],
        ["commodity", "coal", "price", b64(10.0)],
        ["commodity", "gas", "price", b64(50.0)],
    ]


def _case(case: str) -> tuple[list, list]:
    """``(entities, values)`` of case A / B / C."""
    efficiency = {"coal": b64_map({"p2025": 0.5}) if case == "B" else b64(1.0), "gas": b64(1.0)}
    if case == "C":
        efficiency["coal2"] = b64(0.8)
    entities = [["node", "town", None]]
    values = [["node", "town", "node_type", b64("balance")], ["node", "town", "inflow", b64(-100.0)],
              ["node", "town", "penalty_up", b64(1e4)]]
    for unit, eff in efficiency.items():
        entities += [["unit", unit, None], ["unit__inputNode", [unit, "gas_market" if unit == "gas" else "coal_market"], None],
                     ["unit__outputNode", [unit, "town"], None]]
        values += [["unit", unit, "existing", b64(100.0)], ["unit", unit, "efficiency", eff]]
    if case in ("A", "C"):
        values.append(["unit", "coal", "availability", b64_map({"p2020": 0.8})])
    # coal is a commodity of the fixture too: only the case's own units and town are named apart.
    return named_apart(f"_{case}", entities, values, names=("town", *efficiency))


def _mode_values(mode: str) -> list:
    if mode == "single":
        return []
    if mode == "rolling":
        return [["solve", SOLVE, "solve_mode", b64("rolling_window")],
                ["solve", SOLVE, "rolling_solve_horizon", b64(1.0)],
                ["solve", SOLVE, "rolling_solve_jump", b64(1.0)]]
    if mode == "nested":
        # A 2-D map keyed by the sub-solve: one sub-solve per period, each holding its own period only.
        per_sub = b64({"type": "map", "index_type": "str", "data": [
            [p, {"type": "map", "index_type": "str", "data": [[p, "yes"]]}] for p in PERIODS]}, "map")
        return [["solve", SOLVE, "invest_periods", per_sub],
                ["solve", SOLVE, "realized_invest_periods", per_sub],
                ["solve", SOLVE, "realized_periods", per_sub]]
    if mode == "stochastic":
        branch = {"type": "map", "index_type": "str", "data": [["b", {
            "type": "map", "index_type": "str", "data": [["t0001", {
                "type": "map", "index_type": "str", "data": [["no", 1.0]]}]]}]]}
        return [["solve", SOLVE, "stochastic_branches",
                 b64({"type": "map", "index_type": "str", "data": [["p2025", branch]]}, "map")],
                # The forecasts are solved: deterministic, the default since 4.7.0, would ignore them.
                ["solve", SOLVE, "dispatch_realization_method", b64("within_solve", "str")]]
    raise ValueError(mode)


def _steps(tmp_path_factory, mode: str) -> dict:
    mode_values = _mode_values(mode)
    replaced = {tuple(map(str, v[:3])) for v in mode_values}
    values = [v for v in _base_values() if tuple(map(str, v[:3])) not in replaced] + mode_values
    entities = [["timeset", "one_hour", None], ["commodity", "gas", None], ["node", "gas_market", None],
                ["commodity__node", ["gas", "gas_market"], None]]
    for case in COST:
        more = _case(case)
        entities, values = entities + more[0], values + more[1]
    url, scen = make_db(tmp_path_factory, alt=f"partial_{mode}", values=values, base_chain=CHAIN, entities=entities)
    return {k: s for k, s in run(tmp_path_factory, url, scen).items() if not is_realization(k)}


def _cells(step, field: str, unit: str) -> dict[str, float]:
    """``{d: value}`` of *field* for *unit* on the step's ``dt`` (one time step per period), as the LP uses it.

    ``p_process_availability`` is sparse (authored rows only): the LP reads it through
    ``_common._availability_factor``, which fills the schema default 1 for an entity or period without a row (and
    no availability Param at all is a factor of 1 everywhere).  ``p_slope`` is dense."""
    from flextool.engine.input._param_shapes import promote_param_to_dt
    from flextool.engine.model._common import _availability_factor

    fd = step.flex_data
    grid = utf8(fd.dt).select("d", "t").unique()
    if field == "p_process_availability":
        if fd.p_process_availability is None:
            return {d: 1.0 for d in grid["d"]}
        param = _availability_factor(fd, pl.DataFrame({"p": [unit]}))
    else:
        param = getattr(fd, field)
    f = promote_param_to_dt(param, fd.dt)
    f = utf8(f.collect() if isinstance(f, pl.LazyFrame) else f).filter(pl.col("p") == unit)
    f = f.join(grid, on=["d", "t"], how="inner")
    out: dict[str, float] = {}
    for d, v in f.select("d", pl.col("value").cast(pl.Float64)).iter_rows():
        assert out.get(d, v) == v, (field, unit, d)
        out[d] = round(v, 12)
    assert set(out) == set(grid["d"]), (field, unit, out)
    return out


#: (field, unit, {d: expected}) -- the period without a value takes the default 1.
PARAMS = [
    ("p_process_availability", "coal_A", {"p2020": 0.8, "p2025": 1.0}),
    ("p_slope", "coal_B", {"p2020": 1.0, "p2025": 2.0}),
    ("p_process_availability", "coal_C", {"p2020": 0.8, "p2025": 1.0}),
    ("p_process_availability", "coal2_C", {"p2020": 1.0, "p2025": 1.0}),
]


def _assert_cases(steps: dict, *, branch_period: str | None = None) -> None:
    """The steps hold both periods, each once.  Every step's cells of the parameters and the output of every unit are
    the oracle's for the periods of that step, and its objective is 43 800 times their cost over the three cases; a
    branch period has its anchor's values."""
    seen = []
    for name, step in steps.items():
        periods = {d: "p2025" if d == branch_period else d for d in sorted(set(utf8(step.flex_data.dt)["d"]))}
        for field, unit, expected in PARAMS:
            assert _cells(step, field, unit) == pytest.approx({d: expected[p] for d, p in periods.items()}, rel=1e-12), (name, field, unit)
        if branch_period:           # the label of the forecast has no operation of its own
            periods.pop("p2025", None)
        seen += periods.values()
        flows = utf8(step.solution.value("v_flow")).filter(pl.col("sink").str.starts_with("town_"))
        for unit, mw in FLOWS.items():
            of_unit = dict(flows.filter(pl.col("p") == unit).select("d", "value").iter_rows())
            assert {d: of_unit[d] * unitsize(step, unit) for d in periods} == pytest.approx(
                {d: mw[PERIODS.index(p)] for d, p in periods.items()}, abs=1e-6), (name, unit)
        assert step.solution.obj == pytest.approx(W_OP * sum(cost[p] for cost in COST.values() for p in periods.values()), rel=1e-9), name
    assert sorted(seen) == PERIODS, seen


def test_single_solve(tmp_path_factory) -> None:
    steps = _steps(tmp_path_factory, "single")
    assert list(steps) == [SOLVE]
    _assert_cases(steps)


def test_rolling(tmp_path_factory) -> None:
    """Rolls of one step (one per period): each roll's parameters are the single solve's for its (d, t), its
    objective is 43 800 * C_d."""
    steps = _steps(tmp_path_factory, "rolling")
    assert len(steps) == 2 and all("_roll_" in k for k in steps), list(steps)
    _assert_cases(steps)


def test_nested_sub_solves(tmp_path_factory) -> None:
    """One sub-solve per invest period; sub-solve objective = 43 800 * C_d."""
    steps = _steps(tmp_path_factory, "nested")
    assert list(steps) == [f"{SOLVE}_{p}" for p in PERIODS], list(steps)
    _assert_cases(steps)


def test_stochastic_branch_inherits_the_partial_value(tmp_path_factory) -> None:
    """One forecast b of p2025 (weight 1): operations of p2025 run on p2025_b, which takes p2025's value -- the
    default where the map names only p2020, the authored value where it names p2025.  Objective = single."""
    steps = _steps(tmp_path_factory, "stochastic")
    (step,) = steps.values()
    assert "p2025_b" in set(utf8(step.flex_data.dt)["d"])
    _assert_cases(steps, branch_period="p2025_b")
