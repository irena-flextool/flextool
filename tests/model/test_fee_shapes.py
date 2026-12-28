"""The shapes of a compliance fee (priced limits): a constant, a period map, a time map, a ladder of one tier and a ladder
per period, on every kind of limit that takes one.

One model has a limit of each kind (:data:`FEES`): a user constraint, a flow group's instant and cumulative minimum, both
sides of a profile and an annual CO2 cap.  What a fee costs is the objective coefficient of its deviation variable; the
fee on curtailment has no variable (it lowers the cost of the flow below that of a twin without a fee).  The model with
constant fees of 20 CUR is the reference.  A run gives each fee one shape (a parameter with one shape in the whole model)
whose cells are 20 times a factor of their period or step: every coefficient must be the reference's times that factor,
and every row the same.  So a map read as one of its values fails.  The runs turn the shapes round over the fees, in a
single solve, in rolls across a change of period, and with forecasts, whose branch periods take the anchor's fee.

What a fee of 20 costs and does is derived by hand in the module of each kind: ``test_user_constraint_fees.py``,
``test_flowgroup_fees.py``, ``test_profile_fees.py``, ``test_co2_cap_fees.py``.
"""
from __future__ import annotations

import pytest

from tests.db_utils import FIXTURES, b64_map, scenario_chain
from tests.engine._lp_rows import lp_by_name, step_of
from tests.engine._unit_db import RunCache, b64, utf8
from tests.model._weekly_rolling import BRANCH_PERIODS, PERIOD

pytestmark = pytest.mark.solver

_RUNS = RunCache()
STOCHASTICS_JSON = FIXTURES / "stochastics.json"
SOLVE = "y2020_2day_dispatch"
T48 = [f"t{i:04d}" for i in range(1, 49)]
TWO_PERIODS = ["p2020", "p2025"]
#: The dispatch solve on 12 h of two periods; in windows of 12 h with a jump of 8 h, the second reaches over the change.
SHORT = [["timeset", "2day", "timeset_duration", b64_map({"t0001": 12.0}, None)],
         ["solve", SOLVE, "period_timeset", b64_map({d: "2day" for d in TWO_PERIODS})],
         ["solve", SOLVE, "realized_periods", b64(TWO_PERIODS)],
         ["solve", SOLVE, "years_represented", b64_map({d: 5.0 for d in TWO_PERIODS})]]
ROLLS = [["solve", SOLVE, "solve_mode", b64("rolling_window")], ["solve", SOLVE, "rolling_solve_horizon", b64(12.0)],
         ["solve", SOLVE, "rolling_solve_jump", b64(8.0)]]
_TESTS = (dict(base_chain=["init", "west", "coal", "wind"]), "west", "wind_profile", TWO_PERIODS)
#: vehicle -> (options of the run, electricity node, wind's profile, periods of a map, values of the solve, solves)
VEHICLES = {
    "single": (*_TESTS, SHORT, 1), "rolling": (*_TESTS, SHORT + ROLLS, 3),
    "stochastic": (dict(base_chain=scenario_chain(STOCHASTICS_JSON, "2_day_stochastic_dispatch"),
                        fixture_json=STOCHASTICS_JSON), "demand_node", "wind", [PERIOD], [], 1),
}

#: fee -> the columns that pay it: the start of their names.  The last is the flow of wind_plant.
FEES = {"constraint": "vq_constraint_below[floor,", "instant": "vq_instant_flow_below[fg_i,",
        "cumulative": "vq_cumulative_flow_below[fg_c,", "co2": "vq_co2_max_annual[co2_g,",
        "cap": "vq_profile_flow_above[wind_cap,", "curtailment": "v_flow[wind_plant,"}
#: The limits over a period: one deviation in each, and a fee without a time map.
PER_PERIOD = ("cumulative", "co2")
FEE = 20.0


def _factor(shape: str, periods: list[str], d: str, t: str) -> float:
    if shape.startswith("period"):
        return 1.0 + (periods.index(d) + 1) / 4.0
    return 1.0 + T48.index(t) / 100.0 if shape == "time" else 1.0


def _fee(shape: str, periods: list[str]) -> list:
    def tier(price: float) -> dict:
        return {"type": "map", "index_type": "str", "index_name": "tier", "data": [
            ["1", {"type": "map", "index_type": "str", "data": [["price", price]]}]]}

    if shape == "constant":
        return b64(FEE)
    if shape == "time":
        return b64_map({t: FEE * _factor(shape, periods, periods[0], t) for t in T48}, "time")
    if shape == "ladder":
        return b64({k: v for k, v in tier(FEE).items() if k != "type"}, "map")
    cells = {d: FEE * _factor(shape, periods, d, T48[0]) for d in periods}
    if shape == "period":
        return b64_map(cells)
    return b64({"index_type": "str", "index_name": "period", "data": [[d, tier(v)] for d, v in cells.items()]}, "map")


def _run(tmp_path_factory, veh: str, name: str, shapes: dict[str, str]) -> dict:
    options, node, profile, periods, solve, n_solves = VEHICLES[veh]
    winds = ["wind_twin", "wind_cap"]
    links = {unit: [unit, node, profile] for unit in ("wind_plant", *winds)}
    entities = [["constraint", "floor", None], ["group", "co2_g", None], ["group__node", ["co2_g", "coal_market"], None],
                *(row for fg in ("fg_i", "fg_c") for row in (
                    ["flowGroup", fg, None], ["flowGroup__unit__node", [fg, "coal_plant", node], None])),
                *(row for unit in winds for row in (["unit", unit, None], ["unit__outputNode", [unit, node], None],
                                                    ["unit__node__profile", links[unit], None]))]
    owner = {"constraint": ["constraint", "floor", "fee_below"],
             "instant": ["flowGroup", "fg_i", "fee_below_min_instant_flow"],
             "cumulative": ["flowGroup", "fg_c", "fee_below_min_cumulative_flow"],
             "co2": ["group", "co2_g", "fee_above_co2_max_annual"],
             "cap": ["unit__node__profile", links["wind_cap"], "fee_above"],
             "curtailment": ["unit__node__profile", links["wind_plant"], "fee_below"]}
    values = [*solve, ["constraint", "floor", "sense", b64("greater_than")], ["constraint", "floor", "constant", b64(150.0)],
              ["unit__outputNode", ["coal_plant", node], "constraint_flow_coeff", b64_map({"floor": 1.0}, "constraint")],
              ["flowGroup", "fg_i", "min_instant_flow", b64(150.0)], ["flowGroup", "fg_c", "min_cumulative_flow", b64(150.0)],
              ["group", "co2_g", "co2_method", b64("annual")], ["group", "co2_g", "co2_max_annual", b64(1000.0)],
              ["commodity", "coal", "co2_content", b64(0.3)],
              *(["unit", unit, "existing", b64(100.0)] for unit in ("wind_plant", *winds)),
              *(["unit", unit, "conversion_method", b64("none")] for unit in ("wind_plant", *winds)),
              *(["unit__node__profile", link, "profile_method", b64("upper_limit")] for link in links.values()),
              *([*owner[fee], _fee(shape, periods)] for fee, shape in shapes.items())]
    steps, _, _ = _RUNS.get(tmp_path_factory, alt=f"fees_{veh}_{name}", values=values, entities=entities, **options)
    assert len(steps) == n_solves, list(steps)
    return steps


def _costs(cols: dict, fee: str) -> dict[tuple[str, str | None], float]:
    """``{(period, step or None): what the fee adds to the objective coefficient}`` of the columns that pay it."""
    out = {}
    for col, (_lower, _upper, cost) in cols.items():
        if not col.startswith(FEES[fee]):
            continue
        index = col[col.index("[") + 1:-1].split(",")
        cell = (index[-1], None) if fee in PER_PERIOD else step_of(col)
        if fee == "curtailment":
            out[cell] = cost - cols[col.replace("wind_plant", "wind_twin")][2]
        else:
            assert index[-2 if fee in PER_PERIOD else -3] == "1", col       # the one tier
            out[cell] = cost
    return out


REFERENCE = dict.fromkeys(FEES, "constant")
_FIRST = {"constraint": "period", "instant": "time", "cumulative": "period", "co2": "period_ladder", "cap": "period",
          "curtailment": "time"}
_SECOND = {"constraint": "time", "instant": "period", "cumulative": "ladder", "co2": "period", "cap": "time",
           "curtailment": "period"}
#: (vehicle, name) -> the shape of each fee.
SHAPES = {
    **{(veh, name): shapes for veh in VEHICLES for name, shapes in (("first", _FIRST), ("second", _SECOND))},
    # a profile's ladder per period in branch periods; its period map there: cap in ``first``
    ("stochastic", "second"): {**_SECOND, "curtailment": "period_ladder"},
    ("single", "third"): {"constraint": "ladder", "instant": "period_ladder", "cumulative": "period_ladder",
                          "co2": "ladder", "cap": "period_ladder", "curtailment": "ladder"},
    ("single", "fourth"): {"constraint": "period_ladder", "instant": "ladder", "cumulative": "period", "co2": "period",
                           "cap": "ladder", "curtailment": "period_ladder"},
}


@pytest.mark.parametrize("veh, name", list(SHAPES))
def test_each_cell_of_a_fee_is_charged(tmp_path_factory, veh, name) -> None:
    shapes, periods = SHAPES[veh, name], VEHICLES[veh][3]
    steps, reference = (_run(tmp_path_factory, veh, *run) for run in ((name, shapes), ("constant", REFERENCE)))
    assert list(steps) == list(reference)
    seen = set()
    for solve, step in steps.items():
        rows, cols = lp_by_name(step.flex_data)
        ref_rows, ref_cols = lp_by_name(reference[solve].flex_data)
        assert rows == ref_rows and cols.keys() == ref_cols.keys(), solve
        cells = set(utf8(step.flex_data.dt).select("d", "t").iter_rows())
        seen |= {d for d, _t in cells}
        for fee, shape in shapes.items():
            costs, base = _costs(cols, fee), _costs(ref_cols, fee)
            assert costs.keys() == base.keys() == (
                {(d, None) for d, _t in cells} if fee in PER_PERIOD else cells), (solve, fee)
            for (d, t), cost in costs.items():
                expected = base[d, t] * _factor(shape, periods, d.split("_")[0], t)
                assert expected != 0.0 and cost == pytest.approx(expected, rel=1e-9), (solve, fee, d, t)
    assert seen == set(BRANCH_PERIODS if veh == "stochastic" else periods)


def test_a_branch_pays_the_fee_with_its_probability(tmp_path_factory) -> None:
    """By hand, for one MW below the limit throughout: the 48 h stand for a year, so 20 CUR/MWh are 20 · 8760 CUR and in
    each of the four forecasts of weight 0.25 a quarter, 43 800; a step is one 48th of it, 912.5."""
    (step,) = _run(tmp_path_factory, "stochastic", "constant", REFERENCE).values()
    cols = lp_by_name(step.flex_data)[1]
    assert _costs(cols, "cumulative") == {(d, None): pytest.approx(43_800.0, rel=1e-9) for d in BRANCH_PERIODS}
    for fee in ("constraint", "instant"):
        costs = _costs(cols, fee)
        assert costs == {(d, t): pytest.approx(912.5, rel=1e-9) for d, t in costs}, fee
        assert {d for d, _t in costs} == set(BRANCH_PERIODS), fee
