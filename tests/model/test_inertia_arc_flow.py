"""The inertia limit counts ``inertia_constant`` times the flow of the arc that has it, for a unit without online variables.

A unit with one input and one output has one flow in the model, its output (MW); its input is that flow / efficiency.  The
constant of ``unit__inputNode`` belongs to the input (``docs/reference/units.md``).

One model, 4 steps of 1 h: each unit has nodes and an inertia group of its own, and a demand at its output that fixes its
flows (a surplus costs 10 000 CUR/MWh, a shortfall of inertia 1 CUR/MWs).  So the shortfall is the limit less the inertia,
by hand.  L: the limit, H: the constant, in parentheses the inertia with the output flow in place of the input:

    pump       10 MW out, efficiency 0.5: 20 MW in, H 1                       20 MWs (10)       L 25     5 MWs short
    heat_pump  10 MW out, efficiency 4: 2.5 MW in, H 2                        5 MWs (20)        L 25     20
    coeff      10 MW out, efficiency 0.5, input coefficient 0.5: 40 MW in, H 1   40 MWs (10)    L 50     10
    both       10 MW out with H 5, efficiency 0.5: 20 MW in with H 3          50 + 60 (80)      L 130    20
    varying    10 MW out, efficiency 0.5 / 1 / 0.5 / 1, coarse steps of 2 h, H 1    mean of 20 and 10 MW: 15 MWs (10)
                                                                              L 25     10

and those that were right before:

    out        10 MW out with H 5, efficiency 0.5                             50 MWs            L 60     10
    online     linear start-ups, 40 MW online (cheaper than a shortfall), H 2 on the input: unit size, not input
                                                                              80 MWs            L 100    20
    two_in     10 MW out, efficiency 0.5: 20 MW in, 3/4 with H 2 and 1/4 with H 4    30 + 20 MWs   L 60     10
    two_out    10 and 6 MW out, efficiency 0.5: 32 MW in, H 1                 32 MWs            L 40     8
"""
from __future__ import annotations

import pytest

from tests.db_utils import b64_map
from tests.engine._lp_rows import assert_same_part, lp_by_name
from tests.engine._unit_db import RunCache, b64, utf8

pytestmark = pytest.mark.solver

SOLVE = "y2020_2day_dispatch"
STEPS = [f"t{i:04d}" for i in range(1, 5)]
_RUNS = RunCache()

#: unit -> (efficiency, {input: (H, other parameters)}, {output: (demand in MW, H)}, limit)
UNITS = {
    "pump": (0.5, {"in": (1.0, {})}, {"out": (10.0, 0.0)}, 25.0),
    "heat_pump": (4.0, {"in": (2.0, {})}, {"out": (10.0, 0.0)}, 25.0),
    "coeff": (0.5, {"in": (1.0, {"conversion_flow_coeff": 0.5})}, {"out": (10.0, 0.0)}, 50.0),
    "both": (0.5, {"in": (3.0, {})}, {"out": (10.0, 5.0)}, 130.0),
    "varying": ([0.5, 1.0, 0.5, 1.0], {"in": (1.0, {})}, {"out": (10.0, 0.0)}, 25.0),
    "out": (0.5, {"in": (0.0, {})}, {"out": (10.0, 5.0)}, 60.0),
    "online": (0.5, {"in": (2.0, {})}, {"out": (10.0, 0.0)}, 100.0),
    "two_in": (0.5, {"in": (2.0, {"input_share_min": 0.75}), "in2": (4.0, {"input_share_min": 0.25})}, {"out": (10.0, 0.0)}, 60.0),
    "two_out": (0.5, {"in": (1.0, {})}, {"out": (10.0, 0.0), "out2": (6.0, 0.0)}, 40.0),
}
SHORT = {"pump": 5.0, "heat_pump": 20.0, "coeff": 10.0, "both": 20.0, "varying": 10.0, "out": 10.0, "online": 20.0, "two_in": 10.0,
         "two_out": 8.0}
ROLLS = [["solve", SOLVE, "solve_mode", b64("rolling_window")], ["solve", SOLVE, "rolling_solve_horizon", b64(2.0)],
         ["solve", SOLVE, "rolling_solve_jump", b64(2.0)]]


def _model(units: dict) -> tuple[list, list]:
    ents: list = []
    vals = [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 4.0]]}, "map")]]
    for u, (efficiency, inputs, outputs, limit) in units.items():
        eff = b64(efficiency) if isinstance(efficiency, float) else b64_map(dict(zip(STEPS, efficiency)), "time")
        ents += [["unit", u, None], ["group", f"g_{u}", None]]
        vals += [["unit", u, "existing", b64(40.0)], ["unit", u, "efficiency", eff], ["group", f"g_{u}", "has_inertia", b64("yes")],
                 ["group", f"g_{u}", "inertia_limit", b64(limit)], ["group", f"g_{u}", "penalty_inertia", b64(1.0)]]
        for side, cls in ((inputs, "unit__inputNode"), (outputs, "unit__outputNode")):
            for end, (first, second) in side.items():
                node = f"{end}_{u}"
                ents += [["node", node, None], ["group__node", [f"g_{u}", node], None], [cls, [u, node], None]]
                if cls == "unit__inputNode":
                    constant, more = first, second
                    vals.append(["node", node, "node_type", b64("commodity")])
                    vals += [[cls, [u, node], name, b64(value)] for name, value in more.items()]
                else:
                    constant = second
                    vals += [["node", node, "node_type", b64("balance")], ["node", node, "inflow", b64(-first)],
                             ["node", node, "penalty_up", b64(10_000.0)], ["node", node, "penalty_down", b64(10_000.0)]]
                if constant:
                    vals.append([cls, [u, node], "inertia_constant", b64(constant)])
    if "online" in units:
        vals.append(["unit", "online", "startup_method", b64("linear")])
    if "varying" in units:
        vals.append(["group", "g_varying", "new_stepduration", b64(2.0)])
    return ents, vals


@pytest.mark.parametrize("solve", [[], ROLLS], ids=["single", "rolling"])
def test_the_shortfall_is_the_limit_less_the_inertia_of_each_arc_s_flow(tmp_path_factory, solve) -> None:
    ents, vals = _model(UNITS)
    steps = _RUNS.get(tmp_path_factory, alt=f"arc_{len(solve)}", values=vals + solve, base_chain=["init"], entities=ents)[0]
    assert len(steps) == (2 if solve else 1)
    for step in steps.values():
        short: dict[str, list[float]] = {}
        for g, value in utf8(step.solution.value("vq_inertia")).select("g", "value").iter_rows():
            short.setdefault(g.removeprefix("g_"), []).append(value * UNITS[g.removeprefix("g_")][3])
        hours = 2 if solve else 4
        assert {u: len(v) for u, v in short.items()} == {u: hours // 2 if u == "varying" else hours for u in UNITS}
        assert short == {u: pytest.approx([SHORT[u]] * len(v), rel=1e-6) for u, v in short.items()}
        # 1 CUR/MWs and hour; the 4 h of the model stand for a year.
        assert step.obj == pytest.approx(sum(SHORT.values()) * hours * 8760 / 4, rel=1e-6)


def test_a_time_map_of_the_efficiency_gives_the_rows_of_the_constant(tmp_path_factory) -> None:
    """Two pumps side by side, the efficiency 0.5 as a constant and as a time map: the same rows, 40 MW x 1 s / 0.5 = 80 MWs
    per unit of flow."""
    case = UNITS["pump"]
    ents, vals = _model({"pump_c": case, "pump_m": ([0.5] * 4, *case[1:])})
    (step,) = _RUNS.get(tmp_path_factory, alt="arc_map", values=vals, base_chain=["init"], entities=ents)[0].values()
    assert_same_part(step, "_c", "_m")
    _lo, _hi, terms = lp_by_name(step)[0]["inertia_constraint[g_pump_c,p2020,t0001]"]
    assert terms["v_flow[pump_c,in_pump_c,out_pump_c,p2020,t0001]"] == pytest.approx(80.0, rel=1e-12)
