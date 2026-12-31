"""DC power flow: a line without capacity is not part of the network.

Triangle A, B, C, equal reactances (0.1 p.u.): lines ac (A-C) and cb (C-B) of 100 MW, line ab (A-B).  Unit gA at A
costs 20 CUR/MWh, gB at B 50, both 300 MW; demand 180 MW at B.  P = the output of gA, all of it goes from A to B.

* ab without capacity: P goes A-C-B, at most 100 MW: gA 100, gB 80, 100 · 20 + 80 · 50 = 6000 CUR/h.  Before, the row of ab
  (flow 0 = susceptance · angle difference) gave A and B the same angle, so ac and cb had opposite angle differences and,
  without demand at C, no flow: gA 0, gB 180, 9000 CUR/h.
* ab with 100 MW: ab carries 2/3 P ≤ 100, so P = 150: gA 150, gB 30, 4500 CUR/h.

Node D (demand 5 MW, unit gD 100 MW at 90 CUR/MWh) hangs on B by the line bd alone.  Without capacity in bd, D is a network of
its own with its own reference angle, and gD serves it: 5 MW.  With bd, D is part of the network of A, B, C.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._unit_db import RunCache, b64, build, cstr_over, unitsize, utf8

pytestmark = pytest.mark.solver

_RUNS = RunCache()
_LINES = {"ac": ("A", "C"), "cb": ("C", "B"), "ab": ("A", "B"), "bd": ("B", "D")}
_UNITS = {"gA": ("A", 20.0), "gB": ("B", 50.0), "gD": ("D", 90.0)}


def _periods(values: dict) -> list:
    return b64({"index_type": "str", "index_name": "period", "data": [[k, v] for k, v in values.items()]}, "map")


def _names_of(values: list[str]) -> list:
    return b64({"value_type": "str", "data": values}, "array")


def _model(capacity: dict[str, object], *, far_node: bool = False, extra=()) -> tuple[list, list]:
    """*capacity*: ``existing`` of a line (no value: the parameter is not given); ac and cb have 100 MW."""
    capacity = {"ac": 100.0, "cb": 100.0, **capacity}
    lines = {name: ends for name, ends in _LINES.items() if far_node or name != "bd"}
    units = {name: at for name, at in _UNITS.items() if far_node or name != "gD"}
    nodes = ["A", "B", "C"] + (["D"] if far_node else [])
    entities: list = [["group", "net", None]]
    values: list = [["group", "net", "transfer_method", b64("dc_power_flow_n_0")],
                    ["node", "B", "inflow", b64(-180.0)]]
    for n in nodes:
        entities += [["node", n, None], ["group__node", ["net", n], None]]
        values += [["node", n, "node_type", b64("balance")], ["node", n, "penalty_up", b64(10000.0)],
                   ["node", n, "penalty_down", b64(10000.0)]]
    if far_node:
        values.append(["node", "D", "inflow", b64(-5.0)])
    for line, ends in lines.items():
        entities += [["connection", line, None], ["connection__node__node", [line, *ends], None]]
        values.append(["connection", line, "reactance", b64(0.1)])
        if line in capacity:
            existing = capacity[line]
            values.append(["connection", line, "existing",
                           _periods(existing) if isinstance(existing, dict) else b64(existing)])
    for unit, (node, cost) in units.items():
        entities += [["unit", unit, None], ["unit__outputNode", [unit, node], None]]
        values += [["unit", unit, "existing", b64(300.0)], ["unit", unit, "conversion_method", b64("none")],
                   ["unit__outputNode", [unit, node], "other_operational_cost", b64(cost)]]
    return entities, values + list(extra)


def _two_steps() -> list:
    return [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 2.0]]}, "map")]]


def _solve(tmp_path_factory, alt: str, model: tuple[list, list], extra=(), entities=()) -> dict:
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=model[0] + list(entities),
                                  values=model[1] + _two_steps() + list(extra))
    return steps


def _output(step, unit: str) -> dict[tuple[str, str], float]:
    size = unitsize(step, unit)
    rows = utf8(step.solution.value("v_flow")).filter(pl.col("p") == unit)
    return {(d, t): v * size for d, t, v in rows.select("d", "t", "value").iter_rows()}


def _assert_output(step, period: str, **expected: float) -> None:
    for unit, mw in expected.items():
        got = {t: v for (d, t), v in _output(step, unit).items() if d == period}
        assert got == {"t0001": pytest.approx(mw, abs=1e-6), "t0002": pytest.approx(mw, abs=1e-6)}, (unit, period)


@pytest.mark.parametrize("capacity", [{"ab": 0.0}, {}], ids=["zero", "no_value"])
def test_a_line_without_capacity_does_not_hold_the_angles_of_its_nodes(tmp_path_factory, capacity) -> None:
    [step] = _solve(tmp_path_factory, "dcu_none", _model(capacity)).values()
    _assert_output(step, "p2020", gA=100.0, gB=80.0)
    rows = cstr_over(build(step.flex_data), "dc_flow_eq")
    assert set(rows["p"].to_list()) == {"ac", "cb"}


def test_a_line_with_capacity_does(tmp_path_factory) -> None:
    [step] = _solve(tmp_path_factory, "dcu_built", _model({"ab": 100.0})).values()
    _assert_output(step, "p2020", gA=150.0, gB=30.0)


def _two_periods() -> list:
    return [["solve", "y2020_2day_dispatch", "period_timeset", _periods({"p2020": "2day", "p2025": "2day"})],
            ["solve", "y2020_2day_dispatch", "realized_periods", _names_of(["p2020", "p2025"])]]


def test_the_network_of_each_period_has_the_lines_of_that_period(tmp_path_factory) -> None:
    """ab and bd are there from p2025 on.  p2020: D is a network of its own, so two reference nodes (A and D: no node has a
    capacity, the first by name); p2025: one network, reference A."""
    later = {"p2020": 0.0, "p2025": 100.0}
    model = _model({"ab": later, "bd": later}, far_node=True)
    [step] = _solve(tmp_path_factory, "dcu_periods", model, extra=_two_periods()).values()
    _assert_output(step, "p2020", gA=100.0, gB=80.0, gD=5.0)
    # D's 5 MW comes over bd too: B imports for 185 MW.
    _assert_output(step, "p2025", gA=150.0, gB=35.0, gD=0.0)
    refs = utf8(step.flex_data.node_reference_angle).select("d", "n").sort("d", "n").rows()
    assert refs == [("p2020", "A"), ("p2020", "D"), ("p2025", "A")]


@pytest.mark.parametrize("method, before, after", [("dc_power_flow_n_0", 150.0, 150.0), ("dc_power_flow_n_1", 100.0, 100.0)],
                         ids=["n_0", "n_1"])
def test_a_line_kept_beyond_its_lifetime_stays_in_the_network(tmp_path_factory, method, before, after) -> None:
    """ab (100 MW, lifetime 5 years) ends its life at p2025; the solve can keep it for 10 more years at almost no cost, and does: P =
    150 in both periods (100 with N-1: ab, or ac and cb, must carry all of P)."""
    ents, vals = _model({"ab": 100.0}, extra=[
        ["connection", "ab", "lifetime_method", b64("reinvest_choice")], ["connection", "ab", "lifetime_technical", b64(5.0)],
        ["connection", "ab", "life_extension_cost", b64(0.01)], ["connection", "ab", "life_extension_years", b64(10.0)],
        ["solve", "y2020_2day_dispatch", "years_represented", _periods({"p2020": 5.0, "p2025": 5.0})],
        ["solve", "y2020_2day_dispatch", "invest_periods", _names_of(["p2020", "p2025"])],
        ["solve", "y2020_2day_dispatch", "realized_invest_periods", _names_of(["p2020", "p2025"])]])
    vals = [v if v[2] != "transfer_method" else [*v[:3], b64(method)] for v in vals]
    [step] = _solve(tmp_path_factory, "dcu_extend", (ents, vals), extra=_two_periods()).values()
    _assert_output(step, "p2020", gA=before, gB=180.0 - before)
    _assert_output(step, "p2025", gA=after, gB=180.0 - after)


@pytest.mark.parametrize("invest_cost, expected", [(1.0e6, {"gA": 100.0, "gB": 80.0}), (1.0, {"gA": 150.0, "gB": 30.0})],
                         ids=["not_built", "built"])
def test_a_dispatch_solve_after_the_investment_solve(tmp_path_factory, invest_cost, expected) -> None:
    """The solve ``inv`` can invest in ab (at most 100 MW), ``disp`` dispatches the same period.  At 1e6 CUR/kW the line costs far
    more than the 9000 CUR/h it can save (1e11 CUR against 0.08e9 a year), at 1 CUR/kW it is built."""
    investable = [["connection", "ab", "invest_method", b64("invest_total")],
                  ["connection", "ab", "invest_max_total", b64(100.0)],
                  ["connection", "ab", "invest_cost", b64(invest_cost)],
                  ["connection", "ab", "lifetime_technical", b64(20.0)],
                  ["model", "flexTool", "solves", _names_of(["inv", "disp"])]]
    for solve in ("inv", "disp"):
        investable += [["solve", solve, "period_timeset", _periods({"p2020": "2day"})],
                       ["solve", solve, "solve_mode", b64("single_solve")]]
    investable += [["solve", "inv", "invest_periods", _names_of(["p2020"])],
                   ["solve", "inv", "realized_invest_periods", _names_of(["p2020"])],
                   ["solve", "disp", "realized_periods", _names_of(["p2020"])]]
    steps = _solve(tmp_path_factory, f"dcu_chain_{invest_cost:g}", _model({"ab": 0.0}), extra=investable,
                   entities=[["solve", "inv", None], ["solve", "disp", None]])
    assert list(steps) == ["inv", "disp"]
    _assert_output(steps["disp"], "p2020", **expected)
