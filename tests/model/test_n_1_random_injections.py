"""N-1 security with outages of units and links, against an independent optimisation with a power flow of its own after each outage.

FlexTool writes the flows after the outage of a unit with fixed factors on what the providers of the reserve deploy
(``engine/model/_n_1_injection.py``).  Here the same problem is one linear program per network and step without any factor: the angles and flows of
the network as it is, after every outage of a line, and after every outage of a unit or a link that leaves the network, where each
provider deploys any part of its reserve and the sum is exactly what is replaced.  Both give the least cost of the dispatch, the shortfalls and the overloads.

The networks are those of ``test_n_1_random_networks`` (lines of one or two circuits, some out of service in a step, so that a network can fall
into parts).  In each: every node's own unit holds upward and downward reserve; two of them can fail (one of them has two units, of which one
fails); a link brings power from a node X outside and another takes power to a node Y; a link inside the network holds
upward reserve at one end, which replaces nothing unless its other end is in another part of the network."""
from __future__ import annotations

import random

import highspy
import polars as pl
import pytest

from flextool.engine.model._n_1_flows import Steps
from flextool.engine.output._n_1_report import line_report
from flextool.engine.output._reserve_report import reserve_requirement_report
from tests._random_seeds import USUAL, of_series, random_models
from tests.engine._unit_db import RunCache, b64, unitsize, utf8
from tests.model._n_1_db import ROLLING, SOLVE
from tests.model.test_n_1_random_networks import LAST_RESORT, METHODS, PENALTY, STEPS, _database, _joined, _network, _outages

pytestmark = pytest.mark.solver

_RUNS = RunCache()
#: 371: the link inside joins two parts of the network in one step and two nodes of one part in the other.
SEEDS = (*range(50, 58), 371)
SHORT = 70.0
UNIT, LINK, GROUP = "reserve__upDown__unit__node", "reserve__upDown__connection__node", "reserve__upDown__group"


def _with_reserves(seed: int, **kwargs) -> dict:
    net, rng = _network(seed, **kwargs), random.Random(seed + 1000)
    nodes = net["nodes"]
    failing = rng.sample(nodes, 2)
    inside = rng.sample(nodes, 2)
    return net | {
        "name": f"s{seed}",
        "share": {n: {ud: round(rng.uniform(0.2, 1.0), 2) for ud in ("up", "down")} for n in nodes},
        "reliability": {n: round(rng.uniform(0.7, 1.0), 2) for n in nodes},
        "ratio": {failing[0]: 1.0, failing[1]: 1.2}, "units": {failing[0]: 1, failing[1]: 2},
        "in": {"node": rng.choice(nodes), "mw": round(rng.uniform(40.0, 120.0), 1), "cost": round(rng.uniform(1.0, 30.0), 2)},
        "out": {"node": rng.choice(nodes), "mw": round(rng.uniform(40.0, 120.0), 1), "cost": round(rng.uniform(60.0, 200.0), 2), "demand": round(rng.uniform(30.0, 110.0), 1)},
        "hv": {"ends": inside, "mw": round(rng.uniform(20.0, 80.0), 1)}}


def _reserve_rows(net: dict) -> tuple[list, list]:
    s, group = net["name"], f"{net['name']}area"
    ents: list = [["group", group, None]] + [["group__node", [group, n], None] for n in net["nodes"]]
    vals: list = []

    def add(cls: str, name, **values) -> None:
        ents.append([cls, name, None])
        vals.extend([cls, name, k, b64(v)] for k, v in values.items())

    for ud in ("up", "down"):
        add(GROUP, ["fast", ud, group], reserve_method="large_failure_only", penalty_reserve=SHORT)
    for n in net["nodes"]:
        for ud in ("up", "down"):
            add(UNIT, ["fast", ud, f"{n}u", n], max_share=net["share"][n][ud], reliability=net["reliability"][n],
                **({"large_failure_ratio": net["ratio"][n]} if ud == "up" and n in net["ratio"] else {}))
        if net["units"].get(n, 1) > 1:
            vals += [["unit", f"{n}u", "virtual_unitsize", b64(net["size"][n] / net["units"][n])], ["unit", f"{n}u", "existing", b64(float(net["units"][n]))],
                     ["unit", f"{n}u", "large_failure_method", b64("equal_subunit_share")]]
    for side, ud in (("in", "up"), ("out", "down")):
        outside, link = f"{s}{side}node", f"{s}{side}"
        add("node", outside, node_type="balance", penalty_up=1e5, penalty_down=1e5)
        add("unit", f"{outside}u", existing=1000.0, conversion_method="none")
        add("unit__outputNode", [f"{outside}u", outside], other_operational_cost=net[side]["cost"])
        add("connection", link, existing=net[side]["mw"], is_DC="yes")
        add("connection__node__node", [link, *((outside, net[side]["node"]) if side == "in" else (net[side]["node"], outside))])
        add(LINK, ["fast", ud, link, net[side]["node"]], max_share=0.0, large_failure_ratio=1.0)
    vals.append(["node", f"{s}outnode", "inflow", b64(-net["out"]["demand"])])
    add("connection", f"{s}hv", existing=net["hv"]["mw"], is_DC="yes")
    add("connection__node__node", [f"{s}hv", *net["hv"]["ends"]])
    add(LINK, ["fast", "up", f"{s}hv", net["hv"]["ends"][0]], max_share=1.0)
    return ents, vals


def _model(networks: list[dict], method: str) -> tuple[list, list]:
    ents, vals = _database(networks, method)
    ents.append(["reserve", "fast", None])
    for net in networks:
        more = _reserve_rows(net)
        given = {(v[0], str(v[1]), v[2]) for v in more[1]}
        ents, vals = ents + more[0], [v for v in vals if (v[0], str(v[1]), v[2]) not in given] + more[1]
    return ents, vals


def _least_cost(net: dict, step: str) -> tuple[float, float, float]:
    """The least cost of the network in the step, CUR/h, its shortfalls and its overloads, MW."""
    lines = {name: line for name, line in net["lines"].items() if line["available"][step] > 0.0}
    of_lines, _split = _outages(lines, step)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    inf = highspy.kHighsInf

    def column(cost: float, low: float, high: float) -> int:
        h.addCol(cost, low, high, 0, [], [])
        return h.getNumCol() - 1

    def row(low: float, high: float, terms: dict[int, float]) -> None:
        h.addRow(low, high, len(terms), list(terms), list(terms.values()))

    size, share = net["size"], net["share"]
    unit = {n: column(net["cost"][n], 0.0, size[n]) for n in net["nodes"]}
    last = {n: column(LAST_RESORT, 0.0, 2000.0) for n in net["nodes"]}
    into, away = column(net["in"]["cost"], 0.0, net["in"]["mw"]), column(0.0, 0.0, net["out"]["mw"])
    back = column(0.0, 0.0, net["out"]["mw"])       # the unit at Y can send power into the network as well
    row(net["out"]["demand"], net["out"]["demand"], {away: 1.0, back: -1.0, column(net["out"]["cost"], 0.0, 1000.0): 1.0})
    hv = column(0.0, -net["hv"]["mw"], net["hv"]["mw"])       # from its first end to the second
    held = {(n, ud): column(0.0, 0.0, share[n][ud] * size[n]) for n in net["nodes"] for ud in ("up", "down")}
    for n in net["nodes"]:
        row(-inf, size[n], {unit[n]: 1.0, held[n, "up"]: 1.0})
        row(-inf, 0.0, {held[n, "down"]: 1.0, unit[n]: -1.0})
    first, second = net["hv"]["ends"]
    hv_held = column(0.0, 0.0, net["hv"]["mw"])
    row(-inf, net["hv"]["mw"], {hv_held: 1.0, hv: -1.0})
    apart = not _joined(first, second, [line["ends"] for line in lines.values()])
    short = {ud: column(SHORT, 0.0, inf) for ud in ("up", "down")}
    overload = {(name, sign): column(PENALTY, 0.0, inf) for name in lines for sign in (1.0, -1.0)}

    def network(failing: "str | None", lost_share: float, limited: float, change: dict[str, dict[int, float]]) -> None:
        """A power flow of its own: *change*, what is injected beside the dispatch; limits × the ratio, with overload, unless *limited* is 1."""
        angle = {n: column(0.0, -inf, inf) for n in net["nodes"]}
        flow = {}
        for name, line in lines.items():
            left = 1.0 - lost_share if name == failing else 1.0
            capacity = left * line["mw"] * line["circuits"] * line["available"][step]
            flow[name] = column(0.0, -inf, inf)
            susceptance = left * 100.0 / line["x"]
            row(0.0, 0.0, {flow[name]: 1.0, angle[line["ends"][0]]: -susceptance, angle[line["ends"][1]]: susceptance})
            if limited:
                row(-capacity, capacity, {flow[name]: 1.0})
            elif left > 0.0:
                for sign in (1.0, -1.0):
                    row(-inf, capacity * line["ratio"], {flow[name]: sign, overload[name, sign]: -1.0})
        for n in net["nodes"]:
            terms = {unit[n]: 1.0, last[n]: 1.0, **change.get(n, {})}
            for value, node, sign in ((into, net["in"]["node"], 1.0), (away, net["out"]["node"], -1.0),
                                      (back, net["out"]["node"], 1.0), (hv, first, -1.0), (hv, second, 1.0)):
                if node == n:
                    terms[value] = terms.get(value, 0.0) + sign
            for name, line in lines.items():
                if n in line["ends"]:
                    terms[flow[name]] = -1.0 if line["ends"][0] == n else 1.0
            row(net["demand"][n][step], net["demand"][n][step], terms)

    network(None, 0.0, 1.0, {})
    for failing, lost_share in of_lines:
        network(failing, lost_share, 0.0, {})
    losses = [(n, "up", unit[n], net["ratio"][n], net["units"][n], n) for n in net["ratio"]]
    losses += [(net["in"]["node"], "up", into, 1.0, 1, None), (net["out"]["node"], "down", away, 1.0, 1, None)]
    for node, ud, flow, ratio, units, own in losses:
        sign = 1.0 if ud == "up" else -1.0
        change: dict[str, dict[int, float]] = {}
        total: dict[int, float] = {}
        for n in net["nodes"]:
            deployed = column(0.0, 0.0, inf)
            left = 1.0 - 1.0 / units if n == own else 1.0       # what fails takes its part of the reserve with it
            row(-inf, 0.0, {deployed: 1.0, held[n, ud]: -left * net["reliability"][n]})
            change.setdefault(n, {})[deployed] = sign
            total[deployed] = 1.0
        if ud == "up" and apart:
            deployed = column(0.0, 0.0, inf)
            row(-inf, 0.0, {deployed: 1.0, hv_held: -1.0})
            change[first][deployed] = sign
            total[deployed] = 1.0
        replaced = column(0.0, 0.0, inf)
        row(0.0, 0.0, {**total, replaced: -1.0})
        row(0.0, inf, {replaced: 1.0, flow: -ratio / units, short[ud]: 1.0})
        row(-inf, 0.0, {replaced: 1.0, flow: -ratio / units})      # no more than what is lost
        change.setdefault(node, {})[replaced] = -sign
        network(None, 0.0, 0.0, change)
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    x = h.getSolution().col_value
    return h.getInfo().objective_function_value, sum(x[c] for c in short.values()), sum(x[c] for c in overload.values())


@random_models
@METHODS
def test_the_cost_is_that_of_a_power_flow_per_outage(tmp_path_factory, method, series) -> None:
    networks = [_with_reserves(seed) for seed in of_series(SEEDS, series)]
    ents, vals = _model(networks, method)
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=f"n1_injections_{method[:3]}", base_chain=["init"], entities=ents, values=vals)
    [step] = steps.values()
    assert (step.flex_data.n_1_rows is None) == (method == "all_constraints")
    generation = {(p, t): v * unitsize(step, p) for p, t, v in utf8(step.solution.value("v_flow")).filter(pl.col("p").str.ends_with("u")
                  | pl.col("p").str.ends_with("x")).select("p", "t", "value").iter_rows()}
    summary, _provider, violations = reserve_requirement_report(step.flex_data, step.solution)
    assert violations.height == 0, violations
    short = {key: v for *key, v in summary.group_by("node_group", "time").agg(pl.col("shortfall").sum()).iter_rows() for key in [tuple(key)]}
    sides = [{(p, t): v for p, t, v in utf8(step.solution.value(f"vq_n_1_overload_{side}")).select("p", "t", "value").iter_rows()}
             for side in ("forward", "back")]
    overload = {key: sum(side.get(key, 0.0) for side in sides) for key in set().union(*sides)}
    # The report reads the flows after every outage from the solution, also those whose rows the solve left out.
    report = line_report(step.flex_data, step.solution, Steps(step.flex_data, None))
    assert {(p, t): v for p, t, v in report.select("connection", "time", "overload").iter_rows() if v > 1e-4} == {
        key: pytest.approx(max(side.get(key, 0.0) for side in sides), abs=1e-4) for key, v in overload.items() if v > 1e-4}
    assert series != USUAL or {"unit", "line"} <= set(report["overload_outage_kind"].drop_nulls().to_list())
    assert series != USUAL or {"unit", "link", "line"} <= set(report["outage_kind"].to_list())
    shorts = overloads = 0
    for net in networks:
        for t in STEPS:
            expected, missing, over = _least_cost(net, t)
            cost = PENALTY * sum(overload.get((p, t), 0.0) for p in net["lines"]) + SHORT * short[f"{net['name']}area", t]
            cost += sum(generation[f"{n}u", t] * net["cost"][n] + generation[f"{n}x", t] * LAST_RESORT for n in net["nodes"])
            cost += sum(generation[f"{net['name']}{side}nodeu", t] * net[side]["cost"] for side in ("in", "out"))
            assert cost == pytest.approx(expected, rel=1e-6), (net["name"], t)
            shorts, overloads = shorts + (missing > 1e-6), overloads + (over > 1e-6)
    assert series != USUAL or 0 < shorts < 2 * len(networks) and 0 < overloads < 2 * len(networks), (shorts, overloads)


@random_models
@pytest.mark.parametrize("kind", ["coarse", "rolls", "integers"])
def test_repeated_solves_cost_what_one_solve_costs(tmp_path_factory, kind, series) -> None:
    networks = [_with_reserves(seed, coarse=kind == "coarse") for seed in of_series(range(60, 66), series)]
    extra = {"rolls": ROLLING, "integers": [["solve", SOLVE, "solver_mip_gap", b64(0.0)]]}.get(kind, [])
    if kind == "integers":
        extra += [["unit", f"{n}u", name, b64(value)] for net in networks for n, count in net["units"].items() if count > 1
                  for name, value in (("startup_method", "integer"), ("startup_cost", 10.0))]
    cost = {}
    for method in ("all_constraints", "violated_constraints"):
        ents, vals = _model(networks, method)
        steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=f"n1_injections_{kind}_{method[:3]}", base_chain=["init"], entities=ents, values=vals + extra)
        cost[method] = sum(step.obj for step in steps.values())
        assert any(step.flex_data.n_1_rows is not None for step in steps.values()) == (method == "violated_constraints")
        for step in steps.values():
            report = line_report(step.flex_data, step.solution, Steps(step.flex_data, None))
            assert report.filter(pl.col("overload") > pl.col("priced") + 1e-4).height == 0 or kind == "coarse"
            assert report["flow_after"].is_finite().all()
    assert cost["violated_constraints"] == pytest.approx(cost["all_constraints"], rel=1e-7)
