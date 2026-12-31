"""N-1 security with lines whose outage splits the network, against an independent optimisation with a power flow of its own for each part.

FlexTool writes the flows after such an outage with the fixed factors of the whole network (``engine/model/_n_1_injection.py``) and leaves
out the lines that they clear.  Here the same problem is one linear program per network and step without any factor: the angles and flows of
the network as it is, after every outage that leaves it whole, and, after an outage that splits it, of the part at each end of the line that has a
``large_failure_ratio``: there the line's flow is gone, each provider of the part deploys any of its reserve, and the sum is
exactly what is replaced.  It is written from the rules in ``docs/reference/groups.md`` and ``reserves.md``.  Both give the least cost of the
dispatch, the reserve shortfalls and the overloads.

The networks are trees of 4 to 6 nodes with one or two lines more, so that most have several lines that split them, with lines of one to three circuits (that
fail together or one at a time), of which ``availability`` leaves any number in service in a step, also one, whose outage then splits the network, or none.  Every node's own unit holds upward and downward reserve, and one of them can fail; each line has a ratio at none, one
or both ends, upward or downward, and some hold upward reserve themselves, which replaces nothing."""
from __future__ import annotations

import random

import highspy
import polars as pl
import pytest

from flextool.engine.model._n_1_flows import Steps
from flextool.engine.output._n_1_report import largest_uncovered, line_report, lost_report
from flextool.engine.output._reserve_report import reserve_requirement_report
from tests._random_seeds import USUAL, of_series, random_models
from tests.engine._unit_db import RunCache, b64, unitsize, utf8
from tests.model._n_1_db import ROLLING, STEPS
from tests.model.test_n_1_random_networks import LAST_RESORT, METHODS, PENALTY, _database, _joined, _outages, in_service

pytestmark = pytest.mark.solver

_RUNS = RunCache()
SEEDS = range(14)
SHORT = 70.0
UNIT, LINK, GROUP = "reserve__upDown__unit__node", "reserve__upDown__connection__node", "reserve__upDown__group"
INF = highspy.kHighsInf


def _network(seed: int, *, coarse: bool = False) -> dict:
    """As that of ``test_n_1_random_networks``, with the node ``fails`` whose unit is an outage, ``share`` and ``reliability`` of the reserve of each node's unit, and of each line ``need``
    ``{(node, direction): ratio}`` and ``holds``: the node where it can hold upward reserve, or None."""
    rng = random.Random(seed)
    nodes = [f"s{seed}n{i}" for i in range(rng.randint(4, 6))]
    pairs = [(nodes[i], nodes[rng.randrange(i)]) for i in range(1, len(nodes))] + [tuple(rng.sample(nodes, 2)) for _ in range(rng.randint(1, 2))]
    lines = {}
    for i, ends in enumerate(pairs):
        circuits, ends = rng.choice((1, 2, 3)), rng.sample(ends, 2)
        where = {"none": (), "one": ends[:1], "both": ends}[rng.choice(("none", "one", "both", "both"))]
        need = {(n, ud): rng.choice((0.5, 1.0, 1.0, 1.2)) for n in where for ud in ("up", "down") if ud == "up" or rng.random() < 0.4}
        lines[f"s{seed}l{i}"] = {
            "ends": ends, "x": round(rng.uniform(0.05, 0.4), 3), "circuits": circuits, "mw": round(rng.uniform(40.0, 120.0) / circuits, 1),
            "together": circuits > 1 and rng.random() < 0.6, "ratio": rng.choice((1.0, round(rng.uniform(1.0, 1.6), 2))),
            "available": {t: 0.0 if rng.random() < 0.08 else round(rng.uniform(0.7 if circuits == 1 else 0.2, 1.0), 2) for t in STEPS},
            "need": need, "holds": ends[0] if (ends[0], "up") in need and rng.random() < 0.3 else None}
    return {"nodes": nodes, "lines": lines, "fails": rng.choice(nodes), "coarse": set(nodes) if coarse else set(), "name": f"s{seed}",
            "share": {n: {ud: round(rng.uniform(0.1, 0.8), 2) for ud in ("up", "down")} for n in nodes},
            "reliability": {n: round(rng.uniform(0.7, 1.0), 2) for n in nodes},
            "cost": {n: round(rng.uniform(10.0, 90.0), 2) for n in nodes},
            "size": {n: round(rng.uniform(80.0, 250.0), 1) for n in nodes},
            "demand": {n: {t: round(rng.uniform(0.0, 160.0), 1) for t in STEPS} for n in nodes}}


def _model(networks: list[dict], method: str) -> tuple[list, list]:
    ents, vals = _database(networks, method)
    ents.append(["reserve", "fast", None])

    def add(cls: str, name, **values) -> None:
        ents.append([cls, name, None])
        vals.extend([cls, name, k, b64(v)] for k, v in values.items())

    for net in networks:
        group = f"{net['name']}area"
        add("group", group)
        for n in net["nodes"]:
            add("group__node", [group, n])
            for ud in ("up", "down"):
                add(UNIT, ["fast", ud, f"{n}u", n], max_share=net["share"][n][ud], reliability=net["reliability"][n],
                    **({"large_failure_ratio": 1.0} if ud == "up" and n == net["fails"] else {}))
        for ud in ("up", "down"):
            add(GROUP, ["fast", ud, group], reserve_method="large_failure_only", penalty_reserve=SHORT)
        for name, line in net["lines"].items():
            for (n, ud), ratio in line["need"].items():
                add(LINK, ["fast", ud, name, n], large_failure_ratio=ratio, max_share=1.0 if ud == "up" and n == line["holds"] else 0.0)
    return ents, vals


def _least_cost(net: dict, step: str) -> tuple[float, float, float]:
    """The least cost of the network in the step, CUR/h, its shortfalls and its overloads, MW."""
    lines = {name: line for name, line in net["lines"].items() if line["available"][step] > 0.0}
    whole, split = _outages(lines, step)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)

    def column(cost: float, low: float, high: float) -> int:
        h.addCol(cost, low, high, 0, [], [])
        return h.getNumCol() - 1

    def row(low: float, high: float, terms: dict[int, float]) -> None:
        h.addRow(low, high, len(terms), list(terms), list(terms.values()))

    def capacity(name: str) -> float:
        return lines[name]["mw"] * lines[name]["circuits"] * lines[name]["available"][step]

    unit = {n: column(net["cost"][n], 0.0, net["size"][n]) for n in net["nodes"]}
    last = {n: column(LAST_RESORT, 0.0, 2000.0) for n in net["nodes"]}
    held = {(n, ud): column(0.0, 0.0, net["share"][n][ud] * net["size"][n]) for n in net["nodes"] for ud in ("up", "down")}
    for n in net["nodes"]:
        row(-INF, net["size"][n], {unit[n]: 1.0, held[n, "up"]: 1.0})
        row(-INF, 0.0, {held[n, "down"]: 1.0, unit[n]: -1.0})
    short = {ud: column(SHORT, 0.0, INF) for ud in ("up", "down")}
    overload = {(name, sign): column(PENALTY, 0.0, INF) for name in lines for sign in (1.0, -1.0)}

    def power_flow(nodes: list[str], failing: "str | None", lost_share: float, limited: bool, change: dict[str, dict[int, float]]) -> dict[str, int]:
        """The flows of the *nodes* with angles of their own: *change*, what is injected beside the dispatch.  *limited*: within the capacity;
        else within the ratings after an outage, with overload."""
        angle, flow = {n: column(0.0, -INF, INF) for n in nodes}, {}
        for name, line in lines.items():
            left = 1.0 - lost_share if name == failing else 1.0
            if left == 0.0 or line["ends"][0] not in angle or line["ends"][1] not in angle:
                continue
            flow[name] = column(0.0, -INF, INF)
            susceptance = left * 100.0 / line["x"]
            row(0.0, 0.0, {flow[name]: 1.0, angle[line["ends"][0]]: -susceptance, angle[line["ends"][1]]: susceptance})
            if limited:
                row(-capacity(name), capacity(name), {flow[name]: 1.0})
            else:
                for sign in (1.0, -1.0):
                    row(-INF, left * capacity(name) * line["ratio"], {flow[name]: sign, overload[name, sign]: -1.0})
        for n in nodes:
            terms = {unit[n]: 1.0, last[n]: 1.0, **change.get(n, {})}
            for name in flow:
                if n in lines[name]["ends"]:
                    terms[flow[name]] = -1.0 if lines[name]["ends"][0] == n else 1.0
            row(net["demand"][n][step], net["demand"][n][step], terms)
        return flow

    flow = power_flow(net["nodes"], None, 0.0, True, {})
    for failing, lost_share in whole:
        power_flow(net["nodes"], failing, lost_share, False, {})

    def into(name: str, n: str) -> float:
        """The sign of the flow of the line that brings power to its end n."""
        return 1.0 if lines[name]["ends"][1] == n else -1.0

    def replace(u: str, ud: str, left: list[str], loses: dict[int, float], gone: dict[int, float], without: str = "") -> None:
        """Reserve of the nodes that the lines *left* join to u, but not of the node *without*, replaces what is lost at u: *loses*, or 0 where that is negative.  What is
        not replaced stays unserved (or unused) at u.  *gone*: the flow of a line that fails, which u has no more beside the dispatch."""
        side = [n for n in net["nodes"] if _joined(n, u, [lines[other]["ends"] for other in left])]
        sign = 1.0 if ud == "up" else -1.0
        change: dict[str, dict[int, float]] = {u: {}}
        deployed = {n: column(0.0, 0.0, INF) for n in side if n != without}
        for n, c in deployed.items():
            row(-INF, 0.0, {c: 1.0, held[n, ud]: -net["reliability"][n]})
            change[n] = {c: sign}
        replaced, lost = column(0.0, 0.0, INF), column(0.0, 0.0, INF)
        row(0.0, INF, {lost: 1.0, **{c: -x for c, x in loses.items()}})
        row(0.0, 0.0, {**dict.fromkeys(deployed.values(), 1.0), replaced: -1.0})
        row(0.0, INF, {replaced: 1.0, short[ud]: 1.0, lost: -1.0})
        row(-INF, 0.0, {replaced: 1.0, lost: -1.0})
        change[u] |= {replaced: -sign, **gone}
        power_flow(side, None, 0.0, False, change)

    of_line = {}
    for name, line in lines.items():
        if line["holds"] is not None:       # as far as its flow to that end can grow
            of_line[name] = column(0.0, 0.0, capacity(name))
            row(-INF, capacity(name), {of_line[name]: 1.0, flow[name]: into(name, line["holds"])})
    splitting = {name for name, _share in split}
    for name, line in lines.items():
        for (u, ud), ratio in line["need"].items():
            sign = 1.0 if ud == "up" else -1.0
            loses = sign * into(name, u) * ratio        # × the flow: the loss at u, below 0 where the line brings nothing there
            if name not in splitting:
                part = 1.0 if line["together"] else 1.0 / in_service(line, step)
                enough = {held[n, ud]: net["reliability"][n] for n in net["nodes"]} | {short[ud]: 1.0, flow[name]: -part * loses}
                if ud == "up":
                    enough |= {c: 1.0 - part if other == name else 1.0 for other, c in of_line.items()}
                row(0.0, INF, enough)
                continue
            replace(u, ud, [other for other in lines if other != name], {flow[name]: loses}, {flow[name]: into(name, u)})
    replace(net["fails"], "up", list(lines), {unit[net["fails"]]: 1.0}, {}, without=net["fails"])
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    x = h.getSolution().col_value
    return h.getInfo().objective_function_value, sum(x[c] for c in short.values()), sum(x[c] for c in overload.values())


def _by(frame: pl.DataFrame, value: str, *keys: str) -> dict:
    return {tuple(row[:-1]): row[-1] for row in frame.select(*keys, value).iter_rows()}


@random_models
@METHODS
def test_the_cost_is_that_of_a_power_flow_of_each_part(tmp_path_factory, method, series) -> None:
    networks = [_network(seed) for seed in of_series(SEEDS, series)]
    ents, vals = _model(networks, method)
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=f"n1_splits_{method[:3]}", base_chain=["init"], entities=ents, values=vals)
    [step] = steps.values()
    d, sol = step.flex_data, step.solution
    generation = {(p, t): v * unitsize(step, p) for p, t, v in utf8(sol.value("v_flow")).filter(pl.col("p").str.ends_with("u")
                  | pl.col("p").str.ends_with("x")).select("p", "t", "value").iter_rows()}
    summary, _provider, violations = reserve_requirement_report(d, sol)
    assert violations.height == 0, violations
    short = _by(summary.group_by("node_group", "updown", "time").agg(pl.col("shortfall").sum()), "shortfall", "node_group", "updown", "time")
    sides = [_by(utf8(sol.value(f"vq_n_1_overload_{side}")), "value", "p", "t") for side in ("forward", "back")]
    # The report reads the flows after every outage from the solution, also those without a row.
    report = line_report(d, sol, Steps(d, None))
    assert {k: v for k, v in _by(report, "overload", "connection", "time").items() if v > 1e-4} == {
        k: pytest.approx(v, abs=1e-4) for k in sides[0] if (v := max(side.get(k, 0.0) for side in sides)) > 1e-4}
    assert series != USUAL or report["outage"].str.ends_with("(fast up)").any()
    lost = _by(lost_report(d, sol, Steps(d, None)), "lost", "outage", "time")
    line_flow = _by(utf8(sol.value("v_flow")), "value", "p", "source", "t")
    back = _by(utf8(sol.value("v_flow_back")), "value", "p", "source", "t")
    shorts = overloads = replaced = alone = 0
    for net in networks:
        for t in STEPS:
            expected, missing, over = _least_cost(net, t)
            cost = PENALTY * sum(side.get((p, t), 0.0) for p in net["lines"] for side in sides)
            cost += SHORT * sum(short.get((f"{net['name']}area", ud, t), 0.0) for ud in ("up", "down"))
            cost += sum(generation[f"{n}u", t] * net["cost"][n] + generation[f"{n}x", t] * LAST_RESORT for n in net["nodes"])
            assert cost == pytest.approx(expected, rel=1e-6), (net["name"], t)
            shorts, overloads = shorts + (missing > 1e-6), overloads + (over > 1e-6)
            there = {name: line for name, line in net["lines"].items() if line["available"][t] > 0.0}
            for name, _share in _outages(there, t)[1]:
                line = net["lines"][name]
                a, b = line["ends"]
                mw = (line_flow[name, a, t] - back.get((name, a, t), 0.0)) * unitsize(step, name)
                if short.get((f"{net['name']}area", "up", t), 0.0) < 1e-6:
                    ratio = line["need"].get((b if mw > 0.0 else a, "up"), 0.0)
                    called = name + ("__all_circuits" if in_service(line, t) > 1.0 else "")
                    alone += line["circuits"] > 1 and in_service(line, t) == 1.0
                    assert lost[called, t] == pytest.approx(max(1.0 - ratio, 0.0) * abs(mw), abs=1e-3), (called, t)
                    replaced += ratio > 0.0 and abs(mw) > 1.0
    if series != USUAL:
        return
    assert 0 < shorts < 2 * len(networks) and 0 < overloads < 2 * len(networks) and replaced > 10, (shorts, overloads, replaced)
    assert alone > 3        # the last circuit in service of a line of several
    assert largest_uncovered(d, sol) is not None


@random_models
@pytest.mark.parametrize("kind", ["coarse", "rolls"])
def test_repeated_solves_cost_what_one_solve_costs(tmp_path_factory, kind, series) -> None:
    networks = [_network(seed, coarse=kind == "coarse") for seed in of_series(range(20, 26), series)]
    cost = {}
    for method in ("all_constraints", "violated_constraints"):
        ents, vals = _model(networks, method)
        steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=f"n1_splits_{kind}_{method[:3]}", base_chain=["init"], entities=ents,
                                      values=vals + (ROLLING if kind == "rolls" else []))
        cost[method] = sum(step.obj for step in steps.values())
        assert all(step.flex_data.n_1_side is not None for step in steps.values())
    assert cost["violated_constraints"] == pytest.approx(cost["all_constraints"], rel=1e-7)
