"""N-1 security with outages of units, storages and links that leave the network, against an independent optimisation: reserve in several places.

As ``test_n_1_random_injections``: one linear (or integer) program per network and step, with a power flow of its own after every outage of a line, a
unit, a storage or a link, in which each provider deploys any part of its reserve.  It is written from the rules in ``docs/reference/groups.md`` and
``reserves.md``.  The networks have what that test has not:

* three reserve categories (two upward, one downward), each held by some of the units, storages and links, with a ``max_share`` and a ``reliability`` of its own;
* two reserve groups, one of them with only a part of the network, both with or without the node X outside;
* links from X with reserve and a ``large_failure_ratio`` at either end or both, of one or two units; storages of one to three units;
* plants of one to three units, a part of them away (``availability``) in some steps, with ratios of 0.5 to 1.2;
* every ``large_failure_method``, those with units online only where the start-ups are *integer*;
* lines of one or two circuits, of which one fails or both (``large_failure_method``), and a link of one or two poles between two nodes of the network;
* lines, and sometimes all lines, out of service in a single step."""
from __future__ import annotations

import random

import highspy
import polars as pl
import pytest

from flextool.engine.model._n_1_flows import Steps, uncovered_losses
from flextool.engine.output._n_1_report import line_report
from flextool.engine.output._reserve_report import reserve_requirement_report
from tests._random_seeds import USUAL, of_series, random_models
from tests.engine._unit_db import RunCache, b64, utf8
from tests.model._n_1_db import SOLVE, STEPS, by_index

pytestmark = pytest.mark.solver

_RUNS = RunCache()
SHORTFALL, OVERLOAD, LAST_RESORT, SPILL = 70.0, 90.0, 300.0, 1e4
CATEGORIES = (("fast", "up"), ("slow", "up"), ("fast", "down"))
UPWARD = CATEGORIES[:2]
CLASSES = {"unit": "reserve__upDown__unit__node", "link": "reserve__upDown__connection__node", "storage": "reserve__upDown__storage"}
INF = highspy.kHighsInf


# ─── the networks ──────────────────────────────────────────────────────────


def _network(seed: int, *, integer: bool) -> dict:
    """``lines`` ``{name: {ends, mw, reactance, ratio, there, units, method}}``, ``groups`` ``{name: {nodes, categories}}`` and ``processes`` ``{name: {kind, ends, mw,
    units, there, cost, integer, method, held: {node: {category: (max_share, reliability)}}, ratio: {node: {category: ratio}}}}``."""
    rng, name = random.Random(seed), f"s{seed}"
    nodes, outside = [f"{name}{c}" for c in "ABCD"], f"{name}X"

    def held(share: float, categories=CATEGORIES) -> dict:
        return {c: (round(rng.uniform(0.2, 1.0), 2), round(rng.uniform(0.6, 1.0), 2)) for c in categories if rng.random() < share}

    def ratio(share: float, categories=CATEGORIES) -> dict:
        return {c: rng.choice([0.5, 1.0, 1.0, 1.2]) for c in categories if rng.random() < share}

    pairs = [(0, 1), (1, 2), (2, 3), (0, 3), (0, 2)]
    rng.shuffle(pairs)
    dark = rng.random() < 0.15          # no line at all in the second step
    lines = {}
    for i, (a, b) in enumerate(pairs[:rng.choice([3, 4, 4, 5])]):
        there = dict.fromkeys(STEPS, 1.0)
        if i > 0 and rng.random() < 0.2:
            there[rng.choice(STEPS)] = 0.0
        if dark:
            there[STEPS[1]] = 0.0
        lines[f"{name}l{i}"] = {"ends": (nodes[a], nodes[b]), "mw": round(rng.uniform(20, 90), 1), "reactance": round(rng.uniform(0.05, 0.3), 3),
                                "ratio": rng.choice([1.0, 1.0, 1.2, 1.6]), "there": there}
    groups = {}
    for group, of_nodes, of_categories in (("area", 1.0, 0.9), ("part", 0.6, 0.5)):
        members = [n for n in nodes if rng.random() < of_nodes] + ([outside] if rng.random() < 0.6 else [])
        if members:
            groups[f"{name}{group}"] = {"nodes": members, "categories": [c for c in CATEGORIES if rng.random() < of_categories]}

    processes: dict[str, dict] = {}
    always = dict.fromkeys(STEPS, 1.0)
    for n in [*nodes, outside]:
        for j in range(rng.choice([1, 1, 2])):
            fails = rng.random() < 0.45
            units = rng.choice([1, 1, 2, 3]) if fails else 1
            there = {t: rng.choice([1.0, 1.0, 0.6]) for t in STEPS} if fails else always
            away = min(there.values()) < 1.0
            processes[f"{n}u{j}"] = {
                "kind": "unit", "ends": [n], "mw": round(rng.uniform(30, 120), 1), "units": units, "there": there, "cost": round(rng.uniform(1, 60), 2),
                "integer": integer and units > 1 and not away, "held": {n: {} if away else held(0.6)}, "ratio": {n: ratio(0.7, UPWARD) if fails else {}}}
    if rng.random() < 0.6:
        n = rng.choice(nodes)
        processes[f"{name}st"] = {"kind": "storage", "ends": [n], "mw": round(rng.uniform(20, 80), 1), "units": rng.choice([1, 2, 3]), "there": always, "cost": 0.0,
                                  "integer": False, "held": {n: held(0.6, UPWARD)}, "ratio": {n: ratio(0.8, UPWARD)}}
    for j in range(rng.choice([1, 2])):
        n = rng.choice(nodes)
        processes[f"{name}dc{j}"] = {
            "kind": "link", "ends": [outside, n], "mw": round(rng.uniform(20, 100), 1), "units": rng.choice([1, 2]), "there": always, "cost": 0.0, "integer": False,
            "held": {n: held(0.4, UPWARD), outside: held(0.4, UPWARD)}, "ratio": {n: ratio(0.6), outside: ratio(0.5) if rng.random() < 0.5 else {}}}
    # What was added later has numbers of its own, so that the rest of a network stays as it was.
    circuits = random.Random(2000 + seed)
    for line in lines.values():
        line["units"] = circuits.choice([1, 2, 2])
        line["method"] = circuits.choice(["whole_flow", "equal_circuit_share"]) if line["units"] > 1 else "whole_flow"
        if line["units"] > 1:
            line["there"] = {t: x * circuits.choice([1.0, 1.0, 0.8, 0.5]) for t, x in line["there"].items()}
    joined = _areas(nodes, lines)
    inside = [[a, b] for a in nodes for b in nodes if a != b and joined[a] == joined[b]]
    if circuits.random() < 0.7:
        ends = circuits.choice(inside)
        processes[f"{name}in"] = {
            "kind": "link", "ends": ends, "mw": round(circuits.uniform(20, 80), 1), "units": circuits.choice([1, 2, 2]), "there": always, "cost": 0.0, "integer": False,
            "held": {n: {} for n in ends}, "ratio": {ends[0]: {}, ends[1]: {c: circuits.choice([0.5, 1.0]) for c in UPWARD if circuits.random() < 0.8}}}
    choice = random.Random(1000 + seed)
    for p in processes.values():
        methods = {"link": ("whole_flow", "equal_circuit_share")}.get(p["kind"], ("whole_flow", "equal_subunit_share", "full_subunit_always"))
        methods = ("exact_subunit", "full_subunit_when_online", "full_subunit_always") if p["integer"] else methods
        p["method"] = choice.choice(methods) if p["units"] > 1 else "whole_flow"
    demand = {n: {t: round(rng.uniform(0 if n == outside else -20, 110), 1) for t in STEPS} for n in [*nodes, outside]}
    return {"name": name, "nodes": nodes, "outside": outside, "lines": lines, "groups": groups, "processes": processes, "demand": demand}


def _database(net: dict) -> tuple[list, list]:
    entities: list = []
    values: list = []

    def add(cls: str, name, **parameters) -> None:
        entities.append([cls, name, None])
        values.extend([cls, name, k, v if isinstance(v, list) else b64(v)] for k, v in parameters.items())

    dc = f"{net['name']}net"
    add("group", dc, transfer_method="dc_power_flow_n_1", penalty_n_1_overload=OVERLOAD)
    for n in [*net["nodes"], net["outside"]]:
        add("node", n, node_type="balance", penalty_up=SPILL, penalty_down=SPILL, inflow=by_index("time", {t: -v for t, v in net["demand"][n].items()}))
        add("unit", f"{n}last", existing=2000.0, conversion_method="none")
        add("unit__outputNode", [f"{n}last", n], other_operational_cost=LAST_RESORT)
    for n in net["nodes"]:
        add("group__node", [dc, n])
    for name, line in net["lines"].items():
        size = {"existing": float(line["units"]), "virtual_unitsize": line["mw"] / line["units"], "large_failure_method": line["method"]} if line["units"] > 1 else {
            "existing": line["mw"]}
        add("connection", name, **size, reactance=line["reactance"], post_outage_rating_ratio=line["ratio"], availability=by_index("time", line["there"]))
        add("connection__node__node", [name, *line["ends"]])
    for name, group in net["groups"].items():
        add("group", name)
        for n in group["nodes"]:
            add("group__node", [name, n])
        for category in group["categories"]:
            add("reserve__upDown__group", [*category, name], reserve_method="large_failure_only", penalty_reserve=SHORTFALL)
    for name, p in net["processes"].items():
        one = p["mw"] / p["units"]
        size = {"existing": float(p["units"]), "virtual_unitsize": one, "large_failure_method": p["method"]} if p["units"] > 1 else {"existing": p["mw"]}
        if p["kind"] == "unit":
            add("unit", name, conversion_method="none", availability=by_index("time", p["there"]), **size,
                **({"startup_method": "integer", "startup_cost": 0.0} if p["integer"] else {}))
            add("unit__outputNode", [name, p["ends"][0]], other_operational_cost=p["cost"])
        elif p["kind"] == "link":
            add("connection", name, is_DC="yes", **size)
            add("connection__node__node", [name, *p["ends"]])
        else:
            add("storage", name, storage_method="discharge_only", unit_size_energy=1e4, unit_size_flow=one, efficiency=1.0, large_failure_method=p["method"],
                number_of_existing_storages=float(p["units"]), storage_state_start=1.0, storage_start_end_method="fix_start")
            add("storage__node", [name, p["ends"][0]])
        for n in p["ends"]:
            for category in [c for c in CATEGORIES if c in p["held"][n] or c in p["ratio"][n]]:
                share, reliability = p["held"][n].get(category, (0.0, 1.0))
                add(CLASSES[p["kind"]], [*category, name] + ([] if p["kind"] == "storage" else [n]), max_share=share, reliability=reliability,
                    **({"large_failure_ratio": p["ratio"][n][category]} if category in p["ratio"][n] else {}))
    return entities, values


# ─── the independent optimisation ──────────────────────────────────────────


def _areas(nodes: list[str], lines: dict) -> dict[str, str]:
    area = {n: n for n in nodes}
    for line in lines.values():
        a, b = (area[n] for n in line["ends"])
        area = {n: a if x == b else x for n, x in area.items()}
    return area


class _Program:
    """The dispatch of one network in one step, secure against every outage."""

    def __init__(self, net: dict, step: str) -> None:
        self.net, self.step, self.h = net, step, highspy.Highs()
        for option, value in (("output_flag", False), ("mip_rel_gap", 0.0), ("mip_abs_gap", 1e-7)):
            self.h.setOptionValue(option, value)
        self.lines = {name: line for name, line in net["lines"].items() if line["there"][step] > 0.0}
        self.area = _areas(net["nodes"], self.lines)
        self.into: dict[tuple, int] = {}        # what a process brings to a node, and what it takes
        self.out_of: dict[tuple, int] = {}
        self.online: dict[str, int] = {}
        self.injected = {n: {self.column(LAST_RESORT, 0.0, 2000.0): 1.0, self.column(SPILL): -1.0} for n in [*net["nodes"], net["outside"]]}
        self.held = {(p, c, n): self.column(0.0, 0.0, share * process["mw"]) for p, process in net["processes"].items()
                     for n in process["ends"] for c, (share, _r) in process["held"][n].items()}
        for name, process in net["processes"].items():
            self._process(name, process)
        self.overload = {(name, sign): self.column(OVERLOAD) for name in self.lines for sign in (1.0, -1.0)}
        demand = net["demand"][net["outside"]][step]
        self.row(demand, demand, self.injected[net["outside"]])
        self.power_flow({}, before=True)
        for name, line in self.lines.items():
            left = {k: other for k, other in self.lines.items() if k != name}
            one = 1.0 / max(1.0, line["units"] * line["there"][step])
            for share in {one, 1.0 if line["method"] == "whole_flow" else one}:       # one circuit is an outage with both methods
                if share < 1.0 or len(set(_areas(net["nodes"], left).values())) == len(set(self.area.values())):       # else it splits the network: not checked
                    self.power_flow({}, failing=name, share=share)
        for name, process in net["processes"].items():
            if self._is_inside(process) and any(c in process["ratio"][process["ends"][1]] and process["ends"][1] in group["nodes"]
                                                for group in net["groups"].values() for c in group["categories"]):
                first, second = process["ends"]
                part = 1.0 / process["units"] if process["method"] == "equal_circuit_share" else 1.0
                moved = {self.into[name, second]: part, self.out_of[name, second]: -part}
                self.power_flow({first: moved, second: {column: -x for column, x in moved.items()}})
        for group in net["groups"].values():
            for category in group["categories"]:
                shortfall = self.column(SHORTFALL)
                for name, process in net["processes"].items():
                    ratio = {n: process["ratio"][n][category] for n in process["ends"] if n in group["nodes"] and category in process["ratio"][n]}
                    flows = self.into if category[1] == "up" else self.out_of
                    ratio = {n: r for n, r in ratio.items() if (name, n) in flows}
                    if ratio:
                        self._failure(name, process, category, group["nodes"], ratio, {n: flows[name, n] for n in ratio}, shortfall)

    def column(self, cost: float, low: float = 0.0, high: float = INF) -> int:
        self.h.addCol(cost, low, high, 0, [], [])
        return self.h.getNumCol() - 1

    def row(self, low: float, high: float, terms: dict[int, float]) -> None:
        self.h.addRow(low, high, len(terms), list(terms), list(terms.values()))

    def _is_inside(self, p: dict) -> bool:
        """A link between two nodes that lines join: the lines take over what it brought, and no reserve has to come to its node."""
        return p["kind"] == "link" and all(n in self.area for n in p["ends"]) and self.area[p["ends"][0]] == self.area[p["ends"][1]]

    def _process(self, name: str, p: dict) -> None:
        mw = p["mw"] * p["there"][self.step]
        if p["kind"] == "link":
            far, near = p["ends"]
            forward, back = self.column(0.0, 0.0, mw), self.column(0.0, 0.0, mw)
            for n, to, away in ((near, forward, back), (far, back, forward)):
                self.into[name, n], self.out_of[name, n] = to, away
                self.injected[n] |= {to: 1.0, away: -1.0}
                self.row(-INF, mw, {to: 1.0, away: -1.0} | {self.held[name, c, n]: 1.0 for c in p["held"][n]})
            return
        [n] = p["ends"]
        output = self.into[name, n] = self.column(p["cost"], 0.0, mw)
        self.injected[n][output] = 1.0
        if p["integer"]:            # 1 where a unit is online
            on = self.online[name] = self.column(0.0, 0.0, 1.0)
            self.h.changeColIntegrality(on, highspy.HighsVarType.kInteger)
            self.row(-INF, 0.0, {output: 1.0, on: -mw} | {self.held[name, c, n]: 1.0 for c in p["held"][n] if c[1] == "up"})
        for ud, sign, high in (("up", 1.0, mw), ("down", -1.0, 0.0)):
            self.row(-INF, high, {output: sign} | {self.held[name, c, n]: 1.0 for c in p["held"][n] if c[1] == ud})

    def _reliability(self, p: str, category: tuple, n: str) -> float:
        return self.net["processes"][p]["held"][n][category][1]

    def _failure(self, name: str, p: dict, category: tuple, members: list[str], ratio: dict, flow: dict, shortfall: int) -> None:
        """The reserve of the group covers what fails of the process by its method, and what the units of the network bring reaches its node."""
        units = max(1.0, p["units"] * p["there"][self.step]) if p["method"].startswith("equal") else 1.0
        subunit = p["method"] in ("exact_subunit", "full_subunit_when_online", "full_subunit_always")
        providers = {(q, n): column for (q, c, n), column in self.held.items() if c == category and n in members}
        lost = self.column(0.0)         # with the reserve that fails with it, of a full subunit or at most one
        if subunit:
            [(u, output)] = flow.items()
            own = {column: self._reliability(q, category, n) for (q, n), column in providers.items() if q == name}
            full = p["mw"] / p["units"] * max([ratio[u], *own.values()])
            if p["method"] == "full_subunit_always":
                self.row(full, full, {lost: 1.0})
            elif p["method"] == "full_subunit_when_online":
                self.row(0.0, 0.0, {lost: 1.0, self.online[name]: -full})
            else:
                one_full = self.column(0.0, 0.0, 1.0)
                self.h.changeColIntegrality(one_full, highspy.HighsVarType.kInteger)
                self.row(0.0, INF, {lost: 1.0, output: -ratio[u], one_full: (p["units"] - 1) * full} | {column: -r for column, r in own.items()})
                self.row(0.0, INF, {lost: 1.0, one_full: -full})
            left = 1.0
        else:
            self.row(0.0, 0.0, {lost: 1.0} | {flow[n]: -ratio[n] / units for n in flow})
            left = 1.0 - 1.0 / units
        counted = {column: self._reliability(q, category, n) * (left if q == name else 1.0) for (q, n), column in providers.items()}
        self.row(0.0, INF, {shortfall: 1.0, lost: -1.0} | counted)
        for u in flow:
            if u == self.net["outside"] or self._is_inside(p):
                continue
            sign = 1.0 if category[1] == "up" else -1.0
            change: dict[str, dict[int, float]] = {n: {} for n in self.net["nodes"]}
            deployed = {}
            for (q, n), column in providers.items():
                if n != self.net["outside"] and self.area[n] == self.area[u]:
                    y = deployed[q, n] = self.column(0.0)
                    self.row(-INF, 0.0, {y: 1.0, column: -counted[column]})
                    change[n][y] = sign
            total = self.column(0.0)
            self.row(0.0, 0.0, {total: -1.0} | dict.fromkeys(deployed.values(), 1.0))
            change[u][total] = change[u].get(total, 0.0) - sign
            here = {lost: 1.0} if subunit else {flow[u]: ratio[u] / units}
            self.row(0.0, INF, {shortfall: 1.0} | dict.fromkeys(deployed.values(), 1.0) | {column: -x for column, x in here.items()})
            self.row(-INF, 0.0, {total: 1.0} | {column: -x for column, x in here.items()})
            self.power_flow(change)

    def power_flow(self, change: dict[str, dict[int, float]], *, failing: "str | None" = None, share: float = 1.0, before: bool = False) -> None:
        """Angles and flows of their own; *change*: what is injected beside the dispatch; the *share* of the line *failing* is gone."""
        angle = {n: self.column(0.0, -INF, INF) for n in self.net["nodes"]}
        balance = {n: dict(self.injected[n]) for n in self.net["nodes"]}
        for n, terms in change.items():
            for column, x in terms.items():
                balance[n][column] = balance[n].get(column, 0.0) + x
        for name, line in self.lines.items():
            left = 1.0 - share if name == failing else 1.0
            if left == 0.0:
                continue
            flow, (a, b), susceptance, mw = self.column(0.0, -INF, INF), line["ends"], left * 10.0 / line["reactance"], left * line["mw"] * line["there"][self.step]
            self.row(0.0, 0.0, {flow: 1.0, angle[a]: -susceptance, angle[b]: susceptance})
            balance[a][flow], balance[b][flow] = -1.0, 1.0
            if before:
                self.row(-mw, mw, {flow: 1.0})
                continue
            for sign in (1.0, -1.0):
                self.row(-INF, mw * line["ratio"], {flow: sign, self.overload[name, sign]: -1.0})
        for n, terms in balance.items():
            self.row(self.net["demand"][n][self.step], self.net["demand"][n][self.step], terms)

    def least_cost(self) -> float:
        self.h.run()
        assert self.h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        return self.h.getInfo().objective_function_value


# ─── the check ─────────────────────────────────────────────────────────────


@random_models
@pytest.mark.parametrize("first, method, integer", [(0, "all_constraints", False), (12, "violated_constraints", False), (24, "all_constraints", True), (36, "violated_constraints", True)])
def test_the_least_cost_is_that_of_an_independent_model(tmp_path_factory, first, method, integer, series) -> None:
    """Twelve networks in one model.  And in the results no reserve requirement is broken, an overload is what the model paid for in its direction, and
    a loss that is not covered belongs to a shortfall of at least its size."""
    nets = [_network(seed, integer=integer) for seed in of_series(range(first, first + 12), series)]
    entities: list = [["reserve", "fast", None], ["reserve", "slow", None]]
    values: list = [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 2.0]]}, "map")],
                    ["solve", SOLVE, "n_1_solve_method", b64(method)], ["solve", SOLVE, "solver_mip_gap", b64(0.0)]]
    for net in nets:
        more = _database(net)
        entities += more[0]
        values += more[1]
    steps, _work, _scenario = _RUNS.get(tmp_path_factory, alt=f"random_reserves_{first}", base_chain=["init"], entities=entities, values=values)
    [step] = steps.values()
    assert step.obj / 8760 * len(STEPS) == pytest.approx(sum(_Program(net, t).least_cost() for net in nets for t in STEPS), rel=1e-6)

    d, solution, all_steps = step.flex_data, step.solution, Steps(step.flex_data, None)
    summary, _providers, violations = reserve_requirement_report(d, solution)
    assert violations.height == 0, violations
    lines = line_report(d, solution, all_steps)
    assert series != USUAL or {"all_circuits", "circuit"} <= set(d.n_1_outage["kind"].to_list()) and {"link_unit", "link_all_units"} & set(d.n_1_outage["kind"].to_list())
    # The model prices the two directions apart, which different outages can overload; the report has the larger of them.
    sides = [{(p, t): v for p, t, v in utf8(solution.value(f"vq_n_1_overload_{side}")).select("p", "t", "value").iter_rows()} for side in ("forward", "back")]
    keys = list(lines.select("connection", "time").iter_rows())
    assert lines["overload"].to_list() == pytest.approx([max(side.get(key, 0.0) for side in sides) for key in keys], abs=1e-3)
    assert lines["priced"].to_list() == pytest.approx([sum(side.get(key, 0.0) for side in sides) for key in keys], abs=1e-3)
    missing = uncovered_losses(d, solution, all_steps).join(
        summary.select(r="reserve", ud="updown", g="node_group", d="period", t="time", shortfall="shortfall"), on=["r", "ud", "g", "d", "t"], how="left")
    assert series != USUAL or missing.height > 0
    assert missing.filter(pl.col("uncovered") > pl.col("shortfall") + 1e-3).height == 0
