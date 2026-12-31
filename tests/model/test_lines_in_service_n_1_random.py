"""N-1 security with lines in whole units against every set of lines that can be built: each set has a power flow of its own after each outage, without
factors, without the unknowns of ``_n_1_switched`` and without any bound.

The networks have two areas of 2 or 3 nodes.  Lines of an area: *fixed*, *linear* (any size can be retired), *old* (one or two whole units that can be
retired) and *new* (one whole unit); between the areas *new* and sometimes *old* ones.  Some have a DC link of two poles.  Every line and link is an
outage; ratings after an outage are 1 to 1.4 times the capacity, an overload has a price, some lines are out in a step (``availability`` 0), and some are not protected
(half of them in network 1032, where a retirement once left a loaded line alone that no protected line showed).  Of a line whose circuits the solve can
retire one of those that are there fails, and all of them.

What N-1 security checks does not depend on what is built (spec N2, section 6): the outage of a line that splits the network of the lines that *exist*, or of a
new line or a link between two parts of it, is not checked.  A line that is retired leaves no other line as the only way with power on it: the power flow after
that outage has no solution.

In a third of the networks every node balances over the two steps together: one flow for both, which is the model of one step with the mean of demand and
availability.  In another third some nodes do; for them the repeated solve is compared with the solve of all rows.
"""
from __future__ import annotations

import functools
import itertools
import random

import highspy
import numpy as np
import polars as pl
import pytest

from flextool.engine.model._n_1_flows import Steps
from flextool.engine.output._n_1_report import line_report, lost_report
from flextool.engine.solve._orchestration._lp_solver import LpSolver
from tests._random_seeds import USUAL, kind_of, of_series, random_models
from tests.engine._unit_db import RunCache, b64, utf8
from tests.model._n_1_db import SOLVE, STEPS, by_index, names
from tests.model.test_lines_in_service_random import PER_YEAR
from tests.model.test_n_1_random_networks import _flows, _joined

pytestmark = pytest.mark.solver

_RUNS = RunCache()
#: In 648 the best set has an overload.
SEEDS = (*range(12), 648, 1032)
PROTECTED = {1032: 0.5}         # the share of the lines that is, 0.8 in the others
PENALTY = 60.0
LAST_RESORT = 300.0
WHOLE = ("new", "old")
METHODS = pytest.mark.parametrize("method", ["all_constraints", "violated_constraints"])


def _network(seed: int) -> dict:
    rng = random.Random(seed)
    areas = [[f"r{seed}{side}{i}" for i in range(rng.randint(2, 3))] for side in "ab"]
    nodes = sum(areas, [])
    pairs = []
    for area in areas:
        pairs += [((area[i], area[i - 1]), rng.choice(("fixed", "fixed", "old"))) for i in range(1, len(area))]
        pairs += [(tuple(rng.sample(area, 2)), rng.choice(("fixed", "new", "old", "linear"))) for _ in range(rng.randint(1, 2))]
    pairs += [((rng.choice(areas[0]), rng.choice(areas[1])), kind) for kind in ("new", rng.choice(("new", "old", "fixed")), *(["new"] if rng.random() < 0.3 else []))]
    lines, whole = {}, 0
    for i, (ends, kind) in enumerate(pairs):
        if kind in WHOLE and (whole := whole + 1) > 5:
            kind = "fixed"
        units = rng.choice((1, 1, 2)) if kind == "old" else 1
        lines[f"r{seed}l{i}"] = {
            "ends": rng.sample(ends, 2), "x": round(rng.uniform(0.05, 0.4), 3), "kind": kind, "units": units, "mw": round(rng.uniform(40.0, 120.0) / units, 1),
            "rate": round(rng.uniform(1.0, 25.0), 2), "ratio": round(rng.uniform(1.0, 1.4), 2), "protected": rng.random() < PROTECTED.get(kind_of(seed), 0.8), "link": False,
            "together": (seed + i) % 2 == 0,
            "available": {t: 0.0 if rng.random() < 0.08 else round(rng.uniform(0.7, 1.1), 2) for t in STEPS}}
    if rng.random() < 0.5:
        lines[f"r{seed}dc"] = {"ends": rng.sample(nodes, 2), "x": None, "kind": "fixed", "units": 2, "mw": round(rng.uniform(10.0, 40.0), 1), "rate": 1.0, "ratio": 1.0,
                               "protected": False, "link": True, "together": seed % 2 == 0, "available": dict.fromkeys(STEPS, 1.0)}
    coarse = {0: set(), 1: set(nodes), 2: {n for n in nodes if rng.random() < 0.6}}[seed % 3]
    return {"nodes": nodes, "lines": lines, "coarse": coarse,
            "cost": {n: round(rng.uniform(10.0, 90.0), 2) for n in nodes}, "size": {n: round(rng.uniform(80.0, 250.0), 1) for n in nodes},
            "demand": {n: {t: round(rng.uniform(0.0, 120.0), 1) for t in STEPS} for n in nodes}}


def _steps_of(net: dict) -> tuple[str, ...]:
    return STEPS[:1] if net["coarse"] == set(net["nodes"]) else STEPS


def _on_step(net: dict, t: str) -> tuple[dict[str, float], dict[str, float]]:
    """``({line: availability}, {node: demand})`` in the step, the mean of both where all nodes balance over them."""
    def at(values: dict[str, float]) -> float:
        return values[t] if len(_steps_of(net)) == 2 else sum(values.values()) / 2.0

    return {name: at(line["available"]) for name, line in net["lines"].items()}, {n: at(v) for n, v in net["demand"].items()}


def _database(networks: list[dict], method: str, extra: list, periods: tuple[str, ...] = ("p2020",)) -> tuple[list, list]:
    ents: list = [["group", "guard", None]]
    vals: list = [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 2.0]]}, "map")], ["group", "guard", "n_1_monitored_lines", b64("yes")],
                  ["solve", SOLVE, "solver_mip_gap", b64(0.0)], ["solve", SOLVE, "n_1_solve_method", b64(method)], *extra]
    vals += [["solve", SOLVE, name, names(list(periods))] for name in ("invest_periods", "realized_invest_periods")]
    for k, net in enumerate(networks):
        ents.append(["group", f"g{k}", None])
        vals += [["group", f"g{k}", "transfer_method", b64("dc_power_flow_n_1")], ["group", f"g{k}", "penalty_n_1_overload", b64(PENALTY)]]
        if net["coarse"]:
            ents.append(["group", f"coarse{k}", None])
            vals.append(["group", f"coarse{k}", "new_stepduration", b64(2.0)])
        for n in net["nodes"]:
            ents += [["node", n, None], ["group__node", [f"g{k}", n], None], *([["group__node", [f"coarse{k}", n], None]] if n in net["coarse"] else [])]
            vals += [["node", n, "node_type", b64("balance")], ["node", n, "penalty_up", b64(1e4)], ["node", n, "penalty_down", b64(1e4)],
                     ["node", n, "inflow", by_index("time", {t: -v for t, v in net["demand"][n].items()})]]
            for unit, size, cost in ((f"{n}u", net["size"][n], net["cost"][n]), (f"{n}x", 2000.0, LAST_RESORT)):
                ents += [["unit", unit, None], ["unit__outputNode", [unit, n], None]]
                vals += [["unit", unit, "existing", b64(size)], ["unit", unit, "conversion_method", b64("none")],
                         ["unit__outputNode", [unit, n], "other_operational_cost", by_index("period", cost) if isinstance(cost, dict) else b64(cost)]]
        for name, line in net["lines"].items():
            ents += [["connection", name, None], ["connection__node__node", [name, *line["ends"]], None], ["group__connection", [f"g{k}", name], None]]
            ents += [["group__connection", ["guard", name], None]] if line["protected"] else []
            kind = line["kind"]
            values = {"virtual_unitsize": line["mw"], "fixed_cost": line["rate"] * PER_YEAR, "invest_cost": 0.0, "discount_rate": 0.0, "lifetime_technical": 40.0,
                      "invest_method": {"fixed": "not_allowed", "new": "invest_no_limit"}.get(kind, "retire_no_limit"),
                      "capacity_integrality_method": "integer" if kind in WHOLE else "linear"}
            values |= {"is_DC": "yes"} if line["link"] else {"reactance": line["x"], "post_outage_rating_ratio": line["ratio"]}
            values |= {} if kind == "new" else {"existing": float(line["units"])}
            values["large_failure_method"] = "whole_flow" if line["together"] else "equal_circuit_share"
            values |= line.get("values", {})
            vals += [["connection", name, key, value if isinstance(value, list) else b64(value)] for key, value in values.items()]
            vals.append(["connection", name, "availability", by_index("time", line["available"])])
    return ents, vals


def _solved(tmp_path_factory, seeds: tuple[int, ...], method: str = "all_constraints", extra=()):
    ents, vals = _database([_network(seed) for seed in seeds], method, list(extra))
    given = {(cls, str(name), key) for cls, name, key, _value in extra}
    vals = [v for v in vals if (v[0], str(v[1]), v[2]) not in given] + list(extra)
    return next(iter(_RUNS.get(tmp_path_factory, alt="lis_n1_random", base_chain=["init"], entities=ents, values=vals)[0].values()))


def _shares(line: dict, available: float) -> dict[str, float]:
    """``{the end of the name of the outage: the share of the line that it takes away}``: one of the circuits that are there before the solve decides, and all of them where the solve can
    leave one or none, or where they fail ``together`` (*whole_flow*); all of a new line.  Of a link one pole or, together, all."""
    one = 1.0 if line["kind"] == "new" and not line.get("was_there") else 1.0 / max(1.0, line["units"] * min(available, 1.0))
    if line["link"]:
        return {"__all_circuits": 1.0} if line["together"] else {"": one}
    return {"": one} | ({"__all_circuits": 1.0} if one < 1.0 and (line["kind"] in WHOLE or line["together"]) else {})


def _checked(net: dict, available: dict[str, float]) -> list[tuple[str, float]]:
    """``(line or link, share that fails)`` of the outages that leave the network of the lines that exist whole."""
    ac = {name: line for name, line in net["lines"].items() if not line["link"] and available[name] > 0.0}
    exist = {name: line["ends"] for name, line in ac.items() if line["kind"] != "new"}
    return [(name, share) for name, line in {**ac, **{name: line for name, line in net["lines"].items() if line["link"]}}.items()
            for share in _shares(line, available[name]).values()
            if (share < 1.0 and not line["link"]) or _joined(*line["ends"], [ends for other, ends in exist.items() if other != name])]


def _least_cost(net: dict, units: dict[str, int]) -> float:
    """The least cost per hour of the network with *units* of its whole lines."""
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    inf = highspy.kHighsInf

    def column(cost: float, low: float, high: float) -> int:
        h.addCol(cost, low, high, 0, [], [])
        return h.getNumCol() - 1

    def row(low: float, high: float, terms: dict[int, float]) -> None:
        h.addRow(low, high, len(terms), list(terms), list(terms.values()))

    size = {name: line["mw"] * (units[name] if name in units else line["units"]) for name, line in net["lines"].items()}
    capacity = {name: column(line["rate"], 0.0 if line["kind"] == "linear" else size[name], size[name]) for name, line in net["lines"].items()}
    steps = _steps_of(net)
    for t in steps:
        available, demand = _on_step(net, t)
        there = {name: line for name, line in net["lines"].items() if units.get(name, 1) > 0 and available[name] > 0.0}
        hours = 1.0 / len(steps)
        supply = {n: (column(net["cost"][n] * hours, 0.0, net["size"][n]), column(LAST_RESORT * hours, 0.0, 2000.0)) for n in net["nodes"]}
        overload = {(name, sign): column(PENALTY * hours, 0.0, inf) for name, line in there.items() if line["protected"] for sign in (1.0, -1.0)}
        link = {name: column(0.0, -inf, inf) for name, line in there.items() if line["link"]}
        for name, at in link.items():
            for sign in (1.0, -1.0):
                row(-inf, 0.0, {at: sign, capacity[name]: -1.0})
        for failing, share in [(None, 0.0), *(outage for outage in _checked(net, available) if outage[0] in there)]:
            left = {name: 1.0 - share if name == failing else 1.0 for name in there}
            flow, angle = {name: at for name, at in link.items()}, {n: column(0.0, -inf, inf) for n in net["nodes"]}
            for name, line in there.items():
                if line["link"] or left[name] == 0.0:
                    continue
                flow[name] = column(0.0, -inf, inf)
                susceptance = left[name] * 100.0 / line["x"]
                row(0.0, 0.0, {flow[name]: 1.0, angle[line["ends"][0]]: -susceptance, angle[line["ends"][1]]: susceptance})
                for sign in (1.0, -1.0):
                    if failing is None:
                        row(-inf, 0.0, {flow[name]: sign, capacity[name]: -available[name]})
                    elif line["protected"]:
                        row(-inf, 0.0, {flow[name]: sign, overload[name, sign]: -1.0, capacity[name]: -left[name] * available[name] * line["ratio"]})
            for n in net["nodes"]:
                terms = dict.fromkeys(supply[n], 1.0)
                terms |= {at: left[name] * (-1.0 if there[name]["ends"][0] == n else 1.0) for name, at in flow.items() if n in there[name]["ends"] and there[name]["link"]}
                terms |= {at: -1.0 if there[name]["ends"][0] == n else 1.0 for name, at in flow.items() if n in there[name]["ends"] and not there[name]["link"]}
                row(demand[n], demand[n], terms)
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    return h.getInfo().objective_function_value


@functools.lru_cache(maxsize=None)
def _every_set(seed: int) -> dict[tuple[int, ...], float]:
    """``{units of the whole lines, by name: least cost}``."""
    net = _network(seed)
    whole = [name for name, line in sorted(net["lines"].items()) if line["kind"] in WHOLE]
    return {units: _least_cost(net, dict(zip(whole, units))) for units in itertools.product(*(range(net["lines"][name]["units"] + 1) for name in whole))}


class _Solution:
    """What FlexTool decided: MW of the lines, units and overloads."""

    def __init__(self, step, seeds: tuple[int, ...]) -> None:
        self.lines = {name: line for seed in seeds for name, line in _network(seed)["lines"].items()}
        size = dict(utf8(step.flex_data.p_unitsize.frame).select("p", "value").iter_rows())
        units = {name: 0.0 if line["kind"] == "new" else float(line["units"]) for name, line in self.lines.items()}
        for family, sign in (("v_invest_p", 1.0), ("v_divest_p", -1.0)):
            for p, v in utf8(step.solution.value(family)).select("p", "value").iter_rows():
                units[p] += sign * v
        self.capacity = {name: line["mw"] * units[name] for name, line in self.lines.items()}
        self.units = units
        self.flow: dict[tuple[str, str], float] = {}
        for family, sign in (("v_flow", 1.0), ("v_flow_back", -1.0)):
            for p, s, k, t, v in utf8(step.solution.value(family)).select("p", "source", "sink", "t", "value").iter_rows():
                way = -1.0 if p in self.lines and [s, k] != self.lines[p]["ends"] else 1.0
                self.flow[p, t] = self.flow.get((p, t), 0.0) + sign * way * v * size[p]
        self.overload: dict[tuple[str, str], float] = {}
        for side in ("forward", "back"):
            for p, t, v in utf8(step.solution.value(f"vq_n_1_overload_{side}")).select("p", "t", "value").iter_rows():
                self.overload[p, t] = self.overload.get((p, t), 0.0) + v

    def cost(self, net: dict) -> float:
        steps = _steps_of(net)
        running = sum(self.flow[f"{n}u", t] * net["cost"][n] + self.flow[f"{n}x", t] * LAST_RESORT for n in net["nodes"] for t in steps)
        return (running + PENALTY * sum(self.overload.get((name, t), 0.0) for name in net["lines"] for t in steps)) / len(steps) + sum(
            self.capacity[name] * line["rate"] for name, line in net["lines"].items())


@random_models
@METHODS
def test_the_optimum_is_that_of_the_best_set(tmp_path_factory, method, series) -> None:
    seeds = of_series(SEEDS, series)
    step = _solved(tmp_path_factory, seeds, method)
    found = _Solution(step, seeds)
    built = left_out = overloaded = 0
    for seed in seeds:
        if seed % 3 == 2:
            continue
        net = _network(seed)
        cost_of = _every_set(seed)
        whole = {name: round(found.units[name]) for name, line in sorted(net["lines"].items()) if line["kind"] in WHOLE}
        assert found.cost(net) == pytest.approx(min(cost_of.values()), rel=1e-6), seed
        assert cost_of[tuple(whole.values())] == pytest.approx(min(cost_of.values()), rel=1e-6), seed
        built += sum(n > 0 for n in whole.values())
        left_out += sum(n == 0 for n in whole.values())
        overloaded += any(found.overload.get((name, t), 0.0) > 1e-3 for name in net["lines"] for t in STEPS)
    assert series != USUAL or built > 8 and left_out > 8 and overloaded > 0, (built, left_out, overloaded)


@random_models
def test_repeated_solves_cost_what_one_solve_costs(tmp_path_factory, series) -> None:
    every, some = (_solved(tmp_path_factory, of_series(SEEDS, series), method) for method in ("all_constraints", "violated_constraints"))
    assert some.obj == pytest.approx(every.obj, rel=1e-7)
    assert every.flex_data.n_1_rows is None and some.flex_data.n_1_rows.height > 0


def _start_ups(seeds: tuple[int, ...]) -> list:
    """Two units at each node, each off or at half of its size or more."""
    return [["unit", f"{n}u", key, b64(value)] for seed in seeds for net in [_network(seed)] for n in net["nodes"] for key, value in (
        ("existing", 2.0), ("virtual_unitsize", net["size"][n] / 2.0), ("startup_method", "integer"), ("startup_cost", 5.0),
        ("conversion_method", "min_load_efficiency"), ("min_load", 0.5), ("efficiency_at_min_load", 1.0), ("efficiency", 1.0))]


@random_models
def test_units_that_start_up_beside_lines_in_whole_units(tmp_path_factory, series) -> None:
    """Two units at each node, each off or at half of its size or more: the integers of both kinds in one problem."""
    seeds = of_series(SEEDS[:3], series)
    units = _start_ups(seeds)
    every, some = (_solved(tmp_path_factory, seeds, method, units) for method in ("all_constraints", "violated_constraints"))
    assert some.obj == pytest.approx(every.obj, rel=1e-7)
    assert series != USUAL or some.obj > _solved(tmp_path_factory, seeds).obj * (1.0 + 1e-6)
    assert some.flex_data.n_1_rows.height > 0


@random_models
def test_the_search_stops_at_first_solutions_whatever_the_user_accepts(tmp_path_factory, monkeypatch, series) -> None:
    """Of a problem with lines and start-ups the search for rows leaves the start-ups out **and** stops at the first solution.  FLEXTOOL_ACCEPT_NEAR_OPTIMAL=0 is a
    rule for results, and a first solution is none: the search goes on with it, and the result is optimal."""
    seen, real, line = [], LpSolver.solve, LpSolver._solver_args_line

    def solve(self, data, settings):
        outcome = real(self, data, settings)
        seen.append((settings.first_solution, outcome.relaxed, outcome.acceptance.accepted, outcome.acceptance.model_status))
        return outcome

    def args(self, pb, settings, commercial, own):
        assert (own.get("mip_max_improving_sols"), own.get("solver")) == ((1 if settings.first_solution else None), "ipm" if settings.relax_integers else None)
        return line(self, pb, settings, commercial, own)

    seeds = of_series(SEEDS[:3], series)
    every = _solved(tmp_path_factory, seeds, "all_constraints", _start_ups(seeds))
    monkeypatch.setattr(LpSolver, "solve", solve)
    monkeypatch.setattr(LpSolver, "_solver_args_line", args)
    monkeypatch.setenv("FLEXTOOL_ACCEPT_NEAR_OPTIMAL", "0")
    # In a cache of its own: the run must not be that of another test.
    monkeypatch.setitem(globals(), "_RUNS", RunCache())
    some = _solved(tmp_path_factory, seeds, "violated_constraints", _start_ups(seeds))
    firsts = [entry for entry in seen if entry[0]]
    assert all(entry[1:3] == (True, True) for entry in firsts)
    assert series != USUAL or len(firsts) > 1 and "kSolutionLimit" in {entry[3] for entry in firsts}
    assert some.obj == pytest.approx(every.obj, rel=1e-7)


@random_models
@METHODS
def test_the_report_is_that_of_the_network_that_was_built(tmp_path_factory, method, series) -> None:
    """The flows after every outage of the network that is there, by a power flow each, also of those that the solve did not check: loading, overload and lost MW."""
    seeds = of_series(SEEDS, series)
    step = _solved(tmp_path_factory, seeds, method)
    d, found, steps = step.flex_data, _Solution(step, seeds), Steps(step.flex_data, None)
    report = {(p, t): (abs(flow) / rating, over) for p, t, flow, rating, over in line_report(d, step.solution, steps).select(
        "connection", "time", "flow_after", "rating_after", "overload").iter_rows() if rating > 1e-3}
    lost = {(o, t): mw for o, t, mw in lost_report(d, step.solution, steps).select("outage", "time", "lost").iter_rows()}
    expected, expected_lost = {}, {}
    for seed in (s for s in seeds if s % 3 == 0):
        net = _network(seed)
        for t in STEPS:
            there = {name: {**line, "left": 1.0} for name, line in net["lines"].items() if line["available"][t] > 0.0 and found.capacity[name] > 1e-6 or line["kind"] == "linear" and line["available"][t] > 0.0}
            ac = {name: line for name, line in there.items() if not line["link"]}
            injected = np.array([found.flow[f"{n}u", t] + found.flow[f"{n}x", t] - net["demand"][n][t] for n in net["nodes"]])
            for name, line in there.items():
                if line["link"]:
                    for end, sign in zip(line["ends"], (-1.0, 1.0)):
                        injected[net["nodes"].index(end)] += sign * found.flow[name, t]
            assert _flows(ac, net["nodes"], injected) == {name: pytest.approx(found.flow[name, t], abs=1e-3) for name in ac}, (seed, t)
            for failing, share, outage in ((name, share, name + end) for name, line in there.items() for end, share in _shares(line, line["available"][t]).items()):
                line = there[failing]
                if (share == 1.0 or line["link"]) and not _joined(*line["ends"], [x["ends"] for name, x in ac.items() if name != failing]):
                    expected_lost[outage, t] = pytest.approx(share * abs(found.flow[failing, t]), abs=1e-3)
                    continue
                after = injected.copy()
                if line["link"]:
                    for end, sign in zip(line["ends"], (1.0, -1.0)):
                        after[net["nodes"].index(end)] += sign * share * found.flow[failing, t]
                left = {name: {**x, "left": 1.0 - share if name == failing else 1.0} for name, x in ac.items() if name != failing or share < 1.0}
                # Where all circuits are an outage that leaves the network of the lines that exist whole, that of one is there for the line itself only.
                itself = share < 1.0 and "__all_circuits" in _shares(line, line["available"][t]) and _joined(*line["ends"], [
                    x["ends"] for name, x in net["lines"].items() if name != failing and not x["link"] and x["kind"] != "new" and x["available"][t] > 0.0])
                for name, mw in _flows(left, net["nodes"], after).items():
                    rating = left[name]["left"] * found.capacity[name] * left[name]["available"][t] * left[name]["ratio"]
                    if left[name]["protected"] and rating > 1e-3 and (name == failing or not itself):
                        full, over = expected.get((name, t), (0.0, 0.0))
                        expected[name, t] = max(full, abs(mw) / rating), max(over, abs(mw) - rating)
    names_there = {name for seed in seeds if seed % 3 == 0 for name in _network(seed)["lines"]}
    assert {k: v for k, v in lost.items() if k[0].removesuffix("__all_circuits") in names_there} == expected_lost
    assert {k: v for k, v in report.items() if k in expected} == {
        k: (pytest.approx(full, abs=1e-4), pytest.approx(over, abs=2e-3)) for k, (full, over) in expected.items()}
    assert series != USUAL or len(expected) > 20 and len(expected_lost) > 2


@random_models
def test_relaxed_integers_give_a_lower_bound(tmp_path_factory, series) -> None:
    seeds = of_series(SEEDS, series)
    whole, relaxed = _solved(tmp_path_factory, seeds), _solved(tmp_path_factory, seeds, extra=[["solve", SOLVE, "reduce_network_detail_method", b64("whole_units")]])
    costs = [[_Solution(step, seeds).cost(_network(seed)) for seed in seeds if seed % 3 != 2] for step in (relaxed, whole)]
    assert all(low <= high * (1.0 + 1e-6) for low, high in zip(*costs))
    assert series != USUAL or sum(low < high * (1.0 - 1e-4) for low, high in zip(*costs)) > 2


def test_the_networks_have_what_they_are_made_for() -> None:
    """New and retirable lines, of several circuits, between the areas and inside them, a link, steps in which a line is out."""
    lines = [line for seed in SEEDS for line in _network(seed)["lines"].values()]
    kinds = pl.Series([line["kind"] for line in lines]).value_counts()
    assert dict(kinds.iter_rows())["new"] > 14 and dict(kinds.iter_rows())["old"] > 8 and dict(kinds.iter_rows())["linear"] > 2
    assert sum(line["units"] == 2 and line["kind"] == "old" for line in lines) > 2 and sum(line["link"] for line in lines) > 3
    assert sum(0.0 in line["available"].values() for line in lines) > 3
