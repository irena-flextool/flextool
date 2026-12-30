"""AC lines in whole units against every set of lines that can be built: each set has a power flow of its own, without any bound M.

FlexTool decides in one integer problem which lines are in the network (``v_line_in_service``).  Here each random network is solved once for every number
of units of its whole lines, as a linear program with the angles of the lines that are there, and the cheapest of them is the optimum.

The networks (4 to 6 nodes, often of several parts that only new lines can join) have lines of five kinds: *fixed*; *new* in one whole unit; *old*, of
one or two whole units that can be retired; *linear_new* and *linear_old*, of any size.  Some lines are out of service in a step (``availability`` 0),
some have more than their capacity in it (above 1).  A *linear* line is in the network at any size, also at 0, in both models.

A second set of networks (``HARD``) has long lines, 0.3 to 1.3 rad each, so that the angles of several parts together go far beyond ± π, the bound of the
angles, which this model has too; and *renewed* lines: ``cumulative_limits`` of two units, of which one exists and ends its life after the first of two
periods.  The solve decides in the first only, where the unit that exists can be retired and up to two are built that stay.
"""
from __future__ import annotations

import itertools
import math
import random

import highspy
import numpy as np
import polars as pl
import pytest

from tests._random_seeds import USUAL, kind_of, of_series, random_models
from tests.engine._unit_db import RunCache, b64, utf8
from tests.model._n_1_db import SOLVE, STEPS, by_index, names
from tests.model.test_n_1_random_networks import _flows

pytestmark = pytest.mark.solver

_RUNS = RunCache()
SEEDS = range(24)
HARD = range(1000, 1016)
PERIODS = ("p2020", "p2025")
KINDS = ("fixed", "new", "new", "old", "linear_new", "linear_old")
#: Every node has a unit at this cost beside its own, so that no load is shed.
LAST_RESORT = 300.0
WHOLE = ("new", "old", "renewed")
#: Of a line, CUR/kW per year for one CUR/MW per hour.
PER_YEAR = 8.76


def _network(seed: int) -> dict:
    rng, hard = random.Random(seed), kind_of(seed) in HARD
    nodes = [f"s{seed}n{i}" for i in range(rng.randint(5, 8) if hard else rng.randint(4, 6))]
    pairs = [(nodes[i], nodes[rng.randrange(i)]) for i in range(1, len(nodes))]
    pairs += [tuple(rng.sample(nodes, 2)) for _ in range(rng.randint(1, 2) if hard else rng.randint(2, 4))]
    lines = {}
    for i, ends in enumerate(pairs):
        kind = rng.choice(("fixed", "fixed", "fixed", "new", "old", "renewed", "renewed") if hard else KINDS)
        units = rng.choice((1, 2)) if kind == "old" else 1
        lines[f"s{seed}l{i}"] = {
            "ends": rng.sample(ends, 2), "x": round(rng.uniform(0.05, 0.4), 3), "kind": kind, "units": units,
            "mw": round(rng.uniform(40.0, 120.0) / units, 1), "rate": round(rng.uniform(1.0, 30.0), 2),
            "available": {t: 0.0 if rng.random() < 0.15 else round(rng.uniform(0.7, 1.2), 2) for t in STEPS}}
        if hard:
            line = lines[f"s{seed}l{i}"]
            line["x"] = round(rng.uniform(0.3, 1.3) * 100.0 / (line["mw"] * units), 3)
    return {"nodes": nodes, "lines": lines,
            "cost": {n: round(rng.uniform(10.0, 90.0), 2) for n in nodes},
            "size": {n: round(rng.uniform(80.0, 250.0), 1) for n in nodes},
            "demand": {n: {t: round(rng.uniform(0.0, 130.0), 1) for t in STEPS} for n in nodes}}


def _database(networks: list[dict], extra: list, periods: tuple[str, ...] = PERIODS[:1]) -> tuple[list, list]:
    ents: list = []
    vals: list = [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 2.0]]}, "map")],
                  ["solve", SOLVE, "solver_mip_gap", b64(0.0)], *extra]
    vals += [["solve", SOLVE, name, names(["p2020"])] for name in ("invest_periods", "realized_invest_periods")]
    if len(periods) > 1:
        vals += [["solve", SOLVE, "realized_periods", names(list(periods))], ["solve", SOLVE, "period_timeset", by_index("period", dict.fromkeys(periods, "2day"))],
                 ["solve", SOLVE, "years_represented", by_index("period", dict.fromkeys(periods, 5.0))]]
    for k, net in enumerate(networks):
        ents.append(["group", f"g{k}", None])
        vals.append(["group", f"g{k}", "transfer_method", b64("dc_power_flow_n_0")])
        for n in net["nodes"]:
            ents += [["node", n, None], ["group__node", [f"g{k}", n], None]]
            vals += [["node", n, "node_type", b64("balance")], ["node", n, "penalty_up", b64(1e4)], ["node", n, "penalty_down", b64(1e4)],
                     ["node", n, "inflow", by_index("time", {t: -v for t, v in net["demand"][n].items()})]]
            for unit, size, cost in ((f"{n}u", net["size"][n], net["cost"][n]), (f"{n}x", 2000.0, LAST_RESORT)):
                ents += [["unit", unit, None], ["unit__outputNode", [unit, n], None]]
                vals += [["unit", unit, "existing", b64(size)], ["unit", unit, "conversion_method", b64("none")],
                         ["unit__outputNode", [unit, n], "other_operational_cost", b64(cost)]]
        for name, line in net["lines"].items():
            ents += [["connection", name, None], ["connection__node__node", [name, *line["ends"]], None]]
            kind = line["kind"]
            values = {"reactance": line["x"], "virtual_unitsize": line["mw"], "fixed_cost": line["rate"] * PER_YEAR,
                      "invest_cost": 0.0, "discount_rate": 0.0, "lifetime_technical": 40.0,
                      "invest_method": {"fixed": "not_allowed", "new": "invest_no_limit", "linear_new": "invest_total", "renewed": "cumulative_limits"}.get(kind, "retire_no_limit"),
                      "capacity_integrality_method": "integer" if kind in ("new", "old", "renewed") else "linear"}
            values |= {"existing": float(line["units"])} if kind in ("fixed", "old", "linear_old") else {}
            values |= {"invest_max_total": line["mw"]} if kind == "linear_new" else {}
            if kind == "renewed":
                values |= {"existing": 1.0, "cumulative_max_capacity": 2.0 * line["mw"], "lifetime_method": "reinvest_choice", "age_at_model_start": 35.0}
            vals += [["connection", name, key, b64(value)] for key, value in values.items()]
            vals.append(["connection", name, "availability", by_index("time", line["available"])])
    return ents, vals


def _least_cost(net: dict, units: dict[str, int], references: "set[str] | None" = None) -> float:
    """The least cost per hour of the network with *units* of its whole lines; the mean of the two steps, and of the lines what they have.  With
    *references* the angles are within ± π, and 0 at these nodes."""
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    inf = highspy.kHighsInf

    def column(cost: float, low: float, high: float) -> int:
        h.addCol(cost, low, high, 0, [], [])
        return h.getNumCol() - 1

    def row(low: float, high: float, terms: dict[int, float]) -> None:
        h.addRow(low, high, len(terms), list(terms), list(terms.values()))

    capacity = {}
    for name, line in net["lines"].items():
        fixed = line["mw"] * units[name] if name in units else line["mw"]
        capacity[name] = column(line["rate"], fixed if line["kind"] in ("fixed", *WHOLE) else 0.0, fixed)
    there = {name: line for name, line in net["lines"].items() if units.get(name, 1) > 0}
    for t in STEPS:
        lines = {name: line for name, line in there.items() if line["available"][t] > 0.0}
        supply = {n: (column(net["cost"][n] / 2, 0.0, net["size"][n]), column(LAST_RESORT / 2, 0.0, 2000.0)) for n in net["nodes"]}
        most = {n: inf if references is None else 0.0 if n in references else math.pi for n in net["nodes"]}
        angle = {n: column(0.0, -most[n], most[n]) for n in net["nodes"]}
        flow = {name: column(0.0, -inf, inf) for name in lines}
        for name, line in lines.items():
            susceptance = 100.0 / line["x"]
            row(0.0, 0.0, {flow[name]: 1.0, angle[line["ends"][0]]: -susceptance, angle[line["ends"][1]]: susceptance})
            for sign in (1.0, -1.0):
                row(-inf, 0.0, {flow[name]: sign, capacity[name]: -line["available"][t]})
        for n in net["nodes"]:
            terms = dict.fromkeys(supply[n], 1.0)
            terms |= {flow[name]: -1.0 if line["ends"][0] == n else 1.0 for name, line in lines.items() if n in line["ends"]}
            row(net["demand"][n][t], net["demand"][n][t], terms)
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    return h.getInfo().objective_function_value


def _every_set(net: dict) -> dict[tuple[int, ...], float]:
    """``{units of the whole lines, by name: least cost}``."""
    whole = [name for name, line in sorted(net["lines"].items()) if line["kind"] in ("new", "old")]
    return {units: _least_cost(net, dict(zip(whole, units)))
            for units in itertools.product(*(range(net["lines"][name]["units"] + 1) for name in whole))}


def _solved(tmp_path_factory, seeds: tuple[int, ...], extra=()):
    ents, vals = _database([_network(seed) for seed in seeds], list(extra))
    return next(iter(_RUNS.get(tmp_path_factory, alt="lis_random", base_chain=["init"], entities=ents, values=vals)[0].values()))


def _capacity(step, seeds: tuple[int, ...]) -> dict[str, float]:
    """``{line: MW}`` after the decisions of the solve."""
    changes = {}
    for family, sign in (("v_invest_p", 1.0), ("v_divest_p", -1.0)):
        for p, v in utf8(step.solution.value(family)).select("p", "value").iter_rows():
            changes[p] = changes.get(p, 0.0) + sign * v
    lines = {name: line for seed in seeds for name, line in _network(seed)["lines"].items()}
    return {name: line["mw"] * ((0 if line["kind"] in ("new", "linear_new") else line["units"]) + changes.get(name, 0.0)) for name, line in lines.items()}


def _output(step, seeds: tuple[int, ...], period: str = PERIODS[0]) -> dict[tuple[str, str], float]:
    """``{(unit or line, step): MW}`` in the *period*; of a line from the first node of the database to the second."""
    ends = {name: tuple(line["ends"]) for seed in seeds for name, line in _network(seed)["lines"].items()}
    size = {p: v for p, v in utf8(step.flex_data.p_unitsize.frame).select("p", "value").iter_rows()}
    out: dict[tuple[str, str], float] = {}
    for family, sign in (("v_flow", 1.0), ("v_flow_back", -1.0)):
        for p, s, k, t, v in utf8(step.solution.value(family)).filter(pl.col("d") == period).select(
                "p", "source", "sink", "t", "value").iter_rows():
            out[p, t] = out.get((p, t), 0.0) + sign * v * size[p] * (-1.0 if p in ends and (s, k) != ends[p] else 1.0)
    return out


def _cost(net: dict, output: dict, capacity: dict[str, float]) -> float:
    return (sum(output[f"{n}u", t] * net["cost"][n] + output[f"{n}x", t] * LAST_RESORT for n in net["nodes"] for t in STEPS) / 2
            + sum(capacity[name] * line["rate"] for name, line in net["lines"].items()))


@random_models
def test_the_optimum_is_that_of_the_best_set(tmp_path_factory, series) -> None:
    seeds = of_series(SEEDS, series)
    step = _solved(tmp_path_factory, seeds)
    capacity, output = _capacity(step, seeds), _output(step, seeds)
    built = left_out = many = 0
    for seed in seeds:
        net = _network(seed)
        cost_of = _every_set(net)
        assert _cost(net, output, capacity) == pytest.approx(min(cost_of.values()), rel=1e-6), seed
        whole = {name: round(capacity[name] / line["mw"]) for name, line in sorted(net["lines"].items()) if line["kind"] in ("new", "old")}
        assert cost_of[tuple(whole.values())] == pytest.approx(min(cost_of.values()), rel=1e-6), seed
        built += sum(n > 0 for n in whole.values())
        left_out += sum(n == 0 for n in whole.values())
        many += len(cost_of) >= 8
    assert series != USUAL or built > 15 and left_out > 15 and many > 5, (built, left_out, many)


@random_models
def test_the_flows_are_those_of_the_lines_in_service(tmp_path_factory, series) -> None:
    """The power flow of the units' output and the demand in the network of the lines that are there."""
    seeds = of_series(SEEDS, series)
    step = _solved(tmp_path_factory, seeds)
    capacity, output = _capacity(step, seeds), _output(step, seeds)
    for seed in seeds:
        net = _network(seed)
        for t in STEPS:
            lines = {name: {**line, "left": 1.0} for name, line in net["lines"].items() if line["available"][t] > 0.0
                     and (line["kind"] not in ("new", "old") or capacity[name] > 1e-6)}
            injected = np.array([output[f"{n}u", t] + output[f"{n}x", t] - net["demand"][n][t] for n in net["nodes"]])
            expected = _flows(lines, net["nodes"], injected) if lines else {}
            assert {name: output[name, t] for name in net["lines"]} == {
                name: pytest.approx(expected.get(name, 0.0), abs=1e-3) for name in net["lines"]}, (seed, t)


@random_models
def test_relaxed_integers_give_a_lower_bound(tmp_path_factory, series) -> None:
    seeds = of_series(SEEDS, series)
    whole, relaxed = _solved(tmp_path_factory, seeds), _solved(tmp_path_factory, seeds, [["solve", SOLVE, "reduce_network_detail_method", b64("whole_units")]])
    costs = [[_cost(_network(seed), _output(step, seeds), _capacity(step, seeds)) for seed in seeds] for step in (relaxed, whole)]
    assert all(low <= high * (1.0 + 1e-6) for low, high in zip(*costs))
    assert series != USUAL or sum(low < high * (1.0 - 1e-4) for low, high in zip(*costs)) > 5


def _plans(line: dict) -> list[tuple[int, int]]:
    """``(units in p2020, units in p2025)`` of every plan of a whole line; a *renewed* one can keep its unit through p2020 and builds up to two in all."""
    if line["kind"] != "renewed":
        return [(n, n) for n in range(line["units"] + 1)]
    return [(kept + built, built) for kept in (0, 1) for built in range(3) if kept + built <= 2]


@random_models
def test_long_lines_and_lines_that_are_built_again(tmp_path_factory, series) -> None:
    """The cost of both periods against that of every set of plans: a power flow of each period with the angles within ± π."""
    seeds = of_series(HARD, series)
    ents, vals = _database([_network(seed) for seed in seeds], [], PERIODS)
    step = next(iter(_RUNS.get(tmp_path_factory, alt="lis_random", base_chain=["init"], entities=ents, values=vals)[0].values()))
    references = set(utf8(step.flex_data.node_reference_angle)["n"].to_list())
    changes = {family: {(p, d): v for p, d, v in utf8(step.solution.value(family)).select("p", "d", "value").iter_rows()}
               for family in ("v_invest_p", "v_divest_p")}
    outputs = {d: _output(step, seeds, d) for d in PERIODS}
    again = beyond = 0
    for seed in seeds:
        net = _network(seed)
        whole = {name: line for name, line in sorted(net["lines"].items()) if line["kind"] in WHOLE}
        found: dict[tuple[int, ...], float] = {}

        def cost(units: tuple[int, ...]) -> float:
            if units not in found:
                found[units] = _least_cost(net, dict(zip(whole, units)), references)
            return found[units]

        least = min(sum(cost(tuple(units[k] for units in plan)) for k in (0, 1)) for plan in itertools.product(*map(_plans, whole.values())))
        total = 0.0
        for k, d in enumerate(PERIODS):
            capacity = {}
            for name, line in net["lines"].items():
                built, gone = (changes[family].get((name, PERIODS[0]), 0.0) for family in ("v_invest_p", "v_divest_p"))
                there = 0.0 if line["kind"] == "new" or (line["kind"] == "renewed" and k) else line["units"] - gone
                capacity[name] = line["mw"] * (there + built)
                again += k and line["kind"] == "renewed" and built > 1.5
            total += _cost(net, outputs[d], capacity)
        assert total == pytest.approx(least, rel=1e-6), seed
        beyond += sum(line["x"] * line["mw"] * line["units"] / 100.0 for line in net["lines"].values()) > math.pi
    assert series != USUAL or again > 5 and beyond > 10, (again, beyond)
