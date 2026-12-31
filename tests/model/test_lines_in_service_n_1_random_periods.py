"""The check of ``test_lines_in_service_n_1_random`` over two periods, with lines whose life ends between them.

Networks of two or three areas; half of the lines are protected, and most have a DC link.  Two circuits fail together (*whole_flow*) or one at a time.  A *new* line can last for one period, and
be built again for the second one.  A line *ends*: it exists in the first period, in which it can be retired, and the solve can build it, one or two units of
it, for the second.  Then nothing of it is there before the solve decides: it is a new line, whose circuits fail one at a time and all at once.

The periods have the same demand and other costs.  Each has the costs of every set of lines by itself (:func:`_in_period`); the least cost of both is that over
the pairs of sets that can follow each other.

Networks 561 and 502 are of the review of N-1 security with lines in whole units: in 561 a retirement left a line alone that carried power, in 502 a factor of 1e-5
was lost.
"""
from __future__ import annotations

import functools
import itertools
import random

import pytest

from tests._random_seeds import USUAL, kind_of, of_series, random_models
from tests.engine._unit_db import RunCache, b64, utf8
from tests.model._n_1_db import SOLVE, STEPS, by_index, names
from tests.model.test_lines_in_service_n_1_random import LAST_RESORT, METHODS, PENALTY, WHOLE, _database, _least_cost, _steps_of

pytestmark = pytest.mark.solver

_RUNS = RunCache()
PERIODS = ("p2020", "p2025")
#: ``{seed: options}``
NETWORKS = {561: {}, 502: {}, **{seed: {"ends": 0.4, "link": 1.0} for seed in (6, 18, 33)}}
SOLVE_VALUES = [["solve", SOLVE, "realized_periods", names(list(PERIODS))], ["solve", SOLVE, "solve_mode", b64("single_solve")],
                ["solve", SOLVE, "period_timeset", by_index("period", dict.fromkeys(PERIODS, "2day"))],
                ["solve", SOLVE, "years_represented", by_index("period", dict.fromkeys(PERIODS, 5.0))]]


@functools.lru_cache(maxsize=None)
def _network(seed: int) -> dict:
    ends, with_link = (NETWORKS[kind_of(seed)].get(key, default) for key, default in (("ends", 0.0), ("link", 0.5)))
    rng = random.Random(seed)
    areas = [[f"r{seed}{side}{i}" for i in range(rng.randint(2, 3))] for side in ("abc" if ends == 0.0 else "ab")]
    nodes = sum(areas, [])
    pairs = []
    for area in areas:
        pairs += [((area[i], area[i - 1]), rng.choice(("fixed", "fixed", "old"))) for i in range(1, len(area))]
        pairs += [(tuple(rng.sample(area, 2)), rng.choice(("fixed", "new", "old", "fixed"))) for _ in range(rng.randint(1, 2))]
    pairs += [((rng.choice(areas[0]), rng.choice(areas[1])), kind) for kind in ("new", rng.choice(("new", "old", "fixed")), *(["new"] if rng.random() < 0.3 else []))]
    if len(areas) == 3:
        pairs += [((rng.choice(areas[i]), rng.choice(areas[2])), rng.choice(("new", "new", "old"))) for i in (0, 1)]
    lines, whole = {}, 0
    for i, (at, kind) in enumerate(pairs):
        if kind in WHOLE and (whole := whole + 1) > 5:
            kind = "fixed"
        units = rng.choice((1, 1, 2)) if kind in ("old", "fixed") else 1
        together = units == 2 and rng.random() < 0.5
        lines[f"r{seed}l{i}"] = {
            "ends": rng.sample(at, 2), "x": round(rng.uniform(0.05, 0.4), 3), "kind": kind, "units": units, "mw": round(rng.uniform(40.0, 120.0) / units, 1),
            "rate": round(rng.uniform(1.0, 25.0), 2), "ratio": round(rng.uniform(1.0, 1.4), 2), "protected": rng.random() < 0.5, "link": False, "together": together,
            "one_period": kind == "new" and rng.random() < 0.3, "available": {t: 0.0 if rng.random() < 0.08 else round(rng.uniform(0.7, 1.1), 2) for t in STEPS}}
    if rng.random() < with_link:
        lines[f"r{seed}dc"] = {"ends": rng.sample(nodes, 2), "x": None, "kind": "fixed", "units": 2, "mw": round(rng.uniform(10.0, 40.0), 1), "rate": 1.0, "ratio": 1.0,
                               "protected": False, "link": True, "together": rng.random() < 0.5, "one_period": False, "available": dict.fromkeys(STEPS, 1.0)}
    coarse = {0: set(), 1: set(nodes), 2: {n for n in nodes if rng.random() < 0.6}}[seed % 3]
    net = {"nodes": nodes, "lines": lines, "coarse": coarse,
           "cost": {n: {d: round(rng.uniform(10.0, 90.0), 2) for d in PERIODS} for n in nodes}, "size": {n: round(rng.uniform(80.0, 250.0), 1) for n in nodes},
           "demand": {n: {t: round(rng.uniform(0.0, 120.0), 1) for t in STEPS} for n in nodes}}
    for line in lines.values():
        if line["kind"] == "fixed" and not line["link"] and rng.random() < ends:
            line["kind"] = "ends"
        line["values"] = {}
        if line["one_period"] or line["kind"] == "ends":
            line["values"] |= {"lifetime_technical": 5.0, "lifetime_method": "reinvest_choice"}
        if line["kind"] == "ends":
            most = line["units"] * line["mw"]
            line["values"] |= {"invest_method": "cumulative_limits", "cumulative_max_capacity": most, "capacity_integrality_method": "integer"}
    return net


def _in_period(net: dict, d: str) -> dict:
    """The network as one of a single period: a line that *ends* is an old one in the first period and a new one, with the circuits that it had, in the second."""
    def line_of(line: dict) -> dict:
        if line["kind"] != "ends":
            return line
        return {**line, "kind": "old"} if d == PERIODS[0] else {**line, "kind": "new", "was_there": True}

    return {**net, "cost": {n: cost[d] for n, cost in net["cost"].items()}, "lines": {name: line_of(line) for name, line in net["lines"].items()}}


@functools.lru_cache(maxsize=None)
def _every_set(seed: int, d: str) -> dict[tuple[int, ...], float]:
    """``{units of the lines in whole units, by name: least cost of the period}``."""
    net = _in_period(_network(seed), d)
    choices = [range(line["units"] + 1) for _name, line in _decided(seed)]
    return {units: _least_cost(net, {name: n for (name, _line), n in zip(_decided(seed), units)}) for units in itertools.product(*choices)}


def _decided(seed: int) -> list[tuple[str, dict]]:
    return [(name, line) for name, line in sorted(_network(seed)["lines"].items()) if line["kind"] in (*WHOLE, "ends")]


def _can_follow(seed: int, first: tuple[int, ...], second: tuple[int, ...]) -> bool:
    """A new line stays unless it lasts for one period, an old one that is retired does not come back, one that ends can be built again."""
    return all(line["kind"] == "ends" or line["one_period"] or (a <= b if line["kind"] == "new" else a >= b)
               for (_name, line), a, b in zip(_decided(seed), first, second))


def _solved(tmp_path_factory, seeds: tuple[int, ...], method: str):
    ents, vals = _database([_network(seed) for seed in seeds], method, SOLVE_VALUES, PERIODS)
    return next(iter(_RUNS.get(tmp_path_factory, alt="lis_n1_periods", base_chain=["init"], entities=ents, values=vals)[0].values()))


def _units(step, seed: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """What the solve has in service of the lines in whole units in each period."""
    changes = {}
    for family, sign in (("v_invest_p", 1.0), ("v_divest_p", -1.0)):
        for p, d, v in utf8(step.solution.value(family)).select("p", "d", "value").iter_rows():
            changes[p, d] = changes.get((p, d), 0.0) + sign * v
    first, second = [], []
    for name, line in _decided(seed):
        before = 0 if line["kind"] == "new" else line["units"]
        built, again = (round(changes.get((name, d), 0.0)) for d in PERIODS)
        first.append(before + built)
        second.append(again + (0 if line["one_period"] or line["kind"] == "ends" else before + built))
    return tuple(first), tuple(second)


def _cost(step, seed: int) -> float:
    """The cost of the network in both periods per hour, from the flows, the overloads and the units."""
    net = _network(seed)
    size = dict(utf8(step.flex_data.p_unitsize.frame).select("p", "value").iter_rows())
    steps = _steps_of(net)
    cost = 0.0
    for p, d, t, v in utf8(step.solution.value("v_flow")).select("p", "d", "t", "value").iter_rows():
        if (p[:-1] in net["nodes"]) and t in steps:
            cost += v * size[p] * (net["cost"][p[:-1]][d] if p[-1] == "u" else LAST_RESORT) / len(steps)
    for side in ("forward", "back"):
        for p, t, v in utf8(step.solution.value(f"vq_n_1_overload_{side}")).select("p", "t", "value").iter_rows():
            cost += PENALTY * v / len(steps) if p in net["lines"] and t in steps else 0.0
    for units in _units(step, seed):
        in_whole = {name: n for (name, _line), n in zip(_decided(seed), units)}
        cost += sum(line["rate"] * line["mw"] * in_whole.get(name, line["units"]) for name, line in net["lines"].items())
    return cost


@random_models
@METHODS
def test_the_optimum_is_that_of_the_best_sets(tmp_path_factory, method, series) -> None:
    seeds = of_series(NETWORKS, series)
    step = _solved(tmp_path_factory, seeds, method)
    changed = 0
    for seed in seeds:
        if seed % 3 == 2:
            continue
        one, two = (_every_set(seed, d) for d in PERIODS)
        best = min(one[a] + two[b] for a in one for b in two if _can_follow(seed, a, b))
        first, second = _units(step, seed)
        assert _can_follow(seed, first, second) and one[first] + two[second] == pytest.approx(best, rel=1e-6), seed
        assert _cost(step, seed) == pytest.approx(best, rel=1e-6), seed
        changed += first != second
    assert series != USUAL or changed > 1


@random_models
def test_repeated_solves_cost_what_one_solve_costs(tmp_path_factory, series) -> None:
    every, some = (_solved(tmp_path_factory, of_series(NETWORKS, series), method) for method in ("all_constraints", "violated_constraints"))
    assert some.obj == pytest.approx(every.obj, rel=1e-7)
    assert every.flex_data.n_1_blocks is None and some.flex_data.n_1_rows.height > 0


def test_the_networks_have_what_they_are_made_for() -> None:
    lines = [line for seed in NETWORKS for line in _network(seed)["lines"].values()]
    assert sum(line["kind"] == "ends" and line["units"] == 2 for line in lines) > 1 and sum(line["kind"] == "ends" and line["units"] == 1 for line in lines) > 1
    assert sum(line["link"] for line in lines) > 2 and sum(line["one_period"] for line in lines) > 1
    assert 0.3 < sum(line["protected"] for line in lines) / len(lines) < 0.6
