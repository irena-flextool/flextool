"""N-1 security with lines in whole units that the solve decides, and reserve that replaces what fails, against every set of lines that can be built: each set has a power flow of
its own after each outage, in which each provider deploys any part of its reserve, without factors, without the unknowns of ``_n_1_switched`` and without any bound.

The networks have two areas of 2 or 3 nodes and sometimes a third part of one.  Lines of an area: *fixed*, *old* (it can be retired) and *new*; between the areas *new* ones, and sometimes one that
exists.  Every node has a unit that holds upward and downward reserve, and one of last resort; one or two of them, or a storage, fail.  Lines have a ``large_failure_ratio`` at none, one or both of
their ends, upward and downward.  Some lines that exist have two circuits, which fail together or one at a time, and some networks have an ``is_DC`` connection with a ratio.  Overloads and shortfalls have a price; ratings after an outage are 1 to 1.4 times the capacity.

What is asked for does not depend on what is built, so it is written here from the data, by the rules of ``docs/reference/groups.md`` and ``reserves.md``:

* a line whose outage splits the network of the lines that *exist*, or a new line between two parts of it, is checked only at an end with a ratio.  Its side is what the existing lines join
  to that end, and the parts that new lines can join to it but not to the other side;
* a new line beside it counts with what it has free where lines that the solve cannot retire join its ends to those of the line that fails.  A new line that leads out of the side
  keeps its flow else;
* a line whose outage does not split the network has the requirement all the same, and all reserve of the group covers it.

A part of the networks is solved without N-1 security: then the requirements are all that there is.

In the networks from 1000 on some lines and links hold reserve themselves, and some plants that fail, lines and links have no investment limit.  A line replaces nothing with its reserve;
an ``is_DC`` connection does where no line, a new one included, can join its other node to the node of the failure after it.  A requirement of an outage that does not split the network
counts the reserve of all of them, but not of what fails."""
from __future__ import annotations

import functools
import itertools
import random

import highspy
import polars as pl
import pytest

from flextool.engine.output._n_1_report import largest_uncovered
from flextool.engine.output._reserve_report import reserve_requirement_report
from tests._random_seeds import USUAL, kind_of, of_series, random_models
from tests.engine._unit_db import RunCache, b64, unitsize, utf8
from tests.model._n_1_db import SOLVE, STEPS, by_index, names
from tests.model.test_lines_in_service_random import PER_YEAR
from tests.model.test_n_1_random_networks import _joined

pytestmark = pytest.mark.solver

_RUNS = RunCache()
#: 80 is without N-1 security; in 281 a line carries power both ways at once, which costs nothing; in 1148 a new line would hold the reserve for the loss of another line.
SEEDS = (77, 80, 142, 196, 281, 1039, 1148)
PENALTY, SHORT, LAST_RESORT = 60.0, 70.0, 300.0
UNIT, LINK, STORAGE = "reserve__upDown__unit__node", "reserve__upDown__connection__node", "reserve__upDown__storage"
INF = highspy.kHighsInf
#: The networks from this number on have what is said last in the module text.
OF_THEIR_OWN = 1000
NO_LIMIT = {"invest_method": "invest_no_limit", "fixed_cost": 3e4 * PER_YEAR, "invest_cost": 0.0, "discount_rate": 0.0, "lifetime_technical": 40.0}


def _of_three_nodes() -> dict:
    """Network 2505: a plant at b0 and the line a0-b1 without an investment limit, and one new line.  With 1e6 MW as the loss of the plant HiGHS called 5236 CUR per hour the
    optimum, with the new line built; 3499 is right."""
    a, b, c = "q2505a0", "q2505b0", "q2505b1"
    line = {"ratio": 1.0, "need": {}, "link": False, "units": 1, "together": True, "own": set()}
    return {"name": "q2505", "nodes": [a, b, c], "fails": {b: 1.0}, "storage": None, "stored": 0.0, "n_1": True, "unlimited": {"q2505l2", "q2505b0u"},
            "lines": {"q2505l2": {**line, "ends": [a, c], "x": 0.1646, "kind": "fixed", "mw": 55.2, "rate": 5.99, "available": {"t0001": 0.71, "t0002": 0.0}},
                      "q2505l3": {**line, "ends": [b, a], "x": 0.023, "kind": "new", "mw": 129.3, "rate": 1.05, "available": {"t0001": 1.0, "t0002": 1.0}}},
            "share": {a: {"up": 0.15, "down": 0.0}, b: {"up": 0.0, "down": 0.0}, c: {"up": 0.24, "down": 0.0}}, "reliability": {a: 0.96, b: 0.81, c: 0.82},
            "cost": {a: 71.71, b: 16.03, c: 82.03}, "size": {a: 168.4, b: 88.2, c: 238.5},
            "demand": {a: {"t0001": 2.9, "t0002": 68.1}, b: {"t0001": 53.7, "t0002": 0.2}, c: {"t0001": 5.8, "t0002": 18.5}}}


def _network(seed: int) -> dict:
    if seed == 2505:
        return _of_three_nodes()
    rng, name, of_their_own = random.Random(seed), f"q{seed}", kind_of(seed) >= OF_THEIR_OWN
    areas = [[f"{name}{side}{i}" for i in range(rng.randint(2, 3))] for side in "ab"] + ([[f"{name}c0"]] if rng.random() < 0.4 else [])
    nodes, pairs = sum(areas, []), []
    for area in areas[:2]:
        pairs += [((area[i], area[i - 1]), rng.choice(("fixed", "fixed", "old"))) for i in range(1, len(area))]
        if rng.random() < 0.6:
            pairs.append((tuple(rng.sample(area, 2)), rng.choice(("fixed", "new", "old"))))
    across = [("new", 1.0), ("new", 0.6), ("fixed", 0.6), ("old", 0.2)]
    pairs += [((rng.choice(areas[0]), rng.choice(areas[1])), kind) for kind, share in across if rng.random() < share]
    if len(areas) == 3:
        pairs += [((areas[2][0], rng.choice(areas[side])), rng.choice(("new", "new", "fixed"))) for side in rng.sample((0, 1), rng.choice((1, 1, 2)))]
    lines, whole = {}, 0
    for i, (ends, kind) in enumerate(pairs):
        if kind != "fixed" and (whole := whole + 1) > 5:
            kind = "fixed"
        ends = rng.sample(ends, 2)
        where = {"none": (), "one": ends[:1], "both": ends}[rng.choice(("none", "one", "both", "both"))]
        lines[f"{name}l{i}"] = {
            "ends": ends, "x": round(rng.uniform(0.05, 0.4), 3), "kind": kind, "mw": round(rng.uniform(40.0, 120.0), 1), "rate": round(rng.uniform(1.0, 25.0), 2),
            "ratio": rng.choice((1.0, round(rng.uniform(1.0, 1.4), 2))), "available": {t: 0.0 if rng.random() < 0.05 else round(rng.uniform(0.7, 1.0), 2) for t in STEPS},
            "need": {(n, ud): rng.choice((0.5, 1.0, 1.0, 1.2)) for n in where for ud in ("up", "down") if ud == "up" or rng.random() < 0.4}}
    fails = rng.sample(nodes, rng.choice((1, 2)))
    # What was added later has numbers of its own, so that the rest of a network stays as it was.
    more = random.Random(7000 + seed)
    for line in lines.values():
        two = line["kind"] == "fixed" and more.random() < 0.35
        line |= {"link": False, "units": 2 if two else 1, "together": more.random() < 0.5, "mw": round(line["mw"] / 2, 1) if two else line["mw"]}
        if two and more.random() < 0.4:
            line["available"] = {t: x * more.choice((1.0, 0.5)) for t, x in line["available"].items()}
    ends = more.sample(nodes, 2)
    if more.random() < 0.4 and _joined(*ends, [line["ends"] for line in lines.values()]):
        lines[f"{name}dc"] = {"ends": ends, "x": None, "kind": "fixed", "link": True, "units": more.choice((1, 2)), "together": more.random() < 0.5, "mw": round(more.uniform(20.0, 60.0), 1),
                              "rate": 1.0, "ratio": 1.0, "available": dict.fromkeys(STEPS, 1.0), "need": {(n, "up"): more.choice((0.5, 1.0)) for n in more.sample(ends, more.choice((1, 2)))}}
    # From 1000 on: lines and links that hold reserve themselves, and plants, lines and links without an investment limit, at a price that nobody pays.
    last, unlimited = random.Random(9000 + seed), set()
    for key, line in lines.items():
        whole = line["units"] == 1 or line["together"] or not line["link"]
        line["own"] = {(n, ud) for n in line["ends"] for ud in ("up", "down") if last.random() < 0.4} if of_their_own and whole and last.random() < 0.6 else set()
        if of_their_own and line["kind"] == "fixed" and last.random() < 0.4:
            unlimited.add(key)
    if of_their_own:
        unlimited |= {f"{n}u" for n in fails if last.random() < 0.7}
    return {"name": name, "nodes": nodes, "lines": lines, "unlimited": unlimited, "fails": {n: rng.choice((0.5, 1.0, 1.0)) for n in fails}, "storage": rng.choice(nodes) if rng.random() < 0.3 else None,
            "n_1": rng.random() < 0.85, "share": {n: {ud: round(rng.uniform(0.1, 0.8), 2) for ud in ("up", "down")} for n in nodes},
            "reliability": {n: round(rng.uniform(0.7, 1.0), 2) for n in nodes}, "cost": {n: round(rng.uniform(10.0, 90.0), 2) for n in nodes},
            "size": {n: round(rng.uniform(80.0, 250.0), 1) for n in nodes}, "stored": round(rng.uniform(20.0, 90.0), 1),
            "demand": {n: {t: round(rng.uniform(0.0, 120.0), 1) for t in STEPS} for n in nodes}}


def _database(networks: list[dict], method: str, extra=()) -> tuple[list, list]:
    ents: list = [["reserve", "fast", None]]
    vals: list = [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 2.0]]}, "map")], ["solve", SOLVE, "solver_mip_gap", b64(0.0)],
                  ["solve", SOLVE, "n_1_solve_method", b64(method)], *(["solve", SOLVE, name, names(["p2020"])] for name in ("invest_periods", "realized_invest_periods")), *extra]

    def add(cls: str, name, **values) -> None:
        ents.append([cls, name, None])
        vals.extend([cls, name, k, v if isinstance(v, list) else b64(v)] for k, v in values.items())

    for net in networks:
        group, area = f"{net['name']}g", f"{net['name']}area"
        add("group", group, transfer_method="dc_power_flow_n_1" if net["n_1"] else "dc_power_flow_n_0", penalty_n_1_overload=PENALTY)
        add("group", area)
        for ud in ("up", "down"):
            add("reserve__upDown__group", ["fast", ud, area], reserve_method="large_failure_only", penalty_reserve=SHORT)
        for n in net["nodes"]:
            add("node", n, node_type="balance", penalty_up=1e4, penalty_down=1e4, inflow=by_index("time", {t: -v for t, v in net["demand"][n].items()}))
            add("group__node", [group, n])
            add("group__node", [area, n])
            for unit, size, cost in ((f"{n}u", net["size"][n], net["cost"][n]), (f"{n}x", 2000.0, LAST_RESORT)):
                add("unit", unit, conversion_method="none", **({"existing": size} if unit not in net["unlimited"] else {"existing": 1.0, "virtual_unitsize": size, **NO_LIMIT}))
                add("unit__outputNode", [unit, n], other_operational_cost=cost)
            for ud in ("up", "down"):
                add(UNIT, ["fast", ud, f"{n}u", n], max_share=net["share"][n][ud], reliability=net["reliability"][n],
                    **({"large_failure_ratio": net["fails"][n]} if ud == "up" and n in net["fails"] else {}))
        if net["storage"] is not None:
            s = f"{net['name']}s"
            add("storage", s, storage_method="discharge_only", unit_size_energy=1e4, unit_size_flow=net["stored"], efficiency=1.0, number_of_existing_storages=1.0,
                storage_state_start=1.0, storage_start_end_method="fix_start")
            add("storage__node", [s, net["storage"]])
            add(STORAGE, ["fast", "up", s], large_failure_ratio=1.0, max_share=0.0)
        for name, line in net["lines"].items():
            kind = line["kind"]
            paid = NO_LIMIT if name in net["unlimited"] else {"fixed_cost": line["rate"] * PER_YEAR, "invest_method": {"fixed": "not_allowed", "new": "invest_no_limit", "old": "retire_no_limit"}[kind],
                                                              "invest_cost": 0.0, "discount_rate": 0.0, "lifetime_technical": 40.0}
            add("connection", name, virtual_unitsize=line["mw"], **paid, large_failure_method="whole_flow" if line["together"] else "equal_circuit_share",
                capacity_integrality_method="linear" if kind == "fixed" else "integer",
                availability=by_index("time", line["available"]), **({} if kind == "new" else {"existing": float(line["units"])}),
                **({"is_DC": "yes"} if line["link"] else {"reactance": line["x"], "post_outage_rating_ratio": line["ratio"]}))
            add("connection__node__node", [name, *line["ends"]])
            for n, ud in sorted({*line["need"], *line["own"]}):
                ratio = line["need"].get((n, ud))
                add(LINK, ["fast", ud, name, n], max_share=float((n, ud) in line["own"]), **({} if ratio is None else {"large_failure_ratio": ratio}))
    return ents, vals


# ─── the rules ─────────────────────────────────────────────────────────────


def _part(n: str, nodes: list[str], pairs: list) -> frozenset[str]:
    return frozenset(m for m in nodes if _joined(n, m, pairs))


def _splits(net: dict, lines: dict[str, dict], name: str) -> "tuple[frozenset[str], ...]":
    """The parts of the network of the existing *lines* without the line *name*, at its two ends."""
    exist = [line["ends"] for other, line in lines.items() if line["kind"] != "new" and other != name and not line["link"]]
    return tuple(_part(n, net["nodes"], exist) for n in lines[name]["ends"])


def _side(net: dict, lines: dict[str, dict], name: str, u: str) -> frozenset[str]:
    """What the existing lines join to u after the outage of *name*, and the parts that new lines can join to it and not to the other side."""
    one, two = _splits(net, lines, name)
    mine, other = (one, two) if lines[name]["ends"][0] == u else (two, one)
    exist = [line["ends"] for q, line in lines.items() if line["kind"] != "new" and q != name and not line["link"]]
    new = [line["ends"] for q, line in lines.items() if line["kind"] == "new" and q != name]
    beyond = [ends for ends in (*exist, *new) if not set(ends) & mine]
    side = set(mine)
    for ends in new:
        if len(set(ends) & mine) == 1:
            [far] = set(ends) - mine
            part = _part(far, net["nodes"], beyond)
            side |= part if not part & other else set()
    return frozenset(side)


def _beside(net: dict, lines: dict[str, dict], name: str, u: str) -> dict[str, str]:
    """``{new line with free capacity: its end on the side of u}``."""
    sure = [line["ends"] for q, line in lines.items() if line["kind"] == "fixed" and q != name and not line["link"]]
    [far] = set(lines[name]["ends"]) - {u}
    near, beyond = _part(u, net["nodes"], sure), _part(far, net["nodes"], sure)
    out = {}
    for q, line in lines.items():
        if line["kind"] == "new" and q != name:
            for a, b in (line["ends"], line["ends"][::-1]):
                if a in near and b in beyond:
                    out[q] = a
    return out


def _shares(line: dict, t: str) -> list[float]:
    """The shares of the line that its outages take away; the first is that of the reserve requirement: all circuits, or one of those in service."""
    n = line["units"] * line["available"][t]
    if line["units"] == 1 or n <= 1.0:
        return [1.0]
    return ([1.0] if line["together"] else []) + ([] if line["link"] and line["together"] else [1.0 / n])


def _least_cost(net: dict, built: dict[str, int]) -> float:
    """The least cost per hour of the network with the whole lines *built*."""
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)

    def column(cost: float, low: float, high: float) -> int:
        h.addCol(cost, low, high, 0, [], [])
        return h.getNumCol() - 1

    def row(low: float, high: float, terms: dict[int, float]) -> None:
        terms = {c: v for c, v in terms.items() if v != 0.0}
        h.addRow(low, high, len(terms), list(terms), list(terms.values()))

    hours, nodes = 1.0 / len(STEPS), net["nodes"]
    for t in STEPS:
        lines = {name: line for name, line in net["lines"].items() if line["available"][t] > 0.0}         # that the solve may have
        there = {name: line for name, line in lines.items() if built.get(name, 1)}
        unit = {n: column(net["cost"][n] * hours, 0.0, net["size"][n]) for n in nodes}
        last = {n: column(LAST_RESORT * hours, 0.0, 2000.0) for n in nodes}
        stored = column(0.0, 0.0, net["stored"] if net["storage"] is not None else 0.0)
        held = {(n, ud): column(0.0, 0.0, net["share"][n][ud] * net["size"][n]) for n in nodes for ud in ("up", "down")}
        for n in nodes:
            row(-INF, net["size"][n], {unit[n]: 1.0, held[n, "up"]: 1.0})
            row(-INF, 0.0, {held[n, "down"]: 1.0, unit[n]: -1.0})
        short = {ud: column(SHORT * hours, 0.0, INF) for ud in ("up", "down")}
        overload = {(name, sign): column(PENALTY * hours, 0.0, INF) for name in there for sign in (1.0, -1.0)}

        def capacity(name: str) -> float:
            return there[name]["mw"] * there[name]["units"] * there[name]["available"][t] if name in there else 0.0

        link = {name: column(0.0, -capacity(name), capacity(name)) for name, line in there.items() if line["link"]}

        def power_flow(inside, without: "str | None", limited: bool, change: dict[str, dict[int, float]], share: float = 1.0) -> dict[str, int]:
            """The flows between the nodes *inside*, with angles of their own, without the *share* of the line *without*: *change*, what is injected beside the dispatch."""
            angle, flow = {n: column(0.0, -INF, INF) for n in inside}, {}
            for name, line in there.items():
                a, b = line["ends"]
                left = 1.0 - share if name == without else 1.0
                if left == 0.0 or line["link"] or a not in angle or b not in angle:
                    continue
                flow[name] = column(0.0, -INF, INF)
                row(0.0, 0.0, {flow[name]: 1.0, angle[a]: -left * 100.0 / line["x"], angle[b]: left * 100.0 / line["x"]})
                if limited:
                    row(-capacity(name), capacity(name), {flow[name]: 1.0})
                elif net["n_1"]:
                    for sign in (1.0, -1.0):
                        row(-INF, left * capacity(name) * line["ratio"], {flow[name]: sign, overload[name, sign]: -1.0})
            for n in inside:
                terms = {unit[n]: 1.0, last[n]: 1.0, **({stored: 1.0} if n == net["storage"] else {})}
                for c, v in change.get(n, {}).items():
                    terms[c] = terms.get(c, 0.0) + v
                for name, c in flow.items():
                    if n in there[name]["ends"]:
                        terms[c] = -1.0 if there[name]["ends"][0] == n else 1.0
                for name, c in link.items():        # inside: it keeps its flow, but for what fails of it
                    if n in there[name]["ends"] and set(there[name]["ends"]) <= set(inside):
                        terms[c] = terms.get(c, 0.0) + (1.0 - share if name == without else 1.0) * (-1.0 if there[name]["ends"][0] == n else 1.0)
                row(net["demand"][n][t], net["demand"][n][t], terms)
            return flow

        flow = power_flow(nodes, None, True, {}) | link

        def into(name: str, n: str) -> float:
            """The sign of the flow of the line that brings power to its end n."""
            return 1.0 if lines[name]["ends"][1] == n else -1.0

        own_held = {}
        for name, line in there.items():
            for n, ud in sorted(line["own"]):
                own_held[name, n, ud] = column(0.0, 0.0, line["mw"] * line["units"])
                row(-INF, capacity(name), {own_held[name, n, ud]: 1.0, flow[name]: (1.0 if ud == "up" else -1.0) * into(name, n)})

        def makes_its_own(name: str, n: str, u: str, failing: "str | None") -> bool:
            """Whether the reserve of the link at its node n can replace power at u."""
            [far] = set(lines[name]["ends"]) - {n}
            return lines[name]["link"] and not _joined(far, u, [line["ends"] for q, line in lines.items() if q != failing and not line["link"]])

        def replace(u: str, ud: str, side, loses: dict[int, float], *, own: str = "", failing: "str | None" = None, free: "dict[str, str] | None" = None) -> None:
            """Reserve of the nodes *side*, but not of the node *own*, and the *free* capacity of new lines replace what is lost at u: *loses*, or 0 where that is negative.  What is not
            replaced stays unserved (or unused) at u.  The lines that leave the side keep their flow, that of the line that fails is made up for by what replaces it."""
            sign = 1.0 if ud == "up" else -1.0
            change: dict[str, dict[int, float]] = {n: {} for n in side}

            def inject(n: str, c: int, value: float) -> None:
                change[n][c] = change[n].get(c, 0.0) + value

            for name, line in there.items():
                for n in line["ends"]:
                    if n in side and not set(line["ends"]) <= side:
                        inject(n, flow[name], into(name, n))
            brought = []
            for n in side:
                if n != own:
                    brought.append(column(0.0, 0.0, INF))
                    row(-INF, 0.0, {brought[-1]: 1.0, held[n, ud]: -net["reliability"][n]})
                    inject(n, brought[-1], sign)
            for (name, n, way), c in own_held.items():
                if way == ud and n in side and name != failing and makes_its_own(name, n, u, failing):
                    brought.append(column(0.0, 0.0, INF))
                    row(-INF, 0.0, {brought[-1]: 1.0, c: -1.0})
                    inject(n, brought[-1], sign)
            for q, n in (free or {}).items():
                if q in there:
                    brought.append(column(0.0, 0.0, INF))
                    row(-INF, capacity(q) * there[q]["ratio"], {brought[-1]: 1.0, flow[q]: sign * into(q, n)})
                    inject(n, brought[-1], sign)
            replaced, lost = column(0.0, 0.0, INF), column(0.0, 0.0, INF)
            row(0.0, INF, {lost: 1.0, **{c: -x for c, x in loses.items()}})
            row(0.0, 0.0, {**dict.fromkeys(brought, 1.0), replaced: -1.0})
            row(0.0, INF, {replaced: 1.0, short[ud]: 1.0, lost: -1.0})
            row(-INF, 0.0, {replaced: 1.0, lost: -1.0})
            inject(u, replaced, -sign)
            power_flow(side, failing, False, change)

        everywhere = {ud: {held[n, ud]: net["reliability"][n] for n in nodes} for ud in ("up", "down")}
        for name, line in lines.items():
            shares = _shares(line, t)
            alone = not _joined(*line["ends"], [x["ends"] for q, x in lines.items() if x["kind"] != "new" and q != name and not x["link"]])
            splits = alone and (shares[0] == 1.0 or line["link"])
            if name not in there:
                continue
            for share in shares:
                if net["n_1"] and not (alone and (share == 1.0 or line["link"])):
                    power_flow(nodes, name, False, {}, share)
            for (u, ud), ratio in line["need"].items():
                loses = (1.0 if ud == "up" else -1.0) * into(name, u) * ratio * shares[0]        # × the flow: the loss at u
                free = _beside(net, lines, name, u) if splits and shares[0] == 1.0 else {}
                if splits and net["n_1"]:
                    replace(u, ud, _side(net, lines, name, u), {flow[name]: loses}, failing=name, free=free)
                    continue
                enough = {**everywhere[ud], short[ud]: 1.0, flow[name]: -loses}
                enough |= {c: 1.0 - shares[0] if p == name else 1.0 for (p, n, way), c in own_held.items() if way == ud and free.get(p) != n}
                room = 0.0
                for q, n in free.items():
                    if q in there:
                        room += capacity(q) * there[q]["ratio"]
                        enough[flow[q]] = enough.get(flow[q], 0.0) - (1.0 if ud == "up" else -1.0) * into(q, n)
                row(-room, INF, enough)
        failing = [(n, {unit[n]: ratio}, n) for n, ratio in net["fails"].items()] + ([] if net["storage"] is None else [(net["storage"], {stored: 1.0}, "")])
        for u, loses, own in failing:
            if net["n_1"]:
                replace(u, "up", frozenset(nodes), loses, own=own)
            else:
                row(0.0, INF, {**{c: v for c, v in everywhere["up"].items() if c != held.get((own, "up"))}, **{c: 1.0 for (_p, _n, way), c in own_held.items() if way == "up"}, short["up"]: 1.0, **{c: -x for c, x in loses.items()}})
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    return h.getInfo().objective_function_value + sum(line["mw"] * line["units"] * line["rate"] * built.get(name, 1) for name, line in net["lines"].items())


@functools.lru_cache(maxsize=None)
def _every_set(seed: int) -> dict[tuple[int, ...], float]:
    """``{whether each of the whole lines, by name, is there: least cost}``."""
    net = _network(seed)
    whole = [name for name, line in sorted(net["lines"].items()) if line["kind"] != "fixed"]
    return {built: _least_cost(net, dict(zip(whole, built))) for built in itertools.product((0, 1), repeat=len(whole))}


# ─── the solves ────────────────────────────────────────────────────────────


def _solved(tmp_path_factory, seeds: tuple[int, ...], method: str, extra=()):
    ents, vals = _database([_network(seed) for seed in seeds], method, extra)
    return next(iter(_RUNS.get(tmp_path_factory, alt="lis_reserve_random", base_chain=["init"], entities=ents, values=vals)[0].values()))


def _found(step, seeds: tuple[int, ...]) -> dict[int, tuple[float, dict[str, float], float]]:
    """``{seed: (cost per hour, {line in whole units: its units}, the shortfalls of both steps [MW])}``."""
    d, sol = step.flex_data, step.solution
    units = {name: 0.0 if line["kind"] == "new" else float(line["units"]) for seed in seeds for name, line in _network(seed)["lines"].items()}
    for family, sign in (("v_invest_p", 1.0), ("v_divest_p", -1.0)):
        if family in sol._vars:
            for p, v in utf8(sol.value(family)).select("p", "value").iter_rows():
                if p in units:
                    units[p] += sign * v
    output = {(p, t): v * unitsize(step, p) for p, t, v in utf8(sol.value("v_flow")).select("p", "t", "value").iter_rows()}
    over: dict[tuple[str, str], float] = {}
    for side in ("forward", "back") if "vq_n_1_overload_back" in sol._vars else ():
        for p, t, v in utf8(sol.value(f"vq_n_1_overload_{side}")).select("p", "t", "value").iter_rows():
            over[p, t] = over.get((p, t), 0.0) + v
    summary, _provider, violations = reserve_requirement_report(d, sol)
    assert violations.height == 0, violations
    short = dict(summary.group_by("node_group").agg(pl.col("shortfall").sum()).iter_rows())
    out = {}
    for seed in seeds:
        net = _network(seed)
        missing = short.get(f"{net['name']}area", 0.0)
        cost = sum(output[f"{n}u", t] * net["cost"][n] + output[f"{n}x", t] * LAST_RESORT for n in net["nodes"] for t in STEPS)
        cost += PENALTY * sum(over.get((name, t), 0.0) for name in net["lines"] for t in STEPS) + SHORT * missing
        out[seed] = (cost / len(STEPS) + sum(line["mw"] * line["rate"] * units[name] for name, line in net["lines"].items()),
                     {name: units[name] for name, line in sorted(net["lines"].items()) if line["kind"] != "fixed"}, missing)
    return out


@random_models
@pytest.mark.parametrize("method", ["all_constraints", "violated_constraints"])
def test_the_optimum_is_that_of_the_best_set(tmp_path_factory, method, series) -> None:
    seeds = of_series(SEEDS, series)
    step = _solved(tmp_path_factory, seeds, method)
    built = left_out = short = 0
    for seed, (cost, whole, missing) in _found(step, seeds).items():
        cost_of = _every_set(seed)
        best = min(cost_of.values())
        assert cost == pytest.approx(best, rel=1e-6), seed
        assert cost_of[tuple(round(n) for n in whole.values())] == pytest.approx(best, rel=1e-6), seed
        built, left_out, short = built + sum(n > 0.5 for n in whole.values()), left_out + sum(n < 0.5 for n in whole.values()), short + (missing > 1e-3)
    assert series != USUAL or built > 5 and left_out > 5 and short > 0, (built, left_out, short)
    if not any(missing > 1e-3 for _cost, _whole, missing in _found(step, seeds).values()):
        assert largest_uncovered(step.flex_data, step.solution) is None


@pytest.mark.parametrize("method", ["all_constraints", pytest.param("violated_constraints", marks=pytest.mark.release_only)])
def test_a_plant_without_a_limit(tmp_path_factory, method) -> None:
    step = _solved(tmp_path_factory, (2505,), method)
    [(cost, whole, _missing)] = _found(step, (2505,)).values()
    assert cost == pytest.approx(min(_every_set(2505).values()), rel=1e-6) and whole == {"q2505l3": 1.0}


@random_models
@pytest.mark.parametrize("usual", [1166, 1198])
def test_repeated_solves_where_highs_scales_the_costs(tmp_path_factory, usual, series) -> None:
    """The plants without a limit make autoscale use scales of HiGHS.  In 1198 the repeated solves once ended 5 % above the lowest cost: a bound was given to HiGHS without them."""
    [seed] = of_series([usual], series)
    step = _solved(tmp_path_factory, (seed,), "violated_constraints")
    [(cost, whole, _missing)] = _found(step, (seed,)).values()
    cost_of = _every_set(seed)
    assert cost == pytest.approx(min(cost_of.values()), rel=1e-6) and cost_of[tuple(round(n) for n in whole.values())] == pytest.approx(cost, rel=1e-6)
    scales = [step.solution.highs.getOptionValue(name)[1] for name in ("user_bound_scale", "user_objective_scale")]
    assert series != USUAL or min(scales) < 0


@random_models
def test_relaxed_integers_give_a_lower_bound(tmp_path_factory, series) -> None:
    seeds = of_series(SEEDS, series)
    whole, relaxed = (_found(_solved(tmp_path_factory, seeds, "all_constraints", extra), seeds) for extra in ((), [["solve", SOLVE, "reduce_network_detail_method", b64("whole_units")]]))
    assert all(relaxed[seed][0] <= whole[seed][0] * (1.0 + 1e-6) for seed in seeds)
    assert series != USUAL or sum(relaxed[seed][0] < whole[seed][0] * (1.0 - 1e-4) for seed in seeds) > 2


def test_the_networks_have_what_they_are_made_for() -> None:
    """Lines that split the network with a ratio, new lines beside them with free capacity, parts that only new lines join, retirable lines on a side."""
    splits = free = hangs = 0
    for seed in SEEDS:
        net = _network(seed)
        for t in STEPS:
            lines = {name: line for name, line in net["lines"].items() if line["available"][t] > 0.0}
            for name, line in lines.items():
                one, two = _splits(net, lines, name)
                if one != two:
                    for u, _ud in line["need"]:
                        splits += 1
                        free += bool(_beside(net, lines, name, u))
                        hangs += _side(net, lines, name, u) not in (one, two)
    assert splits > 10 and free > 5 and hangs > 2, (splits, free, hangs)
    own = [line for seed in SEEDS for line in _network(seed)["lines"].values() if line["own"]]
    assert any(line["link"] for line in own) and any(line["kind"] == "new" for line in own)
    unlimited = {name for seed in SEEDS for name in _network(seed)["unlimited"]}
    assert {name.endswith("u") for name in unlimited} == {True, False}
