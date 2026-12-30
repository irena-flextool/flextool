"""N-1 security in random networks and in what is left of them when nodes are removed.

Kron reduction takes nodes out of a network exactly: lines between the nodes that are left take the place of the lines of the removed ones, and what comes in at a removed node comes in at
these nodes in fixed shares.  The flows on the lines that are left are those of the whole network, before every outage of one of them and after it.  So the least cost, the dispatch, the flows, the
shortfalls and the overloads must be the same in both.  In the whole network no unit is split: this part of the model has tests against power flows of their own (``test_n_1_random_injections``).

Each network has eight nodes, of which three are removed (here with numpy), and a town T behind one line.  Every node has a demand, a plant that holds reserve, and a plant of last resort, those of the
removed nodes with ``fixed_flow_share`` in the reduced network.  Outages: all lines between two nodes that are left, one of them out of service in a step of some networks; a plant at a removed node, whole or one of
its two units, and one at another node; a consumer at a removed node (downward reserve); and the line of the town, which splits the network and whose power reserve has to replace.

In networks with *weak* lines some lines have a susceptance down to a 100 000th of that of the others, so that a removed node gives shares down to 0.000001 and below, and some plants have a
profile down to 0.0001.  ``small_number_threshold`` (0.0001) must not make any of them 0 in the reduced network."""
from __future__ import annotations

import random

import numpy as np
import polars as pl
import pytest

from flextool.engine.model._n_1_flows import Steps, _line_flows
from flextool.engine.output._n_1_report import line_report, uncovered_report
from flextool.engine.output._reserve_report import reserve_requirement_report
from tests._random_seeds import USUAL, kind_of, of_series, random_models
from tests.engine._unit_db import RunCache, b64, unitsize, utf8
from tests.model._n_1_db import SOLVE, by_index
from tests.model._split_units import Model

pytestmark = pytest.mark.solver

_RUNS = RunCache()
STEPS = ("t0001", "t0002")
METHODS = ("all_constraints", "violated_constraints")
OVERLOAD, SHORT, WIDE = 100.0, 30.0, 5000.0


def _network(seed: int, weak: bool = False) -> dict:
    """The data of the network *seed*, with *weak* lines and low profiles or without: ``lines`` ``{name: (first node, second node, MW per radian, values)}`` of the *full* and the *reduced* network, and ``at`` ``{removed node: {node: share}}``."""
    rng = random.Random(seed)
    nodes = [f"n{i}" for i in range(8)]
    removed = rng.sample(nodes, 3)
    kept = [n for n in nodes if n not in removed] + ["T"]
    pairs = [(nodes[i], nodes[rng.randrange(i)]) for i in range(1, 8)] + [tuple(rng.sample(nodes, 2)) for _ in range(6)]
    lines = {f"l{i}": (*rng.sample(ends, 2), round(rng.uniform(250.0, 2000.0), 1)) for i, ends in enumerate(pairs)}
    low = random.Random(f"weak{seed}")
    if weak:
        # The first seven lines join all nodes.  They are ten times as strong as elsewhere: fewer lines carry the power, and no voltage angle may come to its bound of pi, which a removed
        # node would have in the whole network only.
        lines = {name: (a, b, 10.0 ** low.uniform(-1.0, 2.5) if i >= 7 and low.random() < 0.6 else 10.0 * mw) for i, (name, (a, b, mw)) in enumerate(lines.items())}
    lines["town"] = ("T", rng.choice(kept[:-1]), 1000.0)
    stay = [name for name, (a, b, _mw) in lines.items() if a in kept and b in kept]
    out = rng.choice(stay[:-1]) if len(stay) > 1 and rng.random() < 0.4 else None
    limits = {name: {"existing": round(rng.uniform(15.0, 70.0), 1), "post_outage_rating_ratio": round(rng.uniform(1.0, 1.4), 2),
                     **({"availability": by_index("time", {"t0001": 1.0, "t0002": 0.0})} if name == out else {})} for name in stay}
    everyone = nodes + ["T"]
    matrix = np.zeros((9, 9))
    for a, b, mw in lines.values():
        i, j = everyone.index(a), everyone.index(b)
        matrix[[i, j], [i, j]] += mw
        matrix[[i, j], [j, i]] -= mw
    k, r = ([everyone.index(n) for n in part] for part in (kept, removed))
    moved = -np.linalg.solve(matrix[np.ix_(r, r)], matrix[np.ix_(r, k)])          # [removed, kept]: the shares
    beside = -matrix[np.ix_(k, r)] @ moved                              # what they add between the others, MW per radian
    equal = {f"e{i}{j}": (kept[i], kept[j], beside[i, j]) for i in range(len(k)) for j in range(i) if beside[i, j] > 1e-6}
    consumer, plant = rng.sample(removed, 2)
    net = {"name": f"{'w' if weak else 's'}{seed}", "profile": {n: 10.0 ** low.uniform(-4.0, -1.0) for n in nodes if weak and low.random() < 0.4}, "nodes": nodes, "limits": limits,
            "lines": {"full": lines, "reduced": {name: lines[name] for name in stay} | equal},
            "at": {n: {kept[j]: float(share) for j, share in enumerate(row) if share > 1e-9} for n, row in zip(removed, moved)},
            "demand": {n: [round(rng.uniform(0.0, 60.0), 1) for _t in STEPS] for n in nodes},
            "size": {n: round(rng.uniform(60.0, 200.0), 1) for n in nodes}, "cost": {n: round(rng.uniform(10.0, 90.0), 2) for n in nodes},
            "last": {n: round(rng.uniform(300.0, 500.0), 2) for n in nodes},
            "reserve": {n: {"max_share": round(rng.uniform(0.2, 1.0), 2), "reliability": round(rng.uniform(0.7, 1.0), 2)} for n in nodes},
            "fails": {plant: 1.0, rng.choice(kept[:-1]): 1.1}, "halves": plant if kind_of(seed) % 2 else None,
            "consumer": {"node": consumer, "mw": round(rng.uniform(60.0, 150.0), 1), "cost": -round(rng.uniform(80.0, 200.0), 2)},
            "town": {"mw": round(rng.uniform(20.0, 80.0), 1), "cost": round(rng.uniform(1.0, 20.0), 2)}}
    # Two plants at one price could share the output in any way: the later one costs a little more.
    taken = {net["town"]["cost"]}
    for prices in (net["cost"], net["last"]):
        for n in nodes:
            while prices[n] in taken:
                prices[n] = round(prices[n] + 0.01, 2)
            taken.add(prices[n])
    return net


def _add(model: Model, net: dict, version: str) -> None:
    """The *full* or the *reduced* (*version*) network."""
    s = f"{net['name']}{version[0]}"
    lines = net["lines"][version]

    def places(n: str) -> "dict[str, float]":
        return net["at"][n] if version == "reduced" and n in net["at"] else {n: 1.0}

    def arcs(n: str, cost: float) -> "dict[str, dict]":
        at = places(n)
        return {s + node: {"other_operational_cost": cost, **({"fixed_flow_share": share} if len(at) > 1 else {})} for node, share in at.items()}

    model.add("group", f"{s}net", transfer_method="dc_power_flow_n_1", penalty_n_1_overload=OVERLOAD).add("group", f"{s}area").add("group", f"{s}mon", n_1_monitored_lines="yes")
    demand: dict[str, np.ndarray] = {n: np.zeros(len(STEPS)) for ends in lines.values() for n in ends[:2]}
    for n, mw in net["demand"].items():
        for node, share in places(n).items():
            demand[node] = demand[node] + share * np.array(mw)
    for n, mw in demand.items():
        model.add("node", s + n, node_type="balance", penalty_up=1e5, penalty_down=1e5, inflow=by_index("time", dict(zip(STEPS, (-mw).tolist()))))
        for group in ("net", "area"):
            model.add("group__node", [s + group, s + n])
    for name, (a, b, mw) in lines.items():
        model.add("connection", s + name, reactance=100.0 / mw, **net["limits"].get(name, {"existing": WIDE})).add("connection__node__node", [s + name, s + a, s + b])
        for group in ("net", "mon") if name in net["limits"] else ():
            model.add("group__connection", [s + group, s + name])
    for ud in ("up", "down"):
        model.add("reserve__upDown__group", ["fast", ud, f"{s}area"], reserve_method="large_failure_only", penalty_reserve=SHORT)

    def holds(unit: str, n: str, uds: tuple[str, ...], **values) -> None:
        for ud in uds:
            for node in places(n):
                model.add("reserve__upDown__unit__node", ["fast", ud, unit, s + node], **values)

    for n in net["nodes"]:
        half = {"existing": 2.0, "virtual_unitsize": net["size"][n] / 2.0, "large_failure_method": "equal_subunit_share"} if n == net["halves"] else {}
        model.unit(f"{s}{n}u", net["size"][n], arcs(n, net["cost"][n]), **half).unit(f"{s}{n}x", 2000.0, arcs(n, net["last"][n]))
        if n in net["profile"]:
            model.add("profile", f"{s}{n}p", profile=net["profile"][n]).add("unit__node__profile", [f"{s}{n}u", s + next(iter(places(n))), f"{s}{n}p"], profile_method="upper_limit")
        holds(f"{s}{n}u", n, ("down",), **net["reserve"][n])
        holds(f"{s}{n}u", n, ("up",), **net["reserve"][n], **({"large_failure_ratio": net["fails"][n]} if n in net["fails"] else {}))
        if n in net["fails"]:
            model.add("group__unit", [f"{s}net", f"{s}{n}u"])
    consumer = net["consumer"]
    model.unit(f"{s}c", consumer["mw"], {"products": {}}, arcs(consumer["node"], consumer["cost"]), efficiency=1.0).add("group__unit", [f"{s}net", f"{s}c"])
    holds(f"{s}c", consumer["node"], ("down",), max_share=0.0, large_failure_ratio=1.0)
    model.unit(f"{s}t", net["town"]["mw"], {f"{s}T": {"other_operational_cost": net["town"]["cost"]}})
    model.add("reserve__upDown__connection__node", ["fast", "up", f"{s}town", s + lines["town"][1]], max_share=0.0, large_failure_ratio=1.0)


def _seen(step, net: dict, version: str) -> dict:
    """The cost per hour of each step, the output of each unit, the flow on each line that is in both networks, the shortfall and the largest overload of each step, and whether it is N-1 secure."""
    s, d, solution = f"{net['name']}{version[0]}", step.flex_data, step.solution
    cost = {f"{s}{n}{kind}": net[of][n] for n in net["nodes"] for kind, of in (("u", "cost"), ("x", "last"))}
    cost |= {f"{s}c": net["consumer"]["cost"], f"{s}t": net["town"]["cost"]}
    # A consumer with two inputs has an arc from each of them, and one to what it makes.
    flows = utf8(solution.value("v_flow")).filter(pl.col("p").is_in(sorted(cost)) & ~((pl.col("sink") == "products") & (pl.col("source") == pl.col("p"))))
    output = {(p, t): v * unitsize(step, p) for p, t, v in flows.group_by("p", "t").agg(pl.col("value").sum()).iter_rows()}
    of_net = lambda frame, key: frame.filter(pl.col(key).str.starts_with(s))  # noqa: E731
    summary, _provider, _violations = reserve_requirement_report(d, solution)
    short = {(ud, t): v for ud, t, v in of_net(summary, "node_group").select("updown", "time", "shortfall").iter_rows()}
    priced = pl.concat([of_net(utf8(solution.value(f"vq_n_1_overload_{side}")), "p").select("t", "value") for side in ("forward", "back")])
    names = sorted(net["limits"])
    lines = _line_flows(d, solution, Steps(d, None), pl.DataFrame({"p": [s + name for name in names]}))
    report, uncovered = of_net(line_report(d, solution, Steps(d, None)), "connection"), uncovered_report(d, solution, Steps(d, None))
    total = {t: sum(mw * cost[p] for (p, at), mw in output.items() if at == t) + SHORT * sum(v for (_ud, at), v in short.items() if at == t)
             + OVERLOAD * priced.filter(pl.col("t") == t)["value"].sum() for t in STEPS}
    return {"cost": total, "output": {(p.removeprefix(s), t): v for (p, t), v in output.items()}, "flows": {(name, t): v for name, row in zip(names, lines) for t, v in zip(STEPS, row)},
            "short": short, "overload": {t: report.filter(pl.col("time") == t)["overload"].max() for t in STEPS},
            "secure": report["overload"].max() < 1e-4 and (uncovered is None or of_net(uncovered, "outage").height == 0),
            "full_after": {o.removeprefix(s) for o, flow, rating in report.select("outage", "flow_after", "rating_after").iter_rows() if abs(flow) >= rating * (1.0 - 1e-5)}}


def _compare(tmp_path_factory, networks: "list[dict]", rounds: str) -> list[tuple[dict, dict]]:
    """Solve the *networks* (:func:`_network`) in one model, each beside its reduced one, and compare the two.  ``(network, what is seen of the reduced one)`` of each."""
    model = Model({}).add("node", "products", node_type="commodity").add("commodity", "product", price=0.0).add("commodity__node", ["product", "products"]).add("reserve", "fast")
    model.values.append(["solve", SOLVE, "n_1_solve_method", b64(rounds)])
    for net in networks:
        for version in ("full", "reduced"):
            _add(model, net, version)
    step = model.solve(_RUNS, tmp_path_factory, f"reduced_{rounds[:3]}")
    assert (step.flex_data.n_1_rows is None) == (rounds == "all_constraints")
    assert reserve_requirement_report(step.flex_data, step.solution)[2].height == 0
    out = []
    for net in networks:
        full, reduced = _seen(step, net, "full"), _seen(step, net, "reduced")
        assert reduced["cost"] == pytest.approx(full["cost"], rel=1e-6), net["name"]
        for what in ("output", "flows"):
            assert reduced[what] == pytest.approx(full[what], abs=1e-2), (net["name"], what)
        for what in ("short", "overload"):
            assert {k: round(v, 2) for k, v in reduced[what].items() if v is not None and v > 1e-2} == pytest.approx(
                {k: round(v, 2) for k, v in full[what].items() if v is not None and v > 1e-2}, abs=2e-2), (net["name"], what)
        assert reduced["secure"] == full["secure"], net["name"]
        out.append((net, reduced))
    return out


def _smallest_share(net: dict) -> float:
    """The smallest share of a plant at a removed node that the model uses."""
    return min(share for at in net["at"].values() for share in at.values() if share >= 1e-6)


@pytest.mark.release_only
def test_two_networks(tmp_path_factory) -> None:
    """In the first a line is full after the outage of the consumer at a removed node, in the second after that of a plant there."""
    for (net, seen), what in zip(_compare(tmp_path_factory, [_network(7), _network(18)], "violated_constraints"), ("c (fast down)", "n0u (fast up)")):
        assert what in seen["full_after"] and ("n0" in net["at"] or what.startswith("c ")), (net["name"], seen["full_after"])


def test_two_networks_with_weak_lines(tmp_path_factory) -> None:
    """Each has a plant with a low profile and a share below 0.0001 at a removed node; in the second a line is full after the outage of a plant."""
    networks = [_network(17, weak=True), _network(20, weak=True)]
    assert all(_smallest_share(net) < 1e-4 and net["profile"].keys() & net["at"].keys() for net in networks)
    [_first, (_net, seen)] = _compare(tmp_path_factory, networks, "all_constraints")
    assert "n6u (fast up)" in seen["full_after"]


@random_models
@pytest.mark.parametrize("weak", [False, True], ids=["strong", "weak"])
@pytest.mark.parametrize("block", range(6))
def test_reduced_networks(tmp_path_factory, block, weak, series) -> None:
    networks = [_network(seed, weak) for seed in of_series(range(10 * block, 10 * block + 10), series)]
    found = _compare(tmp_path_factory, networks, METHODS[block % 2])
    assert series != USUAL or any("(fast" in outage for _net, seen in found for outage in seen["full_after"])
