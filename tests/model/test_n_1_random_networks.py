"""N-1 security against an independent optimisation: each outage has a power flow of its own, with its own voltage angles.

FlexTool writes the flows after an outage with fixed factors on the flows before it (``n_1_pair``).  Here the same problem is
solved without any factor: one linear program per network and step, with the angles and flows of the network as it is and of the
network after every outage, and the same dispatch in all of them.  Both give the least cost of the units and the overloads,
which is unique also where the dispatch is not.

Six random networks of fixed seeds are one FlexTool model (a ``dc_power_flow_n_1`` group each): 3 to 6 nodes, a tree with extra
lines (some parallel to another, some nodes with one line only: their outage splits the network and is not checked), lines of 2
circuits that may fail together, ratings after an outage of 1 to 1.5 times the capacity, and lines out of service in a step
(``availability`` 0).
"""
from __future__ import annotations

import random

import highspy
import numpy as np
import polars as pl
import pytest

from tests.engine._unit_db import RunCache, b64, unitsize, utf8, write_run_outputs

pytestmark = pytest.mark.solver

_RUNS = RunCache()
SEEDS = range(6)
STEPS = ("t0001", "t0002")
PENALTY = 40.0
#: Every node has a unit at this cost beside its own, so that no load is shed.
LAST_RESORT = 3000.0


def _network(seed: int) -> dict:
    rng = random.Random(seed)
    nodes = [f"s{seed}n{i}" for i in range(rng.randint(3, 6))]
    pairs = [(nodes[i], nodes[rng.randrange(i)]) for i in range(1, len(nodes))]
    pairs += [tuple(rng.sample(nodes, 2)) for _ in range(rng.randint(2, len(nodes)))]
    pairs.append(pairs[-1])
    lines = {}
    for i, ends in enumerate(pairs):
        circuits = rng.choice((1, 1, 2))
        lines[f"s{seed}l{i}"] = {
            "ends": rng.sample(ends, 2), "x": round(rng.uniform(0.05, 0.4), 3), "circuits": circuits,
            "mw": round(rng.uniform(40.0, 120.0) / circuits, 1), "together": circuits == 2 and rng.random() < 0.5,
            "ratio": round(rng.uniform(1.0, 1.5), 2),
            "available": {t: 0.0 if rng.random() < 0.1 else round(rng.uniform(0.7, 1.0), 2) for t in STEPS}}
    return {"nodes": nodes, "lines": lines,
            "cost": {n: round(rng.uniform(10.0, 90.0), 2) for n in nodes},
            "size": {n: round(rng.uniform(80.0, 250.0), 1) for n in nodes},
            "demand": {n: {t: round(rng.uniform(0.0, 160.0), 1) for t in STEPS} for n in nodes}}


def _database(networks: list[dict]) -> tuple[list, list]:
    def by_step(values: dict) -> list:
        return b64({"index_type": "str", "index_name": "time", "data": [[t, v] for t, v in values.items()]}, "map")

    ents: list = []
    vals: list = [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 2.0]]}, "map")]]
    for k, net in enumerate(networks):
        ents.append(["group", f"g{k}", None])
        vals += [["group", f"g{k}", "transfer_method", b64("dc_power_flow_n_1")],
                 ["group", f"g{k}", "penalty_n_1_overload", b64(PENALTY)]]
        for n in net["nodes"]:
            ents += [["node", n, None], ["group__node", [f"g{k}", n], None]]
            vals += [["node", n, "node_type", b64("balance")], ["node", n, "penalty_up", b64(1e5)],
                     ["node", n, "penalty_down", b64(1e5)],
                     ["node", n, "inflow", by_step({t: -v for t, v in net["demand"][n].items()})]]
            for unit, size, cost in ((f"{n}u", net["size"][n], net["cost"][n]), (f"{n}x", 2000.0, LAST_RESORT)):
                ents += [["unit", unit, None], ["unit__outputNode", [unit, n], None]]
                vals += [["unit", unit, "existing", b64(size)], ["unit", unit, "conversion_method", b64("none")],
                         ["unit__outputNode", [unit, n], "other_operational_cost", b64(cost)]]
        for name, line in net["lines"].items():
            ents += [["connection", name, None], ["connection__node__node", [name, *line["ends"]], None]]
            vals += [["connection", name, "reactance", b64(line["x"])],
                     ["connection", name, "post_outage_rating_ratio", b64(line["ratio"])],
                     ["connection", name, "availability", by_step(line["available"])]]
            if line["circuits"] == 1:
                vals.append(["connection", name, "existing", b64(line["mw"])])
            else:
                vals += [["connection", name, "existing", b64(float(line["circuits"]))],
                         ["connection", name, "virtual_unitsize", b64(line["mw"])],
                         ["connection", name, "circuits_fail_together", b64("yes" if line["together"] else "no")]]
    return ents, vals


def _joined(a: str, b: str, lines: list[list[str]]) -> bool:
    seen, todo = {a}, [a]
    while todo:
        n = todo.pop()
        for ends in lines:
            if n in ends:
                other = ends[1] if ends[0] == n else ends[0]
                if other not in seen:
                    seen.add(other)
                    todo.append(other)
    return b in seen


def _outages(lines: dict[str, dict]) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """``(line, share of it that fails)`` of the outages of the network of *lines*: those that leave it whole, those that split it."""
    whole, split = [], []
    for name, line in lines.items():
        for share in ([1.0] if line["circuits"] == 1 else [0.5] + ([1.0] if line["together"] else [])):
            joined = share < 1.0 or _joined(*line["ends"], [x["ends"] for other, x in lines.items() if other != name])
            (whole if joined else split).append((name, share))
    return whole, split


def _least_cost(net: dict, step: str) -> tuple[float, int]:
    """The least cost of the network in the step, CUR/h, and the number of outages checked."""
    lines = {name: line for name, line in net["lines"].items() if line["available"][step] > 0.0}
    outages, _split = _outages(lines)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    inf = highspy.kHighsInf

    def column(cost: float, low: float, high: float) -> int:
        h.addCol(cost, low, high, 0, [], [])
        return h.getNumCol() - 1

    def row(low: float, high: float, terms: dict[int, float]) -> None:
        h.addRow(low, high, len(terms), list(terms), list(terms.values()))

    supply = {n: (column(net["cost"][n], 0.0, net["size"][n]), column(LAST_RESORT, 0.0, 2000.0)) for n in net["nodes"]}
    overload = {(name, sign): column(PENALTY, 0.0, inf) for name in lines for sign in (1.0, -1.0)}
    for failing, share in [(None, 0.0), *outages]:
        angle = {n: column(0.0, -inf, inf) for n in net["nodes"]}
        flow = {}
        for name, line in lines.items():
            left = 1.0 - share if name == failing else 1.0
            capacity = left * line["mw"] * line["circuits"] * line["available"][step]
            flow[name] = column(0.0, -inf, inf)
            susceptance = left * 100.0 / line["x"]
            row(0.0, 0.0, {flow[name]: 1.0, angle[line["ends"][0]]: -susceptance, angle[line["ends"][1]]: susceptance})
            if failing is None:
                row(-capacity, capacity, {flow[name]: 1.0})
            elif left > 0.0:
                for sign in (1.0, -1.0):
                    row(-inf, capacity * line["ratio"], {flow[name]: sign, overload[name, sign]: -1.0})
        for n in net["nodes"]:
            terms = dict.fromkeys(supply[n], 1.0)
            for name, line in lines.items():
                if n in line["ends"]:
                    terms[flow[name]] = -1.0 if line["ends"][0] == n else 1.0
            row(net["demand"][n][step], net["demand"][n][step], terms)
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    return h.getInfo().objective_function_value, len(outages)


def test_the_cost_is_that_of_a_power_flow_per_outage(tmp_path_factory) -> None:
    networks = [_network(seed) for seed in SEEDS]
    ents, vals = _database(networks)
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt="n1_random", base_chain=["init"], entities=ents, values=vals)
    [step] = steps.values()
    flows = {(p, t): v for p, t, v in utf8(step.solution.value("v_flow")).select("p", "t", "value").iter_rows()}
    overload = {t: {} for t in STEPS}
    for side in ("forward", "back"):
        for p, t, v in utf8(step.solution.value(f"vq_n_1_overload_{side}")).select("p", "t", "value").iter_rows():
            overload[t][p] = overload[t].get(p, 0.0) + v
    size = {p: unitsize(step, p) for net in networks for n in net["nodes"] for p in (f"{n}u", f"{n}x")}
    checked = overloaded = 0
    for seed, net in zip(SEEDS, networks):
        for t in STEPS:
            expected, outages = _least_cost(net, t)
            over = sum(v for p, v in overload[t].items() if p in net["lines"])
            cost = PENALTY * over + sum(
                flows[f"{n}u", t] * size[f"{n}u"] * net["cost"][n] + flows[f"{n}x", t] * size[f"{n}x"] * LAST_RESORT
                for n in net["nodes"])
            assert cost == pytest.approx(expected, rel=1e-6), (seed, t)
            checked += outages
            overloaded += over > 1e-6
    assert checked > 50 and 0 < overloaded < 12, (checked, overloaded)     # rows that bind, and networks without overload
    assert any(v == 0.0 for net in networks for line in net["lines"].values() for v in line["available"].values())
    assert pl.Series([line["together"] for net in networks for line in net["lines"].values()]).any()


def _flows(lines: dict[str, dict], nodes: list[str], injected: np.ndarray) -> dict[str, float]:
    """The power flow of the network of *lines* (their ``left``: the share in service) with the power *injected* at the *nodes*."""
    at = {n: i for i, n in enumerate(nodes)}
    ends = np.zeros((len(lines), len(nodes)))
    for row, line in enumerate(lines.values()):
        ends[row, at[line["ends"][0]]], ends[row, at[line["ends"][1]]] = 1.0, -1.0
    susceptance = np.array([line["left"] * 100.0 / line["x"] for line in lines.values()])[:, None] * ends
    angle = np.linalg.lstsq(ends.T @ susceptance, injected, rcond=None)[0]
    return dict(zip(lines, susceptance @ angle, strict=True))


def test_the_tables_show_the_worst_of_a_power_flow_per_outage(tmp_path_factory) -> None:
    """The dispatch is the model's; the flows after each outage come from a power flow of the network that is left.  Per line and step the
    table has the largest |flow| / rating of all of them (also of the outages whose row the model leaves out), the outage it names is one
    of the largest, and an outage that splits the network loses the flow of the line."""
    from flextool.lean_parquet import read_lean_parquet

    networks = [_network(seed) for seed in SEEDS]
    ents, vals = _database(networks)
    steps, work, scenario = _RUNS.get(tmp_path_factory, alt="n1_random", base_chain=["init"], entities=ents, values=vals, results=True)
    folder = write_run_outputs(steps, work, scenario, tmp_path_factory.mktemp("n1_random_out"))
    [step] = steps.values()
    generation = {(p, t): v for p, t, v in utf8(step.solution.value("v_flow")).select("p", "t", "value").iter_rows()}
    size = {p: unitsize(step, p) for net in networks for n in net["nodes"] for p in (f"{n}u", f"{n}x")}

    def cells(name: str) -> dict[tuple, object]:
        """``{(*labels of the column, step): value}`` of the cells that are not empty."""
        table = read_lean_parquet(folder / f"{name}.parquet").without_first_level()
        return {(*column, t): v for i, column in enumerate(table.columns.rows())
                for t, v in zip(table.rows["time"].to_list(), table.values[f"c{i}"].to_list(), strict=True) if v is not None}

    loading, outage, lost = cells("n_1_loading_dt_e"), cells("n_1_worst_outage_dt_e"), cells("n_1_lost_dt_e")
    expected_loading, expected_overload, expected_lost = {}, {}, {}
    for net in networks:
        for t in STEPS:
            lines = {name: {**line, "left": 1.0} for name, line in net["lines"].items() if line["available"][t] > 0.0}
            injected = np.array([generation[f"{n}u", t] * size[f"{n}u"] + generation[f"{n}x", t] * size[f"{n}x"] - net["demand"][n][t]
                                 for n in net["nodes"]])
            before = _flows(lines, net["nodes"], injected)
            whole, split = _outages(lines)
            after: dict[str, dict[str, tuple[float, float]]] = {name: {} for name in lines}     # line: {outage: (flow, rating)}
            for failing, share in whole:
                left = {name: {**line, "left": 1.0 - share if name == failing else 1.0} for name, line in lines.items()
                        if name != failing or share < 1.0}
                called = failing + ("__all_circuits" if lines[failing]["circuits"] == 2 and share == 1.0 else "")
                for name, mw in _flows(left, net["nodes"], injected).items():
                    line = left[name]
                    after[name][called] = (mw, line["left"] * line["mw"] * line["circuits"] * line["available"][t] * line["ratio"])
            for name, flows in after.items():
                if not flows:
                    continue
                full = {o: abs(mw) / rating for o, (mw, rating) in flows.items()}
                expected_loading[name, "loading", t] = max(full.values())
                expected_overload[name, "overload", t] = sum(
                    max(0.0, *(sign * mw - rating for mw, rating in flows.values())) for sign in (1.0, -1.0))
                assert full[outage[name, t]] == pytest.approx(max(full.values()), abs=2e-6), (name, t)
            for failing, share in split:
                called = failing + ("__all_circuits" if lines[failing]["circuits"] == 2 else "")
                expected_lost[called, t] = abs(before[failing])
    assert {k: v for k, v in loading.items() if k[1] == "loading"} == {k: pytest.approx(v, abs=1e-5) for k, v in expected_loading.items()}
    assert {k: v for k, v in loading.items() if k[1] == "overload"} == {k: pytest.approx(v, abs=1e-3) for k, v in expected_overload.items()}
    assert lost == {k: pytest.approx(v, abs=1e-3) for k, v in expected_lost.items()} and expected_lost
    assert max(expected_overload.values()) > 1.0 and min(expected_loading.values()) < 0.9
