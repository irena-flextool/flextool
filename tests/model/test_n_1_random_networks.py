"""N-1 security against an independent optimisation: each outage has a power flow of its own, with its own voltage angles.

FlexTool writes the flows after an outage with fixed factors on the flows before it (``n_1_pair``).  Here the same problem is
solved without any factor: one linear program per network and step, with the angles and flows of the network as it is and of the
network after every outage, and the same dispatch in all of them.  Both give the least cost of the units and the overloads,
which is unique also where the dispatch is not.

Six random networks of fixed seeds are one FlexTool model (a ``dc_power_flow_n_1`` group each): 3 to 6 nodes, a tree with extra
lines (some parallel to another, some nodes with one line only: their outage splits the network and is not checked), lines of 2
circuits that fail together (*whole_flow*) or one at a time, of which ``availability`` takes a part away (what fails is then one of 1.4 circuits, or all of one), ratings after an outage of 1 to 1.5 times the capacity, and lines out of service in a step
(``availability`` 0).  Three more networks have nodes that balance over the two steps together, so that some of their lines are
coarse (one flow for both steps): only the tables are compared for them.  In the networks of ``CHANGING_SEEDS`` other lines are in service in each
of the two steps of the coarse lines (:func:`_changing_network`): the flows after the outage of one circuit are checked with a power flow.

Both comparisons are made for a solve with every outage and for one that is repeated with the violated ones (``solve.n_1_solve_method``).  The
two are compared with each other in more kinds of models: every rating as before an outage, lines that can be built, integer start-ups.
"""
from __future__ import annotations

import copy
import random

import highspy
import numpy as np
import polars as pl
import pytest

from flextool.engine.model._n_1_flows import Steps
from flextool.engine.model._n_1_security import candidates
from flextool.engine.output._coarse_flows import net_flow_values, var_values
from flextool.engine.output._n_1_report import line_report
from tests._random_seeds import USUAL, kind_of, of_series, random_models
from tests.engine._unit_db import RunCache, b64, unitsize, utf8, write_run_outputs
from tests.model._n_1_db import ROLLING, SOLVE, names, rating_rows

pytestmark = pytest.mark.solver

_RUNS = RunCache()
SEEDS = range(6)
COARSE_SEEDS = range(9, 12)
#: Networks of :func:`_changing_network` in which the outage of one of two circuits limits the narrow line, and that of both does not (few do).
CHANGING_SEEDS = (3249, 4742, 5818)
STEPS = ("t0001", "t0002")
PENALTY = 40.0
#: Every node has a unit at this cost beside its own, so that no load is shed.
LAST_RESORT = 3000.0
METHODS = pytest.mark.parametrize("method", ["all_constraints", "violated_constraints"])


def _network(seed: int, *, ratio: float | None = None, coarse: bool = False) -> dict:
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
            "ratio": round(rng.uniform(1.0, 1.5), 2) if ratio is None else ratio,
            "available": {t: 0.0 if rng.random() < 0.1 else round(rng.uniform(0.7 if circuits == 1 else 0.3, 1.0), 2) for t in STEPS}}
    # The two nodes of a line, and each other node with a chance of one half.
    coarse_nodes = {n for n in nodes if n in pairs[0] or rng.random() < 0.5} if coarse or kind_of(seed) in COARSE_SEEDS else set()
    return {"nodes": nodes, "lines": lines, "coarse": coarse_nodes,
            "cost": {n: round(rng.uniform(10.0, 90.0), 2) for n in nodes},
            "size": {n: round(rng.uniform(80.0, 250.0), 1) for n in nodes},
            "demand": {n: {t: round(rng.uniform(0.0, 160.0), 1) for t in STEPS} for n in nodes}}


def _changing_network(seed: int) -> dict:
    """Four nodes that balance over both steps, the first two joined by a line of 2 circuits that fail together, the only outage, and the others by a narrow
    line; and in each step a way of its own between two of them, over a node that balances in that step.  The cheap unit is at the first node, the demand at the second.
    It is drawn again until the outage splits the network in no step: the power of an outage that does is lost, and the narrow line has no row for it."""
    rng = random.Random(seed)
    while True:
        net = _drawn_changing_network(seed, rng)
        if all(failing not in net["outages"] for t, lines in _on_steps(net).items() for failing, _share in _outages(lines, t)[1]):
            return net


def _drawn_changing_network(seed: int, rng: random.Random) -> dict:
    slow, fast = [f"s{seed}n{i}" for i in range(4)], [f"s{seed}n{i}" for i in (4, 5)]
    lines: dict[str, dict] = {}

    def add(a: str, b: str, mw: float, circuits: int = 1, steps: tuple[str, ...] = STEPS) -> None:
        lines[f"s{seed}l{len(lines)}"] = {
            "ends": rng.sample((a, b), 2), "x": round(10.0 ** rng.uniform(-2.0, 0.0), 3), "circuits": circuits, "mw": mw, "together": circuits == 2,
            "ratio": 1.0, "available": {t: float(t in steps) for t in STEPS}}

    add(slow[0], slow[1], 500.0, 2)
    add(slow[2], slow[3], round(rng.uniform(2.0, 10.0), 1))
    for n in slow[2:]:
        for other in rng.sample(slow[:2], rng.randint(1, 2)):
            add(n, other, 1000.0)
    for t, middle in zip(STEPS, fast):
        for end in rng.sample(slow, 2):
            add(end, middle, 1000.0, steps=(t,))
    nodes = slow + fast
    return {"nodes": nodes, "lines": lines, "coarse": set(slow), "outages": [f"s{seed}l0"],
            "cost": {n: round(rng.uniform(10.0, 30.0) if n == slow[0] else rng.uniform(50.0, 90.0), 2) for n in nodes},
            "size": {n: 400.0 if n in slow else 0.0 for n in nodes},
            "demand": {n: {t: round(rng.uniform(100.0, 300.0), 1) if n == slow[1] else 0.0 for t in STEPS} for n in nodes}}


def _database(networks: list[dict], method: str) -> tuple[list, list]:
    """The model of the *networks*; the ``outages`` of one are its outage list, without them every line is an outage."""
    def by_step(values: dict) -> list:
        return b64({"index_type": "str", "index_name": "time", "data": [[t, v] for t, v in values.items()]}, "map")

    ents: list = []
    vals: list = [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 2.0]]}, "map")],
                  ["solve", SOLVE, "n_1_solve_method", b64(method)]]
    for k, net in enumerate(networks):
        ents += [["group", f"g{k}", None], *(["group__connection", [f"g{k}", name], None] for name in net.get("outages", ()))]
        vals += [["group", f"g{k}", "transfer_method", b64("dc_power_flow_n_1")],
                 ["group", f"g{k}", "penalty_n_1_overload", b64(PENALTY)]]
        if net["coarse"]:
            ents.append(["group", f"coarse{k}", None])
            vals.append(["group", f"coarse{k}", "new_stepduration", b64(2.0)])
        for n in net["nodes"]:
            ents += [["node", n, None], ["group__node", [f"g{k}", n], None]]
            ents += [["group__node", [f"coarse{k}", n], None]] if n in net["coarse"] else []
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
                         ["connection", name, "large_failure_method", b64("whole_flow" if line["together"] else "equal_circuit_share")]]
    return ents, vals


def rows_of_all(step) -> int:
    """The rows (one direction) of every outage that can matter in the solve *step*."""
    d = step.flex_data
    return candidates(d).join(d.n_1_case.select(pl.col("d", "t").cast(pl.Utf8), "c"), on=["d", "c"]).height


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


def in_service(line: dict, step: str) -> float:
    """The number of circuits of the *line* in service in the *step*, at least 1: of 2 circuits with an ``availability`` of 0.7, 1.4."""
    return max(1.0, line["circuits"] * line["available"][step])


def _outages(lines: dict[str, dict], step: str) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """``(line, share of it that fails)`` of the outages of the network of *lines*: those that leave it whole, those that split it.  Of a line whose circuits fail
    together also the outage of one, which the model has for the line itself only: what the others carry then is between what they carry before it and after the outage of all."""
    whole, split = [], []
    for name, line in lines.items():
        n = in_service(line, step)
        for share in ([1.0] if n == 1.0 else [1.0 / n] + ([1.0] if line["together"] else [])):
            joined = share < 1.0 or _joined(*line["ends"], [x["ends"] for other, x in lines.items() if other != name])
            (whole if joined else split).append((name, share))
    return whole, split


def _least_cost(net: dict, step: str) -> tuple[float, int]:
    """The least cost of the network in the step, CUR/h, and the number of outages checked."""
    lines = {name: line for name, line in net["lines"].items() if line["available"][step] > 0.0}
    outages, _split = _outages(lines, step)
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


@random_models
@METHODS
def test_the_cost_is_that_of_a_power_flow_per_outage(tmp_path_factory, method, series) -> None:
    networks = [_network(seed) for seed in of_series((*SEEDS, *COARSE_SEEDS), series)]
    ents, vals = _database(networks, method)
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt="n1_random", base_chain=["init"], entities=ents, values=vals)
    [step] = steps.values()
    rows = step.flex_data.n_1_rows
    assert (rows is None) == (method == "all_constraints")
    assert series != USUAL or rows is None or 0 < 3 * rows.height < rows_of_all(step)
    flows = {(p, t): v for p, t, v in utf8(step.solution.value("v_flow")).select("p", "t", "value").iter_rows()}
    overload = {t: {} for t in STEPS}
    for side in ("forward", "back"):
        for p, t, v in utf8(step.solution.value(f"vq_n_1_overload_{side}")).select("p", "t", "value").iter_rows():
            overload[t][p] = overload[t].get(p, 0.0) + v
    size = {p: unitsize(step, p) for net in networks for n in net["nodes"] for p in (f"{n}u", f"{n}x")}
    checked = overloaded = 0
    for seed, net in zip(of_series(SEEDS, series), networks):
        for t in STEPS:
            expected, outages = _least_cost(net, t)
            over = sum(v for p, v in overload[t].items() if p in net["lines"])
            cost = PENALTY * over + sum(
                flows[f"{n}u", t] * size[f"{n}u"] * net["cost"][n] + flows[f"{n}x", t] * size[f"{n}x"] * LAST_RESORT
                for n in net["nodes"])
            assert cost == pytest.approx(expected, rel=1e-6), (seed, t)
            checked += outages
            overloaded += over > 1e-6
    if series != USUAL:
        return
    networks = networks[:len(SEEDS)]
    assert checked > 50 and 0 < overloaded < 12, (checked, overloaded)     # rows that bind, and networks without overload
    assert any(v == 0.0 for net in networks for line in net["lines"].values() for v in line["available"].values())
    assert pl.Series([line["together"] for net in networks for line in net["lines"].values()]).any()
    circuits = [in_service(line, t) for net in networks for line in net["lines"].values() for t in STEPS if line["circuits"] == 2 and line["available"][t] > 0.0]
    assert circuits.count(1.0) > 2 and sum(1.0 < n < 2.0 for n in circuits) > 5     # one circuit left, and a part of the second


def _flows(lines: dict[str, dict], nodes: list[str], injected: np.ndarray) -> dict[str, float]:
    """The power flow of the network of *lines* (their ``left``: the share in service) with the power *injected* at the *nodes*."""
    at = {n: i for i, n in enumerate(nodes)}
    ends = np.zeros((len(lines), len(nodes)))
    for row, line in enumerate(lines.values()):
        ends[row, at[line["ends"][0]]], ends[row, at[line["ends"][1]]] = 1.0, -1.0
    susceptance = np.array([line["left"] * 100.0 / line["x"] for line in lines.values()])[:, None] * ends
    angle = np.linalg.lstsq(ends.T @ susceptance, injected, rcond=None)[0]
    return dict(zip(lines, susceptance @ angle, strict=True))


def _on_steps(net: dict) -> dict[str, dict[str, dict]]:
    """``{step: {line: values}}`` of the lines in service: ``available`` is the share of the capacity that they have in each step.  A line
    between two coarse nodes has the mean of both steps, and is out of service only when it is out in both."""
    out: dict[str, dict[str, dict]] = {t: {} for t in STEPS}
    for name, line in net["lines"].items():
        of_step = line["available"]
        if net["coarse"].issuperset(line["ends"]):
            of_step = dict.fromkeys(STEPS, sum(of_step.values()) / len(STEPS))
        for t in STEPS:
            if of_step[t] > 0.0:
                out[t][name] = {**line, "available": of_step, "left": 1.0}
    return out


def _line_flows(step, networks: list[dict]) -> dict[tuple[str, str], float]:
    """``{(line, step): MW}`` of the solution, from the first of the line's ``ends`` to the second."""
    ends = {name: tuple(line["ends"]) for net in networks for name, line in net["lines"].items()}
    return {(p, t): v * unitsize(step, p) * (1.0 if (source, sink) == ends[p] else -1.0) for p, source, sink, t, v in
            utf8(net_flow_values(step.solution, step.flex_data)).select("p", "source", "sink", "t", "value").iter_rows() if p in ends}


def _taken_by_lines(net: dict, lines: dict[str, dict], line_flow: dict[tuple[str, str], float], t: str) -> np.ndarray:
    """What the *lines* take from each node of *net* in the step *t*."""
    return np.array([sum(line_flow[name, t] * (1.0 if line["ends"][0] == n else -1.0) for name, line in lines.items() if n in line["ends"]) for n in net["nodes"]])


@random_models
@METHODS
def test_the_circuit_that_is_left_in_a_network_that_changes_within_a_coarse_step(tmp_path_factory, method, series) -> None:
    """A line with one flow for both steps is limited by the mean of its flows after an outage.  The outage of both circuits does not cover that of one here: after each of them the mean
    is within the rating and the overload that is paid for in its direction, and after the outage of one circuit it is at that limit."""
    networks = [_changing_network(seed) for seed in of_series(CHANGING_SEEDS, series)]
    ents, vals = _database(networks, method)
    [step] = _RUNS.get(tmp_path_factory, alt="n1_changing", base_chain=["init"], entities=ents, values=vals)[0].values()
    line_flow = _line_flows(step, networks)
    paid: dict[tuple[str, float], float] = {}         # MW in each direction, the mean of the steps
    for side, sign in (("forward", 1.0), ("back", -1.0)):
        values = var_values(step.solution, step.flex_data, f"vq_n_1_overload_{side}")       # None: no outage was violated, so no row has the variable
        for p, v in () if values is None else utf8(values).select("p", "value").iter_rows():
            paid[p, sign] = paid.get((p, sign), 0.0) + v / len(STEPS)
    for net in networks:
        [failing], narrow = net["outages"], list(net["lines"])[1]
        above = {}
        for share in (0.5, 1.0):
            mean = 0.0
            for t, lines in _on_steps(net).items():
                injected = _taken_by_lines(net, lines, line_flow, t)
                assert _flows(lines, net["nodes"], injected) == {name: pytest.approx(line_flow[name, t], abs=1e-3) for name in lines}
                left = {name: {**line, "left": 1.0 - share if name == failing else 1.0} for name, line in lines.items() if name != failing or share < 1.0}
                mean += _flows(left, net["nodes"], injected)[narrow] / len(STEPS)
            above[share] = {sign: sign * mean - net["lines"][narrow]["mw"] - paid.get((narrow, sign), 0.0) for sign in (1.0, -1.0)}
        assert max(above[share][sign] for share in above for sign in (1.0, -1.0)) < 1e-3, (failing, above)
        assert series != USUAL or any(above[0.5][sign] > -1e-3 and above[1.0][sign] < -0.1 for sign in (1.0, -1.0)), (failing, above)


@random_models
@METHODS
def test_the_tables_show_the_worst_of_a_power_flow_per_outage(tmp_path_factory, method, series) -> None:
    """The dispatch is the model's; the flows after each outage come from a power flow of the network that is left.  Per line and step the
    table has the largest |flow| / rating and the largest |flow| - rating of all of them (also of the outages whose row the model leaves
    out), each outage it names is one with the largest, and an outage that splits the network loses the flow of the line.  A node that
    balances over both steps has what its lines take from it in each step in place of its own dispatch."""
    from flextool.lean_parquet import read_lean_parquet

    networks = [_network(seed) for seed in of_series((*SEEDS, *COARSE_SEEDS), series)]
    ents, vals = _database(networks, method)
    steps, work, scenario = _RUNS.get(tmp_path_factory, alt="n1_random", base_chain=["init"], entities=ents, values=vals, results=True)
    folder = write_run_outputs(steps, work, scenario, tmp_path_factory.mktemp("n1_random_out"))
    [step] = steps.values()
    generation = {(p, t): v for p, t, v in utf8(step.solution.value("v_flow")).select("p", "t", "value").iter_rows()}
    size = {p: unitsize(step, p) for net in networks for n in net["nodes"] for p in (f"{n}u", f"{n}x")}
    line_flow = _line_flows(step, networks)

    def cells(name: str) -> dict[tuple, object]:
        """``{(*labels of the column, row): value}`` of the cells that are not empty."""
        table = read_lean_parquet(folder / f"{name}.parquet").without_first_level()
        return {(*column, row[-1]): v for i, column in enumerate(table.columns.rows())
                for row, v in zip(table.rows.rows(), table.values[f"c{i}"].to_list(), strict=True) if v is not None}

    loading, outage, lost, period = (cells(f"n_1_{name}") for name in ("loading_dt_e", "worst_outage_dt_e", "lost_dt_e", "loading_d_e"))
    expected_loading, expected_overload, expected_lost, priced = {}, {}, {}, {}
    for net in networks:
        for t, lines in _on_steps(net).items():
            if net["coarse"]:
                injected = _taken_by_lines(net, lines, line_flow, t)
            else:
                injected = np.array([generation[f"{n}u", t] * size[f"{n}u"] + generation[f"{n}x", t] * size[f"{n}x"] - net["demand"][n][t]
                                     for n in net["nodes"]])
            before = _flows(lines, net["nodes"], injected)
            assert before == {name: pytest.approx(line_flow[name, t], abs=1e-3) for name in lines}
            whole, split = _outages(lines, t)
            same_lines = len({frozenset(there) for there in _on_steps(net).values()}) == 1
            after: dict[str, dict[str, tuple[float, float]]] = {name: {} for name in lines}     # line: {outage: (flow, rating)}
            covered: dict[str, dict[str, float]] = {name: {} for name in lines}     # line: {outage: loading}, of the outages that one of all circuits covers
            for failing, share in whole:
                left = {name: {**line, "left": 1.0 - share if name == failing else 1.0} for name, line in lines.items()
                        if name != failing or share < 1.0}
                called = failing + ("__all_circuits" if in_service(lines[failing], t) > 1.0 and share == 1.0 else "")
                # Of a line with one flow for two steps with other lines in service all rows are there.
                itself = share < 1.0 and (failing, 1.0) in whole and (same_lines or not net["coarse"].issuperset(lines[failing]["ends"]))
                for name, mw in _flows(left, net["nodes"], injected).items():
                    line = left[name]
                    rating = line["left"] * line["mw"] * line["circuits"] * line["available"][t] * line["ratio"]
                    if itself and name != failing:
                        covered[name][called] = abs(mw) / rating
                    else:
                        after[name][called] = (mw, rating)
            for name, flows in after.items():
                if not flows:
                    continue
                full = {o: abs(mw) / rating for o, (mw, rating) in flows.items()}
                over = {o: abs(mw) - rating for o, (mw, rating) in flows.items()}
                expected_loading[name, "loading", t] = max(full.values())
                expected_overload[name, "overload", t] = max(0.0, *over.values())
                # The first by name of equal ones, which can be a covered one where no outage changes the flow of the line.
                assert (full | covered[name])[outage[name, "outage", t]] == pytest.approx(max(full.values()), abs=2e-6), (name, t)
                if max(over.values()) > 1e-3:
                    assert over[outage[name, "overload_outage", t]] == pytest.approx(max(over.values()), abs=1e-3), (name, t)
                else:
                    assert (name, "overload_outage", t) not in outage
                if not net["coarse"]:           # the model prices the two directions apart, in hours that stand for 4380 of the year
                    priced[name] = priced.get(name, 0.0) + 4380.0 * sum(
                        max(0.0, *(sign * mw - rating for mw, rating in flows.values())) for sign in (1.0, -1.0))
            for failing, share in split:
                called = failing + ("__all_circuits" if in_service(lines[failing], t) > 1.0 else "")
                expected_lost[called, t] = abs(before[failing])
    assert {k: v for k, v in loading.items() if k[1] == "loading"} == {k: pytest.approx(v, abs=1e-5) for k, v in expected_loading.items()}
    assert {k: v for k, v in loading.items() if k[1] == "overload"} == {k: pytest.approx(v, abs=1e-3) for k, v in expected_overload.items()}
    assert lost == {k: pytest.approx(v, abs=1e-3) for k, v in expected_lost.items()}
    assert {name: period[name, "overload_energy", "p2020"] for name in priced} == {k: pytest.approx(v, abs=10.0) for k, v in priced.items()}
    if series != USUAL:
        return
    assert expected_lost and max(expected_overload.values()) > 1.0 and min(expected_loading.values()) < 0.9
    # Some line with one flow for both steps has an overload in both.
    assert any(net["coarse"].issuperset(line["ends"]) and all(expected_overload.get((name, "overload", t), 0.0) > 1.0 for t in STEPS)
               for net in networks for name, line in net["lines"].items())


@random_models
@pytest.mark.parametrize("kind", ["ratio_1", "coarse", "invest", "rolls", "integers", "integers_coarse", "integers_rolls"])
@pytest.mark.parametrize("save_memory", [False, True], ids=["in_process", "save_memory"])
def test_repeated_solves_cost_what_one_solve_costs(tmp_path_factory, capsys, kind, save_memory, series) -> None:
    """The violated outages alone give the cost of all of them (guards ``_n_1_rounds`` and ``_n_1_check``, which only one side uses), with
    HiGHS in this process and, as with ``--save-memory``, in one of its own."""
    seeds = {"coarse": range(30, 42), "integers": (3, 4), "integers_coarse": (30, 31), "integers_rolls": (20, 21)}.get(kind, range(20, 26))
    networks = [_network(seed, ratio=None if "rolls" in kind else 1.0, coarse="coarse" in kind) for seed in of_series(seeds, series)]
    extra: list = []
    if kind == "invest":
        extra = [["solve", SOLVE, name, names(["p2020"])] for name in ("invest_periods", "realized_invest_periods")]
        extra += [["connection", line, name, b64(value)] for net in networks for line in net["lines"] for name, value in (
            ("invest_method", "invest_no_limit"), ("invest_cost", 1.0), ("lifetime_technical", 20.0), ("discount_rate", 5.0))]
    elif "rolls" in kind:
        extra = list(ROLLING)
    if "integers" in kind:
        extra += [["solve", SOLVE, "solver_mip_gap", b64(0.0)]]
        for net in networks:
            for n, size in net["size"].items():
                extra += [["unit", f"{n}u", name, b64(value)] for name, value in (
                    ("existing", 2.0), ("virtual_unitsize", size / 2.0), ("startup_method", "integer"), ("startup_cost", 10.0),
                    ("conversion_method", "min_load_efficiency"), ("min_load", 0.4), ("efficiency_at_min_load", 0.5), ("efficiency", 0.6))]
    cost, rows = {}, {}
    for method in ("all_constraints", "violated_constraints"):
        ents, vals = _database(networks, method)
        replaced = {tuple(str(x) for x in v[:3]) for v in extra}
        vals = [v for v in vals if tuple(str(x) for x in v[:3]) not in replaced] + extra
        steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=f"n1_{kind}_{method[:3]}_{int(save_memory)}", base_chain=["init"], entities=ents, values=vals,
                                      warm=not save_memory)
        cost[method] = sum(step.obj for step in steps.values())
        rows[method] = [step.flex_data.n_1_rows for step in steps.values()]
        assert len(steps) == (2 if "rolls" in kind else 1)
    assert cost["violated_constraints"] == pytest.approx(cost["all_constraints"], rel=1e-7)
    assert all(r is None for r in rows["all_constraints"])
    assert series != USUAL or all(0 < 2 * r.height < rows_of_all(step) for r, step in zip(rows["violated_constraints"], steps.values()))
    # The console says "secure" only without an overload in the report, and counts the rows that the LP has.
    said = [line.split(": ", 1)[1] for line in capsys.readouterr().out.splitlines() if line.startswith("N-1 security of solve")]
    for step, line in zip(steps.values(), said, strict=True):
        d = step.flex_data
        over = line_report(d, step.solution, Steps(d, None))["overload"].max()
        assert line.startswith("N-1 secure") == (over == 0.0) and (over == 0.0 or f"up to {over:.4g} MW" in line)
        whole = copy.copy(d)
        whole.n_1_rows = None
        assert f"{rating_rows(d)} of {rating_rows(whole)} rows" in line
