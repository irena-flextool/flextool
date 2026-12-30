"""N-1 security with a unit at several nodes of the network in fixed shares (``fixed_flow_share``): it fails, and replaces other failures, as if it stood at one
node that is joined to them (``engine/model/_n_1_injection.py``, ``FlexData.n_1_split_node``).

**Two networks that are the same.**  *Reduced*: a triangle A, B, C of three equal lines, and U at A 0.6 and B 0.4.  *Full*: C-A and C-B as there, and a node R with lines to A
(susceptance 2.5 of theirs) and B (5/3).  Without R these two are one line A-B of 2.5 · 5/3 / (2.5 + 5/3) = 1, and what U gives at R comes in at A with 2.5 / (2.5 + 5/3) = 0.6 and at B with 0.4.
So each case gives the same in both.  Hand values, CUR per hour.

**U fails.**  Demand A 60, B 40.  U (100 MW) costs 10 CUR/MWh, L at A 100 and holds no reserve, G at C 30 and holds the reserve.  With h MW from L, U = 100 − h.  Of a MW from C
to A 2/3 are on C-A, of one to B 1/3: 0.6 · 2/3 + 0.4 · 1/3 = 8/15 of what G gives in the place of U.  U and L serve the demands but for 0.4 h, which L brings to B, 0.4 h / 3 of it over C, against the
way to A.  So after a loss of F: C-A = 8/15 F − 2/15 h.

* no limit: 1000.  C-A 50 MW, F = U = 100 − h: 53.33 − 2/3 h ≤ 50: h = 5: 950 + 500 = **1450**.  (All of U lost at A: 2/3 F and 2875.)
* C-A 25 MW: h = 42.5: 575 + 4250 = **4825**.  U of 2 × 50 MW at 25 MW: *equal_subunit_share*: F = U / 2: h = 25/6: **1375**.  Where U holds reserve too, (U + own) / 2 fails with own = h, and the
  h / 2 that are left replace a part where U is: F = (100 − h) / 2: 50 − h / 2 from the group, and h / 2 of it changes no flow: 8/15 (50 − h) − 2/15 h ≤ 25: h = 2.5: **1225**.  A full subunit, F = 50: h = 12.5: **2125**.
* *Downward*: a supply of 60 at A and 40 at B in the place of the demands, and consumers in the place of the units, with downward reserve: 1450.  *From a storage* outside the network, for nothing: 500.
* U without an input and with a profile of 1 at A, at B or at both: 1450.

**U replaces.**  Demand 90 at C.  K at C (10 CUR/MWh) fails, U (20, 200 MW) holds the reserve, H at C (100) has none.  C-A 45 MW: 8/15 K ≤ 45: K = 84.375, H = 5.625: 843.75 + 562.5 = **1406.25**.
(With A and B deployed apart B alone would bring all of it: 900.)  *A line that splits*: K at X behind a line X-C with ``large_failure_ratio`` 1 at C: the same.

**A line between the nodes of the split.**  Only k joins W and T, with ratio 1 at T.  Demand 40 at T.  U (10 CUR/MWh, 200 MW) is at W 0.5 and T 0.5 and holds reserve, L at T costs 60 and has none.  k brings U / 2, and
after its outage U cannot give more at T alone: U = 0: **2400**.  With ratio 0: 400."""
from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np
import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model._n_1_flows import Steps, _line_flows
from flextool.engine.output._n_1_report import line_report
from tests.db_utils import storage_rows
from tests.engine._unit_db import RunCache, b64, unitsize, utf8
from tests.model._n_1_db import SOLVE, by_index
from tests.model._split_units import side_by_side
from tests.model.test_lines_in_service_reserve import checked, decides, in_service, new, per_hour, secure
from tests.model.test_n_1_injection import LINK, UNIT, Model, _benders, _mw, _outages, _tables, _twice

pytestmark = pytest.mark.solver

_RUNS = RunCache()
METHODS = pytest.mark.parametrize("rounds", ["all_constraints", "violated_constraints"])
#: Where :func:`test_split_units` shows for the same kind of outage that both methods have one cost.
ONE_METHOD = pytest.mark.parametrize("rounds", [pytest.param("all_constraints", marks=pytest.mark.release_only), "violated_constraints"])
SHARES = {"A": 0.6, "B": 0.4}
WIDE = 1000.0
NODES = list("ABCDEFRXWT")


def _places(network: str, shares: "dict[str, float] | None" = None) -> "dict[str, dict]":
    """``{node: values}`` of the arcs of a unit at the removed node R."""
    return {"R": {}} if network == "full" else {n: {"fixed_flow_share": share} for n, share in (shares or SHARES).items()}


def _network(network: str, limit: float = WIDE, *, demand: "dict | None" = None, more: "dict | None" = None, fails: tuple[str, ...] = (), **kwargs) -> Model:
    """The *full* or the *reduced* network with C-A of *limit* MW, the lines *more*, and the outage list *fails* (lines)."""
    lines = {"ca": ("CA", {"existing": limit}), "cb": ("CB", {"existing": WIDE})}
    lines |= ({"ra": ("RA", {"existing": WIDE, "reactance": 0.04}), "rb": ("RB", {"existing": WIDE, "reactance": 0.06})} if network == "full"
              else {"ab": ("AB", {"existing": WIDE})})
    model = Model(lines=lines | (more or {}), demand=demand or {"A": 60.0, "B": 40.0}, **kwargs)
    model.add("group", "protected", n_1_monitored_lines="yes")
    for line in ("ca", "cb"):
        model.add("group__connection", ["protected", line])
    for line in fails:
        model.add("group__connection", ["net", line])
    return model


def _plant(model: Model, name: str, places: "dict[str, dict]", cost: float, mw: float = WIDE, *, side: str = "output", held: "float | None" = None, ratio: float = 0.0,
           reserve: "dict | None" = None, listed: bool = True, **values) -> Model:
    """A unit at the *places* ``{node: values of its arc}``, with the reserve *held* (``max_share``) there or a *ratio* above 0: an outage of the group's list, where it is *listed*."""
    model.__dict__.setdefault("prices", {})[name] = cost
    model.add("unit", name, **{"existing": mw, "conversion_method": "none", **values})
    for n, given in places.items():
        model.add(f"unit__{side}Node", [name, n], other_operational_cost=cost, **given)
        if held is not None or ratio > 0.0:
            model.add(UNIT, ["fast", model.ud, name, n], max_share=held or 0.0, **({"large_failure_ratio": ratio} if ratio > 0.0 else {}), **(reserve or {}))
    return model.add("group__unit", ["net", name]) if ratio > 0.0 and listed else model


def _solve(tmp_path_factory, model: Model, *extra, rounds: str = "all_constraints"):
    entities, values = model.entities, [*model.values, ["solve", SOLVE, "n_1_solve_method", b64(rounds)], *extra]
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt="split_unit", base_chain=["init"], entities=entities, values=values)
    [step] = steps.values()
    return step


class Case(NamedTuple):
    """Networks ``{version: model}`` that must give the same: the *cost* per hour, and MW of some units in every step.  A line q that is built costs *x* per hour."""
    networks: dict[str, Model]
    cost: float
    mw: dict[str, float]
    x: float = 0.0


def _pair(make, cost: float, *, x: float = 0.0, **mw: float) -> Case:
    """The full and the reduced network of *make* ``(network) -> Model``."""
    return Case({network: make(network) for network in ("full", "reduced")}, cost, mw, x)


def _seen(step, networks: "dict[str, Model]") -> "dict[str, dict]":
    """What a user sees of each of the *networks* ``{key: model}`` of a solve: the cost per hour of its units, what each gives in each step, the flows of the lines C-A and C-B, and the largest
    loading of each after an outage with that outage."""
    d, steps = step.flex_data, Steps(step.flex_data, None)
    lines = [(key, name) for key, model in networks.items() for name in ("ca", "cb") if ["connection", name, None] in model.entities]
    along = dict(zip(lines, _line_flows(d, step.solution, steps, pl.DataFrame({"p": [key + name for key, name in lines]})), strict=True)) if lines else {}
    report, moved = line_report(d, step.solution, steps), utf8(step.solution.value("v_flow"))
    out = {}
    for key, model in networks.items():
        units, nodes = {key + name: name for name in model.prices}, [key + n for n in NODES]
        rows = moved.filter(pl.col("p").is_in(list(units)) & (pl.col("source").is_in(nodes) | pl.col("sink").is_in(nodes)))
        dispatch = {(units[p], t): v * unitsize(step, p) for p, t, v in rows.group_by("p", "t").agg(pl.col("value").sum()).sort("p", "t").iter_rows()}
        after = report.filter(pl.col("connection").str.starts_with(key)).select("connection", "time", "outage", "flow_after").iter_rows()
        out[key] = {"cost": sum(mw * model.prices[p] for (p, _t), mw in dispatch.items()) / rows["t"].n_unique(), "dispatch": dispatch,
                    "flows": {(name, t): v for (of, name), row in along.items() if of == key for t, v in enumerate(row)},
                    "after": {(p.removeprefix(key), t, o.removeprefix(key)): v for p, t, o, v in after}}
    return out


def _all(tmp_path_factory, cases: "dict[str, Case]", *extra, rounds: str = "all_constraints") -> "tuple[object, dict[tuple[str, str], dict]]":
    """Solve all networks of the *cases* in one model, with the solve method *rounds*.  Each has the cost and the dispatch of its case, those of one case are alike in all that is seen, all
    are N-1 secure, and nothing costs but the units and the lines built.  The solve, and what is seen of each ``{(case, version): …}``."""
    networks = {(name, version): f"{name}.{version[0]}." for name, case in cases.items() for version in case.networks}
    models = {key: cases[name].networks[version] for (name, version), key in networks.items()}
    step = _solve(tmp_path_factory, side_by_side(models), *extra, rounds=rounds)
    built = in_service(step) if any(case.x for case in cases.values()) else {}
    of_network = _seen(step, models)
    seen = {at: of_network[key] for at, key in networks.items()}
    for (name, version), key in networks.items():
        case, one = cases[name], seen[name, version]
        one["cost"] += case.x * built.get(f"{key}q", 0.0)
        assert one["cost"] == pytest.approx(case.cost, rel=1e-6), (name, version)
        for (p, _t), mw in one["dispatch"].items():
            assert p not in case.mw or mw == pytest.approx(case.mw[p], abs=1e-3), (name, version, p)
        first = seen[name, next(iter(case.networks))]
        for what in ("dispatch", "flows", "after"):
            assert one[what] == pytest.approx(first[what], abs=1e-3), (name, version, what)
    assert per_hour(step) == pytest.approx(sum(one["cost"] for one in seen.values()), rel=1e-6)
    checked(step)
    assert secure(step) and (step.flex_data.n_1_injection_blocks is None) == (rounds == "all_constraints")
    split = {str(p) for p in step.flex_data.n_1_split_node["p"].unique()}
    assert split and not any(".f." in p for p in split)
    return step, seen


# ─── the unit fails ────────────────────────────────────────────────────────


def _fails(network: str, limit: float = WIDE, *, held: "float | None" = None, ratio: float = 1.0, shares: "dict | None" = None, fails: tuple[str, ...] = (), more: "dict | None" = None,
           places: "dict | None" = None, plant: "dict | None" = None, **kwargs) -> Model:
    model = _network(network, limit, fails=fails, more=more, **kwargs)
    _plant(model, "U", places or _places(network, shares), 10.0, held=held, ratio=ratio, **{"mw": 100.0, **(plant or {})})
    _plant(model, "L", {"A": {}}, 100.0)
    return _plant(model, "G", {"C": {}}, 30.0, held=1.0)


TWO = {"mw": 2.0, "virtual_unitsize": 50.0}
INTEGER = {**TWO, "startup_method": "integer", "startup_cost": 0.0}


def _downward(network: str, limit: float, plant: dict) -> Model:
    """Consumers in the place of the units; what they make goes to a node outside the network."""
    model = _network(network, limit, demand={"A": -60.0, "B": -40.0}, ud="down")
    model.add("node", "products", node_type="commodity").add("commodity", "product", price=0.0).add("commodity__node", ["product", "products"])
    for name, places, cost, values in (("U", _places(network), 10.0, {"ratio": 1.0, **plant}), ("L", {"A": {}}, 100.0, {}), ("G", {"C": {}}, 30.0, {"held": 1.0})):
        _plant(model, name, places, cost, side="input", conversion_method="constant_efficiency", efficiency=1.0, **values)
        model.add("unit__outputNode", [name, "products"])
    return model


def _from_a_storage(network: str) -> Model:
    model = _network(network, 50.0)
    model.add("node", "store", node_type="balance", penalty_up=10000.0, penalty_down=10000.0)
    entities, values = storage_rows("store", unit_size_energy=1.0, number_of_existing_storages=10000.0, storage_state_start=1.0, storage_start_end_method="fix_start", pack=b64, described=True)
    model.entities, model.values = model.entities + entities, model.values + values
    _plant(model, "U", _places(network), 0.0, 100.0, ratio=1.0, conversion_method="constant_efficiency", efficiency=1.0).add("unit__inputNode", ["U", "store"])
    _plant(model, "L", {"A": {}}, 100.0)
    return _plant(model, "G", {"C": {}}, 30.0, held=1.0)


def _with_profile(network: str, nodes: str) -> Model:
    model = _fails(network, 50.0, plant={"mw": 200.0}).add("profile", "wind", profile=0.5)
    for n in "R" if network == "full" else nodes:
        model.add("unit__node__profile", ["U", n, "wind"], profile_method="upper_limit")
    return model


def _coarse(network: str) -> Model:
    """Demands of 40 and 160 % in the two hours, which the network balances over both: as with the mean in each."""
    model = _fails(network, 50.0, demand={n: by_index("time", {"t0001": -0.4 * mw, "t0002": -1.6 * mw}) for n, mw in (("A", 60.0), ("B", 40.0))})
    model.values.append(["group", "net", "new_stepduration", b64(2.0)])
    return model


def _with_zero(shares: "dict[str, float]") -> Case:
    """0.6 and 0.4 with a third share of 0 count as shares of 1; a node with the share 0 is none of the split, also without a ratio there.  With all of the
    unit at A, 40 MW go on to B, 40 / 3 of them over C: after the outage 2/3 · (100 − h) − 13.33 ≤ 50, h = 5 again."""
    model = _fails("reduced", 50.0, places={n: {"fixed_flow_share": share} for n, share in shares.items() if share > 0.0})
    for n, share in shares.items():
        if share == 0.0:
            model.add("unit__outputNode", ["U", n], other_operational_cost=10.0, fixed_flow_share=share)
    return Case({"reduced": model}, 1450.0, {"U": 95.0, "L": 5.0})


def _on_both_sides(ratio: float, cost: float) -> Case:
    """The reserve of a split unit counts on neither side of the line whose outage parts its nodes."""
    model = Model(lines={"k": ("WT", {"existing": WIDE})}, demand={"T": 40.0}).reserve("k", "T", 0.0, cls=LINK, large_failure_ratio=ratio)
    _plant(model, "U", _places("reduced", {"W": 0.5, "T": 0.5}), 10.0, 200.0, held=1.0)
    return Case({"reduced": _plant(model, "L", {"T": {}}, 60.0)}, cost, {})


def _in_two_networks() -> Case:
    """Half of U in each of two triangles, 0.6 and 0.4 there: 100 MW, a half in each: in the first C-A of 25 MW is the 50 MW of the other cases.
    There h MW from L: C-A = 8/15 (50 - h) - 2/15 h <= 25: h = 2.5.  So U gives 95, and in the second, where no line is full, G2 gives the 2.5 that are missing."""
    model = _network("reduced", 25.0, demand={"A": 30.0, "B": 20.0, "D": 30.0, "E": 20.0},
                     more={"ca2": ("FD", {"existing": WIDE}), "cb2": ("FE", {"existing": WIDE}), "ab2": ("DE", {"existing": WIDE})})
    _plant(model, "U", {n: {"fixed_flow_share": share} for n, share in (("A", 0.3), ("B", 0.2), ("D", 0.3), ("E", 0.2))}, 10.0, 100.0, ratio=1.0)
    for name, n, cost, held in (("L", "A", 100.0, None), ("L2", "D", 100.0, None), ("G", "C", 30.0, 1.0), ("G2", "F", 30.0, 1.0)):
        _plant(model, name, {n: {}}, cost, held=held)
    return Case({"reduced": model}, 950.0 + 250.0 + 75.0, {"U": 95.0, "L": 2.5, "G2": 2.5})


def _share_method(held: "float | None", failure: str = "equal_subunit_share") -> dict:
    return {"held": held, "plant": TWO | {"large_failure_method": failure}}


def _linear_cases() -> "dict[str, Case]":
    """Every case whose units have no whole numbers."""
    fails = {"wide": (WIDE, 0.0, 1000.0, {}), "50": (50.0, 5.0, 1450.0, {}), "25": (25.0, 42.5, 4825.0, {}), "50 lines": (50.0, 5.0, 1450.0, {"fails": ("ca", "cb")}),
             "share": (25.0, 25 / 6, 1375.0, _share_method(None)), "share and own": (25.0, 2.5, 1225.0, _share_method(1.0)),
             "full": (25.0, 12.5, 2125.0, _share_method(None, "full_subunit_always"))}
    cases = {name: _pair(lambda network, limit=limit, values=values: _fails(network, limit, **values), cost, U=100.0 - h, L=h, G=0.0)
             for name, (limit, h, cost, values) in fails.items()}
    cases |= {f"profile {nodes}": _pair(lambda network, nodes=nodes: _with_profile(network, nodes), 1450.0, U=95.0, L=5.0) for nodes in ("A", "B", "AB")}
    cases |= {f"replaces {behind}": _pair(lambda network, behind=behind: _replaces(network, behind_a_line=behind), 1406.25, K=84.375, H=5.625, U=0.0) for behind in (False, True)}
    return cases | {"storage": _pair(_from_a_storage, 500.0, U=95.0, L=5.0), "coarse": _pair(_coarse, 1450.0, U=95.0, L=5.0), "zero": _with_zero({"A": 0.6, "B": 0.4, "C": 0.0}),
                    "all at A": _with_zero({"A": 1.0, "B": 0.0}), "parted": _on_both_sides(1.0, 2400.0), "parted no ratio": _on_both_sides(0.0, 400.0), "two": _in_two_networks()}


@METHODS
def test_split_units(tmp_path_factory, rounds) -> None:
    step, seen = _all(tmp_path_factory, _linear_cases(), rounds=rounds)
    for (name, _version), one in seen.items():
        after = {p: abs(v) for (p, _t, o), v in one["after"].items() if o == "U (fast up)"}
        if name in ("wide", "50", "25", "50 lines"):
            h = one["dispatch"]["L", "t0001"]
            assert after["ca"] == pytest.approx(8 / 15 * (100.0 - h) - 2 / 15 * h, abs=1e-3), name
        if name.startswith("replaces"):
            after = {p: abs(v) for (p, _t, _o), v in one["after"].items()}
            assert after["ca"] == pytest.approx(45.0, abs=1e-3) and after["cb"] == pytest.approx(84.375 - 45.0, abs=1e-3), name
    outages = [o for o, kind in _outages(step) if kind == "unit"]
    assert {"50.f.U (fast up)", "50.r.U (fast up)", "zero.r.U (fast up)", "two.r.U at two.r.A and 1 more (fast up)", "two.r.U at two.r.D and 1 more (fast up)"} <= set(outages)


@ONE_METHOD
def test_units_in_whole_numbers_and_consumers(tmp_path_factory, rounds) -> None:
    cases = {method: _pair(lambda network, method=method: _fails(network, 25.0, plant=INTEGER | {"large_failure_method": method}), 2125.0, U=87.5, L=12.5)
             for method in ("full_subunit_when_online", "exact_subunit")}
    consumers = {"whole": (50.0, {"mw": 100.0}, 5.0, 1450.0), "share": (25.0, TWO | {"large_failure_method": "equal_subunit_share"}, 25 / 6, 1375.0),
                 "own": (25.0, TWO | {"large_failure_method": "equal_subunit_share", "held": 1.0}, 2.5, 1225.0), "full": (25.0, TWO | {"large_failure_method": "full_subunit_always"}, 12.5, 2125.0),
                 "online": (25.0, INTEGER | {"large_failure_method": "full_subunit_when_online"}, 12.5, 2125.0), "exact": (25.0, INTEGER | {"large_failure_method": "exact_subunit"}, 12.5, 2125.0)}
    cases |= {name: _pair(lambda network, limit=limit, plant=plant: _downward(network, limit, plant), cost, U=100.0 - h, L=h) for name, (limit, plant, h, cost) in consumers.items()}
    step, _seen_of = _all(tmp_path_factory, cases, ["solve", SOLVE, "solver_mip_gap", b64(0.0)], rounds=rounds)
    assert {f"{name}.{v}.U (fast down)" for name in consumers for v in "fr"} <= {o for o, _kind in _outages(step)}


def test_in_a_region_of_a_benders_solve(tmp_path_factory) -> None:
    """The split node stays with the region that has its nodes: U = 95 in each of the 48 hours, at A and B together."""
    [step] = _benders(tmp_path_factory, "split_unit_benders", _fails("reduced", 50.0), region_A="ABC")
    assert step.is_benders and list(_mw(step, "U").values()) == pytest.approx([95.0] * 48, abs=1e-2)


# ─── the unit replaces others ──────────────────────────────────────────────


def _replaces(network: str, *, behind_a_line: bool = False, shares: "dict | None" = None) -> Model:
    more = {"xc": ("XC", {"existing": WIDE})} if behind_a_line else None
    model = _network(network, 45.0, demand={"C": 90.0}, more=more, fails=("xc",) if behind_a_line else ())
    if behind_a_line:
        _plant(model, "K", {"X": {}}, 10.0).reserve("xc", "C", 0.0, cls=LINK, large_failure_ratio=1.0)
    else:
        _plant(model, "K", {"C": {}}, 10.0, ratio=1.0)
    _plant(model, "U", _places(network, shares), 20.0, 200.0, held=1.0)
    return _plant(model, "H", {"C": {}}, 100.0)


# ─── lines in whole units ──────────────────────────────────────────────────


def _beside_a_new_line(network: str, case: str, q: "dict | None") -> Model:
    more = None if q is None else {"q": ("CA", q)}
    if case == "fails":
        return _fails(network, 25.0, more=more)
    out = _network(network, 45.0, demand={"C": 180.0}, more=more)
    _plant(_plant(out, "K", {"C": {}}, 10.0, ratio=1.0), "U", _places(network), 20.0, 200.0, held=1.0)
    return _plant(out, "H", {"C": {}}, 100.0)


@ONE_METHOD
def test_new_lines_and_a_new_unit(tmp_path_factory, rounds) -> None:
    """q beside C-A, x per hour.  Built, the solve must cost what one with q as an existing line costs, which has no unknown after an outage, and x more; else what one without q does."""
    plain = {f"{case} {q}.": _beside_a_new_line("reduced", case, line) for case in ("fails", "replaces") for q, line in (("without", None), ("there", {"existing": 45.0}))}
    alone = _solve(tmp_path_factory, side_by_side(plain))
    cost = {key: one["cost"] for key, one in _seen(alone, plain).items()}
    assert per_hour(alone) == pytest.approx(sum(cost.values()), rel=1e-6)
    cases = {}
    for name, case, x in (("cheap", "fails", 200.0), ("dear", "fails", 4000.0), ("replaces", "replaces", 200.0)):
        without, there = cost[f"{case} without."], cost[f"{case} there."] + x
        assert abs(there - without) > 100.0
        cases[name] = _pair(lambda network, case=case, x=x: _beside_a_new_line(network, case, new(45.0, x)), min(without, there), x=x)
    built = {"mw": 0.0, "virtual_unitsize": 100.0, "invest_method": "invest_total", "invest_max_total": 100.0, "invest_cost": 0.0, "discount_rate": 0.0, "lifetime_technical": 40.0}
    cases["unit"] = _pair(lambda network: _fails(network, 50.0, plant=built), 1450.0, U=95.0, L=5.0)
    step, _seen_of = _all(tmp_path_factory, cases, *decides(), rounds=rounds)
    invested = dict(utf8(step.solution.value("v_invest_p")).group_by("p").agg(pl.col("value").sum()).iter_rows())
    assert all(invested[f"unit.{v}.U"] * unitsize(step, f"unit.{v}.U") >= 95.0 - 1e-3 for v in "fr")


# ─── results ───────────────────────────────────────────────────────────────


def test_the_tables_name_the_unit(tmp_path_factory) -> None:
    _steps, cells = _tables(tmp_path_factory, "split_unit_tables", _fails("reduced", 50.0))
    assert cells("n_1_loading_dt_e")["ca", "loading"] == _twice(1.0)
    assert cells("n_1_worst_outage_dt_e")["ca", "outage"] == _twice("U (fast up)")
    assert cells("n_1_worst_outage_d_e")["ca", "outage_kind"] == ["unit"]


# ─── input errors ──────────────────────────────────────────────────────────


def _without(model: Model, entity: list, parameter: "str | None" = None) -> Model:
    model.values = [v for v in model.values if not (v[1] == entity and parameter in (None, v[2]))]
    if parameter is None:
        model.entities = [e for e in model.entities if e[1] != entity]
    return model


def _given(model: Model, entity: list, parameter: str, value: float) -> Model:
    model = _without(model, entity, parameter)
    model.values.append([UNIT, entity, parameter, b64(value)])
    return model


AT_B = ["fast", "up", "U", "B"]


#: ``{case: (model, message)}``, a name of an entity in the message after §.
_ERRORS = {
    "ratio": (_without(_fails("reduced"), AT_B, "large_failure_ratio"), "'§U' .fast up.: large_failure_ratio §A 1, §B none"),
    "own_reliability": (_given(_fails("reduced", held=1.0), AT_B, "reliability", 0.9), "'§U' .fast up.: reliability §A 1, §B 0.9"),
    "reliability": (_given(_replaces("reduced"), AT_B, "reliability", 0.9), "'§U' .fast up.: reliability §A 1, §B 0.9"),
    "one_link": (_without(_replaces("reduced"), AT_B), "'§U' .fast up.: no reserve__upDown__unit__node at §B"),
    "group": (_without(_replaces("reduced"), ["area", "B"]), "'§U' .fast up.: reserve groups §A §area, §B none"),
    "own_use": (_fails("reduced").add("unit__inputNode", ["U", "A"]), "'§U' has flows at the nodes §A, §B, not only.*fixed_flow_share"),
    "another_output": (_fails("reduced").add("unit__outputNode", ["U", "C"]), "'§U' has flows at the nodes §A, §B, §C.*fixed_flow_share"),
    "varying": (_fails("reduced", places={"A": {}, "B": {}}), "'§U' has flows at the nodes §A, §B[.].*fixed_flow_share"),
}


def test_input_errors(tmp_path_factory) -> None:
    """All are in one message."""
    with pytest.raises(FlexToolConfigError) as error:
        _solve(tmp_path_factory, side_by_side({f"{case} ": model for case, (model, _message) in _ERRORS.items()}))
    for case, (_model, message) in _ERRORS.items():
        assert re.search("unit " + message.replace("§", f"{case} "), str(error.value)), case


def test_the_share_of_a_start_up_input_is_no_split(tmp_path_factory) -> None:
    """A *startup_only* input has no flow, so U is at B only: the error is that of its share, not of unlike reserves at A and B."""
    model = _plant(_network("reduced"), "K", {"C": {}}, 10.0, ratio=1.0)
    _plant(model, "U", {"A": {"fixed_flow_share": 0.5, "startup_input_method": "startup_only"}, "B": {"fixed_flow_share": 0.5}}, 20.0, side="input", held=1.0)
    _without(model, ["fast", "up", "U", "A"])
    with pytest.raises(FlexToolConfigError, match="unit 'U', inputs: A has a share, but with startup_input_method startup_only it has no flow"):
        _solve(tmp_path_factory, model)


@pytest.mark.parametrize("case", [_fails, _replaces])
def test_the_nodes_of_a_split_must_be_joined_in_every_step(tmp_path_factory, case) -> None:
    model = case("reduced")
    for line in ("ab", "ca"):
        model.values.append(["connection", line, "availability", by_index("time", {"t0001": 1.0, "t0002": 0.0})])
    with pytest.raises(FlexToolConfigError, match="unit 'U' at A, B, .*t0002.*ab, ca"):
        _solve(tmp_path_factory, model)


def test_a_line_that_the_solve_can_retire_does_not_join_the_nodes(tmp_path_factory) -> None:
    model = _fails("reduced")
    model.values.append(["connection", "ca", "availability", by_index("time", {"t0001": 0.0, "t0002": 0.0})])
    _solve(tmp_path_factory, model)
    model.values = [v for v in model.values if v[:3] != ["connection", "ab", "existing"]]
    model.values += [["connection", "ab", name, b64(value)] for name, value in new(WIDE, 1.0, existing=1.0, invest_method="retire_no_limit").items() if name != "reactance"]
    with pytest.raises(FlexToolConfigError, match="can build or retire does not count.*unit 'U' at A, B, .*do not count: ab, ca"):
        _solve(tmp_path_factory, model, *decides())


def test_a_unit_that_is_no_outage_and_holds_no_reserve_may_have_any_split(tmp_path_factory) -> None:
    model = _without(_fails("reduced"), ["net", "U"]).add("group__connection", ["net", "cb"])
    model = _without(model, AT_B, "large_failure_ratio")
    step = _solve(tmp_path_factory, model)
    assert np.isclose(per_hour(step), 1000.0) and _outages(step) == []
