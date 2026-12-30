"""``fixed_flow_share``: a unit whose output (or input) goes to several nodes in fixed shares.

Hand values.  U has 100 MW and the shares A 0.6, B 0.4.  Where nothing else is said it costs nothing, and A and B have a demand of 100 MW each that
G (at both, 50 CUR/MWh, no shares) serves otherwise: U gives all that it can.

* **profile** 0.5, at A, at B or at both: 50 MW: 30 and 20.  Without a profile 60 and 40.
* **ramp** of half of the capacity per hour, at one node or at both, and a profile 0, then 1: 50 MW in the second step: 30 and 20, not 60 and 40.
* **reserve** ``max_share`` 0.1: 10 MW: 6 and 4.  At A only: 6.
* **one node is full**: a demand of 30 at A and 40 at B and no way to spill: 30 / 0.6 = 50 MW: 30 and 20.
* **beside the shares**: heat without a share takes what is left of the capacity: demands of 6, 4 and 25 MW are all served, and with an efficiency of 0.5 from
  two fuels in shares 0.25 and 0.75, the first of them dearer, the fuel is 70 MW: 17.5 and 52.5.
* **inputs**: E takes from A and B and gives 100 MW to C at an efficiency of 0.5: 200 MW: 120 and 80.  A profile is of the capacity, 100 MW, also
  at an input: 0.5 at A gives 30 and 20, and 25 at C.  Its reserve at the inputs is 0.1 of the full input: 12 and 8.
* **as one node**: with demands in the shares' ratio the split costs and does what one output to a node with the whole demand does, whatever else the unit
  has (:data:`OTHER_LIMITS`); each of these is compared with that model, which has no share.
* **a fee** on the profile at A: 60 MW · 0.5 = 30 MW are free there, and above that 1 CUR/MWh, less than what G costs: 60 and 40 again, and the fee is paid
  for 30 MW at A.  The results call the profile by its own name.
* **capacity margin**: with a profile 0.5 at A only, the group of B counts 0.4 · 0.5 of the capacity there: 20 MW.
* **small shares and low profiles**: whatever share B has, down to 1e-6, and however low the profile, down to 1e-4, the unit gives what one at a single node
  gives: 100 MW; 0.5 MW with a profile 0.005; 0.01 MW with 0.0001; 1 MW in the second step with a ramp of 0.01 of the capacity per hour; and 5 MW of reserve and
  95 MW of energy with a ``max_share`` of 0.05.  ``small_number_threshold`` (0.0001) is above each of these limits times the share of B.
* **different limits at the nodes**: the tightest of the unit: ``max_share_of_capacity`` 0.3 at A and 0.1 at B are 50 and 25 MW: 15 and 10; ramps of 0.5 and 0.3
  of the capacity: 30 MW: 18 and 12; a ``max_share`` of reserve of 0.1 and 0.05: 5 MW: 3 and 2.
* **reserve at B only**: 0.1 of the capacity there: 4 MW, and B can give no more than 36 MW beside it: so 54 at A.
* **inertia**: the constant of a unit counts once, at one node or at both.
* **the numbers**: shares 0.333 each of three nodes are 1/3 each; a share of 0 gives no flow.
"""
from __future__ import annotations

import re

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.db_utils import b64
from tests.engine._unit_db import RunCache, axis_vocabulary, build, cstr_over, unitsize, utf8, write_run_outputs
from tests.model._split_units import RESERVE, Model, by_step, flows, side_by_side

pytestmark = pytest.mark.solver

_RUNS = RunCache()
A, B = {"fixed_flow_share": 0.6}, {"fixed_flow_share": 0.4}
ALWAYS = {"startup_method": "linear", "startup_cost": 0.0}


def _model(a: float = 100.0, b: float = 100.0, **values) -> Model:
    """U, and G, for the demands *a* and *b*."""
    model = Model({"A": a, "B": b}).unit("U", 100.0, {"A": A, "B": B}, **values)
    return model.unit("G", 1000.0, {n: {"other_operational_cost": 50.0} for n in "AB"})


def _assert_flows(step, unit: str, var: str = "v_flow", **expected) -> None:
    got = flows(step, unit, var)
    assert set(got) == set(expected), got
    for node, mw in expected.items():
        mw = mw if isinstance(mw, list) else [mw] * len(got[node])
        assert got[node] == pytest.approx(mw, abs=1e-4), (unit, node)


# ─── case P ────────────────────────────────────────────────────────────────


def _side_by_side(units: "dict[str, tuple[dict, dict, dict]]", hours: int = 2) -> Model:
    """Units ``{name: (values, more at A, more at B)}`` like U in one model, with more demand than they can serve."""
    model = Model({"A": 1000.0, "B": 1000.0}, hours).unit("G", 5000.0, {n: {"other_operational_cost": 50.0} for n in "AB"})
    for name, (values, a, b) in units.items():
        model.unit(name, 100.0, {"A": A | a, "B": B | b}, **values)
    return model


def test_a_profile_at_one_node_is_a_profile_of_the_unit(tmp_path_factory) -> None:
    """The fixed and the lower-limit profile are of units that cost 80 CUR/MWh, more than G: they give the 50 MW that their profile at B asks for."""
    dear = {"other_operational_cost": 80.0}
    model = _side_by_side({"none": ({}, {}, {}), "at A": ({}, {}, {}), "at B": ({}, {}, {}), "at both": ({}, {}, {}),
                           "fixed": ({}, dear, dear), "lower": ({}, dear, dear)})
    for unit, node in (("at A", "A"), ("at B", "B"), ("at both", "A"), ("at both", "B")):
        model.profile(unit, node, 0.5)
    model.profile("fixed", "B", 0.5, "fixed").profile("lower", "B", 0.5, "lower_limit")
    step = model.solve(_RUNS, tmp_path_factory, "profiles")
    _assert_flows(step, "none", A=60.0, B=40.0)
    for unit in ("at A", "at B", "at both", "fixed", "lower"):
        _assert_flows(step, unit, A=30.0, B=20.0)


def test_a_ramp_at_one_node_is_a_ramp_of_the_unit(tmp_path_factory) -> None:
    ramp = {"ramp_method": "ramp_limit", "ramp_speed_up": 0.5 / 60.0}
    units = {f"ramp {nodes}{kind}": (values, ramp if "A" in nodes else {}, ramp if "B" in nodes else {})
             for kind, values in (("", {}), (" online", ALWAYS)) for nodes in ("A", "B", "AB")}
    model = _side_by_side(units)
    for unit in units:
        model.profile(unit, "A", by_step(0.0, 1.0))
    step = model.solve(_RUNS, tmp_path_factory, "ramps")
    for unit in units:
        _assert_flows(step, unit, A=[0.0, 30.0], B=[0.0, 20.0])


def test_a_small_share_or_a_low_profile_stops_no_unit(tmp_path_factory) -> None:
    dear, slow = {"other_operational_cost": 80.0}, {"ramp_method": "ramp_limit", "ramp_speed_up": 0.01 / 60.0}
    model = Model({"A": 1000.0, "B": 1000.0}).unit("G", 5000.0, {n: {"other_operational_cost": 50.0} for n in "AB"})
    _need_of_reserve(model, "AB")
    expected: dict[str, list[float]] = {}

    def unit(name: str, share: float, mw: "float | list[float]", at_a: "dict | None" = None, at_b: "dict | None" = None, **values) -> str:
        model.unit(name, 100.0, {"A": {"fixed_flow_share": 1.0 - share, **(at_a or {})}, "B": {"fixed_flow_share": share, **(at_b or {})}}, **values)
        expected[name] = mw if isinstance(mw, list) else [mw, mw]
        return name

    for share in (1e-2, 5e-5, 1e-6):
        unit(f"plain {share}", share, 100.0)
        for profile in (0.005, 0.0001):
            for method in ("upper_limit", "fixed", "lower_limit"):
                cost = {} if method == "upper_limit" else dear
                name = unit(f"{method} {profile} {share}", share, 100.0 * profile, cost, cost)
                model.profile(name, "B" if method == "fixed" else "A", profile, method, name=f"p{profile}")
        for kind, values in (("", {}), (" online", ALWAYS | {"min_load": 0.005})):
            for side in ("at_a", "at_b"):
                model.profile(unit(f"ramp{kind} {side} {share}", share, [0.0, 1.0], **{side: slow}, **values), "A", by_step(0.0, 1.0), name="later")
            holder = unit(f"reserve{kind} {share}", share, 95.0, **values)
            for n in "AB":
                model.add(RESERVE, ["fast", "up", holder, n], max_share=0.05)
    step = model.solve(_RUNS, tmp_path_factory, "small")
    for name, mw in expected.items():
        assert [sum(v) for v in zip(*flows(step, name).values())] == pytest.approx(mw, abs=2e-4), name
        at = flows(step, name)          # B has its share of a flow, however small it is
        assert at["B"] == pytest.approx([v * float(name.split()[-1]) for v in map(sum, zip(*at.values()))], abs=1e-6), name
        if name.startswith("reserve"):
            assert sum(v[0] for v in flows(step, name, "v_reserve").values()) == pytest.approx(5.0, abs=2e-4), name


def test_the_tightest_limit_of_the_nodes_counts(tmp_path_factory) -> None:
    ramps = [{"ramp_method": "ramp_limit", "ramp_speed_up": share / 60.0} for share in (0.5, 0.3)]
    model = _side_by_side({"cap": ({}, {"max_share_of_capacity": 0.3}, {"max_share_of_capacity": 0.1}), "ramp": ({}, *ramps), "online": (ALWAYS, *ramps),
                           "held": ({}, {}, {}), "at B": ({}, {}, {})})
    for unit in ("ramp", "online"):
        model.profile(unit, "A", by_step(0.0, 1.0))
    _need_of_reserve(model, "AB")
    model.add(RESERVE, ["fast", "up", "held", "A"], max_share=0.1).add(RESERVE, ["fast", "up", "held", "B"], max_share=0.05)
    model.add(RESERVE, ["fast", "up", "at B", "B"], max_share=0.1)
    step = model.solve(_RUNS, tmp_path_factory, "tightest")
    _assert_flows(step, "cap", A=15.0, B=10.0)
    for unit in ("ramp", "online"):
        _assert_flows(step, unit, A=[0.0, 18.0], B=[0.0, 12.0])
    _assert_flows(step, "held", "v_reserve", A=3.0, B=2.0)
    _assert_flows(step, "at B", "v_reserve", B=4.0)
    _assert_flows(step, "at B", A=54.0, B=36.0)
    # Each is one row, at A; of the reserve at B the capacity there has a row of its own.
    rows = cstr_over(build(step.flex_data), "maxFlow").filter(pl.col("t") == "t0001").select(pl.col("p", "sink").cast(pl.Utf8)).filter(pl.col("p") != "G").sort("p", "sink").rows()
    assert rows == [("at B", "A"), ("at B", "B"), ("cap", "A"), ("held", "A"), ("online", "A"), ("ramp", "A")]


@pytest.mark.parametrize("nodes", ["A", "AB"])
def test_reserve_counts_times_the_share_and_keeps_it(tmp_path_factory, nodes) -> None:
    model = _model()
    _with_reserve(model, "U", nodes)
    step = model.solve(_RUNS, tmp_path_factory, f"reserve{nodes}")
    _assert_flows(step, "U", "v_reserve", **{n: {"A": 6.0, "B": 4.0}[n] for n in nodes})
    # At each node flow and reserve together are the share of the capacity: 94 = 100 − 6 MW of energy at the most.
    _assert_flows(step, "U", A=54.0, B=36.0)


def _need_of_reserve(model: Model, nodes: str, updown: str = "up", need: float = 100.0) -> None:
    model.add("group", "area").add("reserve", "fast")
    model.add("reserve__upDown__group", ["fast", updown, "area"], reserve_method="timeseries_only", reservation=need, penalty_reserve=5000.0)
    for n in nodes:
        model.add("group__node", ["area", n])


def _with_reserve(model: Model, unit: str, nodes: str, updown: str = "up", need: float = 100.0, **values) -> None:
    _need_of_reserve(model, nodes, updown, need)
    for n in nodes:
        model.add(RESERVE, ["fast", updown, unit, n], max_share=0.1, **values)


def test_reserve_keeps_the_shares_when_less_is_needed(tmp_path_factory) -> None:
    """5 MW are needed and B counts only half (``reliability`` 0.5): without the shares A alone would hold them.  Σ = r · (0.6 + 0.4 · 0.5) = 5: r = 6.25."""
    model = _model()
    _with_reserve(model, "U", "A", need=5.0)
    model.add("group__node", ["area", "B"]).add(RESERVE, ["fast", "up", "U", "B"], max_share=0.1, reliability=0.5)
    _assert_flows(model.solve(_RUNS, tmp_path_factory, "reserve_less"), "U", "v_reserve", A=3.75, B=2.5)


def test_one_full_node_holds_the_other(tmp_path_factory) -> None:
    step = _model(30.0, 40.0).solve(_RUNS, tmp_path_factory, "full_node")
    _assert_flows(step, "U", A=30.0, B=20.0)


def test_flows_without_a_share_are_free(tmp_path_factory) -> None:
    model = Model({"A": 6.0, "B": 4.0, "heat": 25.0}).fuel("dear", 30.0).fuel("cheap", 1.0)
    model.unit("U", 100.0, {"A": A, "B": B, "heat": {}}, {"dear": {"fixed_flow_share": 0.25}, "cheap": {"fixed_flow_share": 0.75}}, efficiency=0.5)
    _assert_flows(model.solve(_RUNS, tmp_path_factory, "beside"), "U", A=6.0, B=4.0, heat=25.0, dear=17.5, cheap=52.5)


def _consumer(**values) -> Model:
    model = Model({"A": 0.0, "B": 0.0, "C": 1000.0}).unit("G", 1000.0, {"A": {}, "B": {}})
    return model.unit("E", 100.0, {"C": {}}, {"A": A, "B": B}, efficiency=0.5, **values)


def test_inputs_keep_their_shares(tmp_path_factory) -> None:
    _assert_flows(_consumer().solve(_RUNS, tmp_path_factory, "inputs"), "E", A=120.0, B=80.0, C=100.0)
    _assert_flows(_consumer().profile("E", "A", 0.5).solve(_RUNS, tmp_path_factory, "inputs_profile"), "E", A=30.0, B=20.0, C=25.0)


def test_reserve_at_the_inputs_counts_the_share_once(tmp_path_factory) -> None:
    model = _consumer()
    _with_reserve(model, "E", "AB")
    _assert_flows(model.solve(_RUNS, tmp_path_factory, "inputs_reserve"), "E", "v_reserve", A=12.0, B=8.0)


def test_rounded_and_zero_shares(tmp_path_factory) -> None:
    demand = {n: 100.0 for n in "ABC"}
    third = Model(demand).unit("U", 90.0, {n: {"fixed_flow_share": 0.333} for n in "ABC"}).solve(_RUNS, tmp_path_factory, "thirds")
    _assert_flows(third, "U", A=30.0, B=30.0, C=30.0)
    zero = Model(demand).unit("U", 90.0, {"A": {"fixed_flow_share": 0.0}, "B": {"fixed_flow_share": 0.999}, "C": {"fixed_flow_share": 1e-7}})
    _assert_flows(zero.solve(_RUNS, tmp_path_factory, "zero"), "U", A=0.0, B=90.0, C=0.0)


# ─── with what else a unit can have ────────────────────────────────────────

FUEL = {"efficiency": 0.5}
CURVE = {"conversion_method": "min_load_efficiency", "efficiency": 0.5, "efficiency_at_min_load": 0.4, "min_load": 0.4}
ONLINE = {"startup_method": "linear", "startup_cost": 3.0}
RAMP = {"ramp_method": "both", "ramp_speed_up": 0.2 / 60.0, "ramp_speed_down": 0.3 / 60.0, "ramp_cost": 2.0}
INVEST = {"invest_method": "invest_total", "invest_cost": 0.1, "invest_max_total": 60.0, "lifetime_technical": 20.0}
RETIRE = {"invest_method": "retire_total", "net_salvage_value": 30.0, "retire_max_total": 100.0, "fixed_cost": 5.0, "lifetime_technical": 20.0}
#: ``{case: (values of the unit, of each output, of the input, of the solve or the nodes' group)}``.
OTHER_LIMITS: dict[str, tuple[dict, dict, dict, dict]] = {
    "fuel": (FUEL, {}, {}, {}),
    "curve_online_ramp": (CURVE | ALWAYS, RAMP, {}, {}),
    "ramp_at_the_fuel": (FUEL, {}, {"ramp_method": "ramp_limit", "ramp_speed_up": 0.2 / 60.0}, {}),
    "integer": (CURVE | {"existing": 4.0, "virtual_unitsize": 25.0, "startup_method": "integer", "startup_cost": 3.0}, {}, {}, {}),
    "invest": (FUEL | INVEST, {}, {}, {}),
    "retire": (FUEL | RETIRE, {}, {}, {}),
    "delay": (FUEL | {"delay": 1.0}, {}, {}, {}),
    "coarse": (FUEL, RAMP, {}, {"group": {"new_stepduration": 2.0}}),
    "reduced": (CURVE | ONLINE, RAMP, {}, {"solve": {"reduce_unit_detail_method": "online_ramps"}}),
    "rolling": (CURVE | ONLINE, RAMP, {}, {"solve": {"solve_mode": "rolling_window", "rolling_solve_jump": 2.0, "rolling_solve_horizon": 2.0,
                                                    "rolling_duration": -1.0}}),
}
_DEMAND = (20.0, 90.0, 150.0, 60.0, 130.0, 10.0)


def _with_other_limits(case: str, split: bool) -> Model:
    unit, output, fuel, elsewhere = OTHER_LIMITS[case]
    shares = {"A": 0.6, "B": 0.4} if split else {"R": 1.0}
    model = Model({n: by_step(*(-mw * share for mw in _DEMAND)) for n, share in shares.items()}, len(_DEMAND)).fuel("coal", 8.0)
    outputs = {n: output | ({"fixed_flow_share": share} if split else {}) for n, share in shares.items()}
    model.unit("U", 100.0, outputs, {"coal": fuel}, **unit)
    model.unit("G", 1000.0, {n: {"other_operational_cost": 50.0} for n in shares})
    if "group" in elsewhere:
        model.add("group", "coarse", **elsewhere["group"])
        for n in shares:
            model.add("group__node", ["coarse", n])
    model.values += [["solve", "y2020_2day_dispatch", name, b64(value)] for name, value in elsewhere.get("solve", {}).items()]
    if "invest_method" in unit:
        model.values.append(["solve", "y2020_2day_dispatch", "invest_periods", b64({"value_type": "str", "data": ["p2020"]}, "array")])
    return model


def _assert_alike(split, whole, cases, some: "dict[str, float]") -> None:
    """The units U of the *cases* give at A and B together what those at one node give, in the shares, at the same cost of all.  *some*: their MW, added up over the solves."""
    assert split.solution.obj == pytest.approx(whole.solution.obj, rel=1e-6)
    for case in cases:
        got, [want] = flows(split, f"{case} U"), [v for node, v in flows(whole, f"{case} U").items() if node.endswith(" R")]
        a, b = got[f"{case} A"], got[f"{case} B"]
        assert [v * 0.4 for v in a] == pytest.approx([v * 0.6 for v in b], abs=1e-4), case
        assert [v + w for v, w in zip(a, b)] == pytest.approx(want, abs=1e-3), case
        some[case] = some.get(case, 0.0) + sum(want)


@pytest.mark.parametrize("cases", [[case for case, (_unit, _output, _fuel, elsewhere) in OTHER_LIMITS.items() if "solve" not in elsewhere], ["reduced"], pytest.param(["rolling"], marks=pytest.mark.release_only)],
                         ids=["in_one_solve", "reduced", "rolling"])
def test_the_split_does_what_one_output_does(tmp_path_factory, cases) -> None:
    split, whole = (side_by_side({f"{case} ": _with_other_limits(case, of) for case in cases}).solve(_RUNS, tmp_path_factory, f"{cases[0]}{of}", only=False) for of in (True, False))
    assert split.keys() == whole.keys()
    some: dict[str, float] = {}
    for name, step in split.items():
        _assert_alike(step, whole[name], cases, some)
    assert min(some.values()) > 100.0


def test_a_ramp_at_the_inputs_with_units_online(tmp_path_factory) -> None:
    """E takes 0.6 and 0.4 of its input from A and B, or all of it from R.  A unit that starts may draw what it needs at its minimum load: at A 0.6 of
    that.  The second output (heat, no demand) makes both of them units with several flows.  The ramp is given at A, at B or at both."""
    ramp = {"ramp_method": "ramp_limit", "ramp_speed_up": 0.2 / 60.0, "ramp_speed_down": 0.2 / 60.0}

    def model(inputs: dict[str, dict]) -> Model:
        out = Model({"C": by_step(*(-mw for mw in _DEMAND)), "heat": 0.0}, len(_DEMAND))
        for n in inputs:
            out.fuel(n, 8.0)
        return out.unit("E", 100.0, {"C": {}, "heat": {}}, inputs, **CURVE, **ONLINE).unit("G", 1000.0, {"C": {"other_operational_cost": 50.0}})

    cases = ("A", "B", "AB")
    split = side_by_side({f"{nodes} ": model({n: share | (ramp if n in nodes else {}) for n, share in (("A", A), ("B", B))}) for nodes in cases})
    split, whole = (m.solve(_RUNS, tmp_path_factory, name) for name, m in (("input_ramp", split), ("input_ramp_whole", side_by_side({f"{nodes} ": model({"R": ramp}) for nodes in cases}))))
    assert split.solution.obj == pytest.approx(whole.solution.obj, rel=1e-6)
    for nodes in cases:
        want = flows(whole, f"{nodes} E")[f"{nodes} C"]
        assert flows(split, f"{nodes} E")[f"{nodes} C"] == pytest.approx(want, abs=1e-3), nodes
        assert 0.0 < want[1] < 90.0          # the ramp binds


def test_the_floor_of_each_output_is_its_share_of_the_minimum_load(tmp_path_factory) -> None:
    """The ramp rows of a unit with units online count what a unit that stops gave: min_load · share at each node, as min_load at the one output of
    another unit.  With heat beside the shares the minimum load can be heat: no floor."""
    from flextool.engine.model._unit_floors import arc_floor_share

    def floors(name: str, **heat) -> dict[str, float]:
        model = Model({"A": 60.0, "B": 40.0, "heat": 10.0}).unit("U", 100.0, {"A": A, "B": B, **heat}, min_load=0.5, **ALWAYS)
        d = model.solve(_RUNS, tmp_path_factory, name).flex_data
        found = arc_floor_share(d, d.process_source_sink)
        return {} if found is None else dict(found.select(pl.col("sink").cast(pl.Utf8), "value").iter_rows())

    assert floors("floors") == {"A": pytest.approx(0.3), "B": pytest.approx(0.2)}
    assert floors("floors_heat", heat={}) == {}


def test_a_fee_stays_at_its_node(tmp_path_factory) -> None:
    from flextool.engine.output._priced_limits_report import ENTITY_SEPARATOR, priced_limits_report

    step = _model().profile("U", "A", 0.5, fee_above=1.0).solve(_RUNS, tmp_path_factory, "fee")
    _assert_flows(step, "U", A=60.0, B=40.0)
    report = priced_limits_report(step.solution, step.flex_data)
    assert set(report["entity"]) == {ENTITY_SEPARATOR.join(("U", "A", "wind"))}
    assert report["deviation"].to_list() == pytest.approx([30.0, 30.0], abs=1e-4)


def test_the_capacity_margin_counts_the_profile_at_every_node(tmp_path_factory) -> None:
    from flextool.engine.model._group_slack import _counted_terms, capacity_margin_nodes

    model = _model(**INVEST).profile("U", "A", 0.5).add("group", "atB", capacity_margin_method="absolute", capacity_margin_absolute=1.0)
    model.add("group__node", ["atB", "B"])
    model.values.append(["solve", "y2020_2day_dispatch", "invest_periods", b64({"value_type": "str", "data": ["p2020"]}, "array")])
    step = model.solve(_RUNS, tmp_path_factory, "margin")
    with axis_vocabulary(step.flex_data):
        _arcs, kappa = _counted_terms(step.flex_data, capacity_margin_nodes(step.flex_data), step.flex_data.dt)
    of_u = kappa.frame.filter(pl.col("p").cast(pl.Utf8) == "U")
    assert of_u["value"].to_list() == pytest.approx([0.4 * 0.5] * 2)


# ─── errors ────────────────────────────────────────────────────────────────

_ERRORS = {
    "sum": ({"A": {"fixed_flow_share": 0.5}, "B": B}, {}, "outputs: the shares add up to 0.9, not to 1 .A 0.5, B 0.4."),
    "below zero": ({"A": {"fixed_flow_share": 1.1}, "B": {"fixed_flow_share": -0.1}}, {}, "outputs: a share is below 0 .A 1.1, B -0.1."),
    "one": ({"A": A, "B": {}}, {}, "outputs: the shares add up to 0.6"),
    "coefficients": ({"A": A, "B": B | {"conversion_flow_coeff": 2.0}}, {}, "outputs: conversion_flow_coeff differs between the nodes with a share .A 1, B 2."),
    "inertia": ({"A": A | {"inertia_constant": 4.0}, "B": B | {"inertia_constant": 5.0}}, {}, "outputs: inertia_constant differs between the nodes with a share .A 4, B 5."),
    "inputs": ({"A": {}}, {"B": {"fixed_flow_share": 0.7}, "C": {"fixed_flow_share": 0.7}}, "inputs: the shares add up to 1.4"),
    "startup": ({"A": {}}, {"B": {"fixed_flow_share": 0.5}, "C": {"fixed_flow_share": 0.5, "startup_input_method": "startup_only", "startup_energy": 1.0}},
                "inputs: C has a share, but with startup_input_method startup_only it has no flow"),
}


def test_input_errors(tmp_path_factory) -> None:
    """All are in one message."""
    model = Model({n: 10.0 for n in "ABC"})
    for case, (outputs, inputs, _message) in _ERRORS.items():
        model.unit(case, 100.0, outputs, inputs, **(ALWAYS if case == "startup" else {}))
    with pytest.raises(FlexToolConfigError) as error:
        model.solve(_RUNS, tmp_path_factory, "errors")
    for case, (_outputs, _inputs, message) in _ERRORS.items():
        assert re.search(f"unit '{case}', {message}", str(error.value)), case


def test_a_share_is_constant(tmp_path_factory) -> None:
    model = Model({"A": 10.0, "B": 10.0}).unit("U", 100.0, {"A": {"fixed_flow_share": by_step(0.6, 0.5)}, "B": B})
    with pytest.raises(FlexToolConfigError, match="fixed_flow_share"):
        model.solve(_RUNS, tmp_path_factory, "error_map")


def test_the_smallest_input_share_counts_times_the_share(tmp_path_factory) -> None:
    """At least 0.6 of the input of E and F from A and B, gas is cheaper: 80 MW: 0.6 · 80 = 48 MW: 28.8 and 19.2, and 32 of gas; for E it is given at both nodes, for F at A only."""
    model = Model({"A": 0.0, "B": 0.0, "C": 80.0, "D": 80.0}).fuel("gas", 1.0).unit("G", 1000.0, {n: {"other_operational_cost": 9.0} for n in "AB"})
    least = {"input_share_min": 0.6}
    for unit, node, at_b in (("E", "C", least), ("F", "D", {})):
        model.unit(unit, 100.0, {node: {}}, {"A": A | least, "B": B | at_b, "gas": {}}, efficiency=1.0)
    step = model.solve(_RUNS, tmp_path_factory, "input_share_min")
    _assert_flows(step, "E", A=28.8, B=19.2, gas=32.0, C=80.0)
    _assert_flows(step, "F", A=28.8, B=19.2, gas=32.0, D=80.0)


def test_the_inertia_of_a_split_unit_counts_once(tmp_path_factory) -> None:
    """200 MWs are needed and U, dearer than G, has 4 MWs/MW: 50 MW online or in operation, with the constant at A or at both nodes.  Online U needs to give nothing, as it has no
    minimum load; without units online it gives 50 MW: 30 and 20.  The results show the same inertia."""
    def model(nodes: str, **values) -> Model:
        at = {n: {"other_operational_cost": 50.0, **share, **({"inertia_constant": 4.0} if n in nodes else {})} for n, share in (("A", A), ("B", B))}
        out = Model({"A": 60.0, "B": 40.0}).unit("G", 1000.0, {n: {"other_operational_cost": 5.0} for n in "AB"}).unit("U", 100.0, at, **values)
        out.add("group", "g", has_inertia="yes", inertia_limit=200.0, penalty_inertia=9000.0)
        return out.add("group__node", ["g", "A"]).add("group__node", ["g", "B"])

    cases = {f"{nodes}{kind} ": model(nodes, **values) for nodes in ("A", "AB") for kind, values in ((" online", ALWAYS), (" flow", {}))}
    steps, workdir, scenario = side_by_side(cases).solve(_RUNS, tmp_path_factory, "inertia", results=True)
    [step] = steps.values()
    shown = pl.read_parquet(write_run_outputs(steps, workdir, scenario, tmp_path_factory.mktemp("inertia")) / "nodeGroup_inertia_dt_g.parquet")
    for case in cases:
        if "online" in case:
            online = utf8(step.solution.value("v_online_linear")).filter(pl.col("p") == f"{case}U")["value"].to_list()
            assert [v * unitsize(step, f"{case}U") for v in online] == pytest.approx([50.0, 50.0], abs=1e-3), case
        else:
            _assert_flows(step, f"{case}U", **{f"{case}A": 30.0, f"{case}B": 20.0})
        assert shown[next(c for c in shown.columns if f"{case}g" in c)].to_list() == pytest.approx([200.0, 200.0], abs=1e-2), case


def test_no_rows_without_the_parameter(tmp_path_factory) -> None:
    model = Model({"A": 100.0, "B": 100.0}).unit("U", 100.0, {"A": {}, "B": {}})
    built = build(model.solve(_RUNS, tmp_path_factory, "without").flex_data)
    assert cstr_over(built, "fixed_flow_share") is None and cstr_over(built, "maxOutputSum") is not None


def test_market_stages_hold_the_flow_and_the_reserve_of_the_split(tmp_path) -> None:
    """coal, 100 MW at 0.6 and 0.4, of which 0.00005 at a third node, holds 10 MW of reserve.  Day-ahead sees two hours with the availabilities 1 and 0.4 as one of 0.7: 60 MW of energy beside
    the reserve, 36 and 24.  Real time fixes both: in the hour with 0.4 coal can give 40 MW, so it cannot hold 60 + 10.  What is left keeps the shares."""
    from tests.engine import test_market_fixes as market

    hours, nodes = [1.0, 0.4] * 4, ("elec", "west", "east")

    def case() -> tuple[list, list, list]:
        links = [("reserve__upDown__unit__node", ("primary", "up", "coal", n)) for n in nodes]
        entities = [("node", "west"), ("node", "east"), ("unit", "coal"), ("unit", "gas"), ("group", "thermal"), ("group__unit", ("thermal", "coal")), ("reserve", "primary"),
                    ("group", "area"), ("reserve__upDown__group", ("primary", "up", "area")), *links,
                    *(("group__node", ("area", n)) for n in nodes), *(("unit__outputNode", (u, n)) for u in ("coal", "gas") for n in nodes)]
        values = [*(("node", n, name, value) for n in ("west", "east") for name, value in (("node_type", "balance"), ("penalty_up", 10000.0), ("penalty_down", 10000.0))),
                  *(("node", n, "inflow", market.series([-100.0] * 8)) for n in nodes),
                  ("reserve__upDown__group", ("primary", "up", "area"), "reserve_method", "timeseries_only"),
                  ("reserve__upDown__group", ("primary", "up", "area"), "reservation", market.series([10.0] * 8)),
                  ("reserve__upDown__group", ("primary", "up", "area"), "penalty_reserve", 5000.0), *((*link, "max_share", 1.0) for link in links),
                  ("unit", "coal", "existing", 100.0), ("unit", "coal", "availability", market.series(hours)), ("unit", "gas", "existing", 1000.0)]
        for n, share in zip(nodes, (0.6, 0.39995, 0.00005)):
            values += [("unit__outputNode", ("coal", n), "fixed_flow_share", share), ("unit__outputNode", ("gas", n), "other_operational_cost", 30.0)]
        return entities, values, [("unit", "coal"), ("unit", "gas"), ("node", "west"), ("node", "east")]

    solves = {"market": market.design("da", "rt"), "rt": market.stage(1.0, 1.0),
              "da": market.stage(4.0, 4.0, "full2", new_stepduration=2.0, fixes=market.tmap({"flow": "thermal", "reserve": "thermal"}, "decision_type"))}
    steps = market.run(tmp_path, case, solves, ["market"], timesets=("full", "full2"))
    _assert_flows(steps["da_roll_0"], "coal", elec=36.0, west=23.997, east=0.003)
    _assert_flows(steps["da_roll_0"], "coal", "v_reserve", elec=6.0, west=3.9995, east=0.0005)
    for name, available in (("rt_roll_0", 100.0), ("rt_roll_1", 40.0)):
        energy, held = flows(steps[name], "coal"), flows(steps[name], "coal", "v_reserve")
        for got in (energy, held):
            assert got["elec"][0] * 0.4 == pytest.approx((got["west"][0] + got["east"][0]) * 0.6, abs=1e-4), name
        assert sum(v[0] for v in (*energy.values(), *held.values())) == pytest.approx(min(available, 70.0), abs=1e-4), name
