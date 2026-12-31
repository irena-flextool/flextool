"""N-1 security: what fails of a line, a link or a plant (``large_failure_method``), and what is an outage at all (``group.n_1_outage_method``).

Hand values, per hour.  Reactances in p.u. at base 100; gA costs 20, gB 50 CUR/MWh.  **The double line** D beside E is in ``test_n_1_security``, the reserve that
replaces a line in ``test_n_1_split``.

* **the circuits that are left**: K of 2 x 100 MW (reactance 0.1, 1000 MW/rad) beside E of 400 MW (0.2, 500 MW/rad), demand 300, K the only outage.  Before: K carries 2/3 P.
  All of K out: E carries P <= 400.  One circuit out: 500 beside 500 MW/rad, P / 2 on the 100 MW that are left: P = 200, although nobody is harmed without K.
* **two poles that bring power from outside**, through lines ab and ac of 10 MW (20 MW in all) as in ``test_n_1_injection``: both fail: U <= 20; one: U / 2 <= 20: U = 40.
* **a plant of 2 x 50 MW** at A, lines ab and ac that can bring m = 40 or 60 MW:

  ======================  ==========================  =========  =========
  method                  what must come              m = 40     m = 60
  ======================  ==========================  =========  =========
  whole_flow              U <= m                      40         60
  equal_subunit_share     U / 2 <= m                  80         100
  exact_subunit           min(U, 50) <= m             40         100
  full_subunit_always     50 <= m                     (short)    100
  full_subunit_when_...   50 <= m or U = 0            0          100
  ======================  ==========================  =========  =========

* **the town of test_n_1_injection** (U = 85 through the lines): with ``n_1_outage_method`` *lines* U = 100, its reserve is asked for all the same.
"""
from __future__ import annotations

import copy

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model._n_1_flows import Steps
from flextool.engine.output._n_1_report import largest_overload, line_report, lost_report
from flextool.engine.output._reserve_report import reserve_requirement_report
from tests.engine._unit_db import RunCache, b64, build, cstr_over
from tests.model._n_1_db import ONE_CIRCUIT, SOLVE, STEPS, by_index, dc_model, double_line, names, with_methods
from tests.model._split_units import side_by_side
from tests.model.test_n_1_injection import NARROW, Model, _assert_mw, _both_ends, _mw, _outages, _replaced_by, _town

pytestmark = pytest.mark.solver

_RUNS = RunCache()
METHODS = pytest.mark.parametrize("method", ["all_constraints", "violated_constraints"])
LINE = {"existing": 100.0, "reactance": 0.1}
PAIR = {"existing": 2.0, "virtual_unitsize": 100.0, "reactance": 0.1}


def _solve(tmp_path_factory, alt: str, model: "Model | tuple[list, list]", *extra):
    entities, values = (model[0], [*model[1], *extra]) if isinstance(model, tuple) else model.rows(*extra)
    return next(iter(_RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=entities, values=values)[0].values()))


def _pairs(step, outage: str) -> list[str]:
    """The lines whose flow after the *outage* is checked."""
    return sorted(step.flex_data.n_1_pair.filter(pl.col("o") == outage)["p"].cast(pl.Utf8).unique().to_list())


def _kinds(step) -> dict[str, str]:
    return dict(step.flex_data.n_1_outage.select("o", "kind").rows())


# ─── lines ─────────────────────────────────────────────────────────────────


def _beside(fails: dict) -> tuple[list, list]:
    return dc_model({"K": ("A", "B", {**PAIR, **fails}), "E": ("A", "B", {"existing": 400.0, "reactance": 0.2})}, 300.0, entities=[["group__connection", ["net", "K"], None]])


@with_methods("fails", {"whole_flow": ({},), "equal_circuit_share": (ONE_CIRCUIT,)}, both=0)
def test_the_circuits_that_are_left(tmp_path_factory, fails, rounds) -> None:
    step = _solve(tmp_path_factory, f"fm_left_{len(fails)}_{rounds[:3]}", _beside(fails), ["solve", SOLVE, "n_1_solve_method", b64(rounds)])
    _assert_mw(step, gA=200.0, gB=100.0)
    report = {row["connection"]: row for row in line_report(step.flex_data, step.solution, Steps(step.flex_data, None)).iter_rows(named=True)}
    assert (report["K"]["outage"], report["K"]["outage_kind"], report["K"]["rating_after"]) == ("K", "circuit", 100.0)
    assert abs(report["K"]["flow_after"]) == pytest.approx(100.0, abs=1e-4)
    # E has 200 of 400 MW without K, 100 with one circuit of it.
    outage, kind, mw = ("K", "circuit", 100.0) if fails else ("K__all_circuits", "all_circuits", 200.0)
    assert (report["E"]["outage"], report["E"]["outage_kind"], abs(report["E"]["flow_after"])) == (outage, kind, pytest.approx(mw, abs=1e-4))


def test_the_outage_of_all_circuits_covers_that_of_one_for_the_other_lines(tmp_path_factory) -> None:
    """D and E: per direction and step the rows are E after all of D, D after one of its circuits and D after E; one more, E after a circuit of D, would follow from the first."""
    whole, one = (_solve(tmp_path_factory, f"fm_dbl_{len(fails)}", double_line(fails=fails)) for fails in ({}, ONE_CIRCUIT))
    _assert_mw(whole, gA=100.0, gB=200.0)
    _assert_mw(one, gA=200.0, gB=100.0)
    assert (_pairs(whole, "D"), _pairs(whole, "D__all_circuits"), _pairs(whole, "E")) == (["D"], ["E"], ["D"])
    assert (_pairs(one, "D"), _pairs(one, "E"), _kinds(one)) == (["D", "E"], ["D"], {"D": "circuit", "E": "line"})
    assert cstr_over(build(whole.flex_data), "n_1_rating_forward").height == 3 * len(STEPS)


@pytest.mark.parametrize("fails, lost", [({}, {"ab__all_circuits": 50.0}), (ONE_CIRCUIT, None)], ids=["whole_flow", "equal_circuit_share"])
def test_a_bridge_of_two_circuits(tmp_path_factory, fails, lost) -> None:
    """2 x 50 MW between A and B, demand 80: the circuit that is left carries P <= 50 with both methods.  All of them fail with *whole_flow*, which loses the 50 MW."""
    step = _solve(tmp_path_factory, f"fm_bridge_{len(fails)}", dc_model({"ab": ("A", "B", {**PAIR, "virtual_unitsize": 50.0, **fails})}, 80.0))
    _assert_mw(step, gA=50.0, gB=30.0)
    report = lost_report(step.flex_data, step.solution, Steps(step.flex_data, None))
    assert (None if report is None else {o: v for o, v in report.select("outage", "lost").iter_rows()}) == (
        None if lost is None else {o: pytest.approx(v, abs=1e-4) for o, v in lost.items()})


@METHODS
def test_an_overload_that_is_paid_for_covers_the_outage_of_one_circuit_too(tmp_path_factory, method) -> None:
    """A MW above the ratings costs 5 CUR/MWh, D and E: P = 300 saves 30 per MW.  D before the outage: 200 of 200.  E after all of D: 300, 200 above; D after one circuit: 150 on 100, 50
    above; D after E: 300 on 200, 100 above: 6000 + 5 · (200 + 100).  E after one circuit of D: 150, 50 above, which is within the 200 that are paid for."""
    step = _solve(tmp_path_factory, f"fm_paid_{method[:3]}", double_line(), ["group", "net", "penalty_n_1_overload", b64(5.0)], ["solve", SOLVE, "n_1_solve_method", b64(method)])
    _assert_mw(step, gA=300.0, gB=0.0)
    assert step.obj / 8760.0 == pytest.approx(7500.0, rel=1e-7)
    mw, line, outage = largest_overload(step.flex_data, step.solution)
    assert (mw, line, outage) == (pytest.approx(200.0, abs=1e-4), "E", "D__all_circuits")


@with_methods("wide", {name: name for name in ("Z", "K__all_circuits", "K__all_circuits (of K)")}, both=0)
def test_a_line_with_the_name_of_an_outage(tmp_path_factory, wide, rounds) -> None:
    """K of 2 x 100 MW (1000 MW/rad), a line of 500 MW (5000) and E of 90 MW (500) from A to B, demand 380.  Without the wide line E carries P / 3 <= 90: P = 270 (K: 2 P / 3 <= 200 is
    P = 300).  Without all of K E carries P / 11.  The name of the wide line changes nothing, also where K alone would give the outage of all its circuits that name."""
    lines = {"K": ("A", "B", PAIR), wide: ("A", "B", {"existing": 500.0, "reactance": 0.02}), "E": ("A", "B", {"existing": 90.0, "reactance": 0.2})}
    step = _solve(tmp_path_factory, f"fm_name_{len(wide)}_{rounds[:3]}", dc_model(lines, 380.0), ["solve", SOLVE, "n_1_solve_method", b64(rounds)])
    _assert_mw(step, gA=270.0, gB=110.0)
    d = step.flex_data
    all_of_k = {"Z": "K__all_circuits", "K__all_circuits": "K__all_circuits (of K)", "K__all_circuits (of K)": "K__all_circuits"}[wide]
    assert sorted(d.n_1_outage.select("p", "kind", "o").rows()) == sorted([("E", "line", "E"), ("K", "all_circuits", all_of_k), ("K", "circuit", "K"), (wide, "line", wide)])
    assert sorted(d.n_1_outage_arc.select(pl.col("p", "o").cast(pl.Utf8)).rows()) == sorted([("E", "E"), ("K", all_of_k), ("K", "K"), (wide, wide)])
    assert (_pairs(step, wide), _pairs(step, all_of_k)) == (["E", "K"], sorted(["E", wide]))
    report = {row["connection"]: row for row in line_report(d, step.solution, Steps(d, None)).iter_rows(named=True)}
    assert (report["E"]["outage"], report["E"]["outage_kind"], abs(report["E"]["flow_after"])) == (wide, "line", pytest.approx(90.0, abs=1e-4))


NEW = {"reactance": 0.1, "virtual_unitsize": 100.0, "capacity_integrality_method": "integer", "invest_method": "invest_no_limit", "invest_cost": 0.0, "fixed_cost": 8.76,
       "discount_rate": 0.0, "lifetime_technical": 40.0}


@METHODS
def test_the_outage_of_one_circuit_beside_a_new_line(tmp_path_factory, method) -> None:
    """K of 2 x 100 MW is the only way from A to B, C has a line of 60 MW to B.  A new line A-C costs 100 per hour.  Demand 180.  Built: K carries 2/3 P and C-B 1/3 P; after the outage of
    one circuit of K (500 MW/rad beside 500) each P / 2 <= 60: P = 120: 2400 + 3000 + 100.  Without it P <= 100: 6000.  That of all of K splits the network of the lines that exist, so it has
    no row that would cover the one of a circuit: all rows of that are there."""
    lines = {"K": ("A", "B", PAIR), "cb": ("C", "B", {**LINE, "existing": 60.0}), "q": ("A", "C", NEW)}
    step = _solve(tmp_path_factory, f"fm_new_{method[:3]}", dc_model(lines, 180.0), *(["solve", SOLVE, name, names(["p2020"])] for name in ("invest_periods", "realized_invest_periods")),
                  ["solve", SOLVE, "solver_mip_gap", b64(0.0)], ["solve", SOLVE, "n_1_solve_method", b64(method)])
    _assert_mw(step, gA=120.0, gB=60.0)
    assert step.obj / 8760.0 == pytest.approx(5500.0, rel=1e-7)
    assert _pairs(step, "K") == ["K", "cb", "q"]


def _changing_network(fails: dict) -> tuple[list, list]:
    """A, B, C and E balance over both hours together, D and F every hour.  k (2 circuits) from A to B is the outage, ce of 10 MW between C and E is protected.  In hour 1 A is joined
    to C by way of D, in hour 2 to E by way of F."""
    def in_hour(hour: str, reactance: float) -> dict:
        return {"existing": 1000.0, "reactance": reactance, "availability": by_index("time", {t: float(t == hour) for t in STEPS})}

    lines = {"k": ("A", "B", {**PAIR, "virtual_unitsize": 500.0, **fails}), "ce": ("C", "E", {"existing": 10.0, "reactance": 0.01}),
             **{a + b: (a.upper(), b.upper(), {"existing": 1000.0, "reactance": x}) for a, b, x in (("a", "c", 1.0), ("c", "b", 0.1), ("e", "b", 0.1))},
             "ad": ("A", "D", in_hour(STEPS[0], 0.01)), "dc": ("D", "C", in_hour(STEPS[0], 1.0)),
             "af": ("A", "F", in_hour(STEPS[1], 0.01)), "fe": ("F", "E", in_hour(STEPS[1], 0.01))}
    entities = [["group", "guard", None], ["group__connection", ["guard", "ce"], None], ["group__connection", ["net", "k"], None], ["group", "slow", None]]
    return dc_model(lines, 100.0, entities=entities + [["group__node", ["slow", n], None] for n in "ABCE"],
                    extra=[["group", "guard", "n_1_monitored_lines", b64("yes")], ["group", "slow", "new_stepduration", b64(2.0)]])


@METHODS
def test_the_outage_of_one_circuit_in_a_network_that_changes_within_a_coarse_step(tmp_path_factory, method) -> None:
    """ce carries -0.2199 P before the outage, k 0.473 P.  To ce go 0.0631 of k in hour 1 and -0.1668 in hour 2 when one circuit fails, on average -0.0518: 0.2444 P ≤ 10 gives P = 40.9.
    When both fail 0.4762 and -0.4533, on average +0.0115: 0.2145 P, less than before the outage.  So the outage of both does not cover that of one: its row is there with
    both methods, and without it P would be 45.5, the limit of before the outage."""
    whole, one = (_solve(tmp_path_factory, f"fm_mixed_{len(fails)}_{method[:3]}", _changing_network(fails), ["solve", SOLVE, "n_1_solve_method", b64(method)])
                  for fails in ({}, ONE_CIRCUIT))
    assert whole.obj == pytest.approx(one.obj, rel=1e-7)
    assert whole.obj / 8760.0 == pytest.approx(5000.0 - 30.0 * 10.0 / 0.24438, rel=1e-4)
    assert _pairs(whole, "k") == ["ce"]
    if method == "all_constraints":
        fewer = copy.copy(whole.flex_data)
        fewer.n_1_pair = fewer.n_1_pair.filter(pl.col("o") != "k")
        assert build(fewer).solve().obj / 8760.0 == pytest.approx(5000.0 - 30.0 * 10.0 / 0.21987, rel=1e-4)


# ─── links and plants ──────────────────────────────────────────────────────


@pytest.mark.parametrize("fails, mw, kind", [({}, 20.0, "link_all_units"), (ONE_CIRCUIT, 40.0, "link_unit")], ids=["whole_flow", "equal_circuit_share"])
def test_a_link_of_two_poles_from_outside(tmp_path_factory, fails, mw, kind) -> None:
    step = _solve(tmp_path_factory, f"fm_leaving_{len(fails)}", _both_ends({"existing": 2.0, "virtual_unitsize": 50.0, **fails}, NARROW))
    _assert_mw(step, U=mw, L=100.0 - mw)
    assert {k for _o, k in _outages(step)} == {kind}
    need = reserve_requirement_report(step.flex_data, step.solution)[0]["requirement"].to_list()
    assert need == [pytest.approx(20.0, abs=1e-4)] * len(STEPS)


def test_a_plant_of_two_subunits(tmp_path_factory) -> None:
    """Lines of 20 and of 30 MW from A, side by side: ``{case: (MW of a line, method, MW of the plant)}``."""
    cases = {f"{method}.{way:.0f}.": (way, method, mw) for way, method, mw in (
        (20.0, "whole_flow", 40.0), (30.0, "whole_flow", 60.0), (20.0, "equal_subunit_share", 80.0), (30.0, "equal_subunit_share", 100.0),
        (20.0, "exact_subunit", 40.0), (30.0, "exact_subunit", 100.0), (30.0, "full_subunit_always", 100.0),
        (20.0, "full_subunit_when_online", 0.0), (30.0, "full_subunit_when_online", 100.0))}

    def model(way: float, method: str) -> Model:
        plant = {"mw": 2.0, "virtual_unitsize": 50.0, "large_failure_method": method}
        plant |= {"startup_method": "integer", "startup_cost": 0.0} if method == "full_subunit_when_online" else {}
        return _town(plant=plant, ab=way, ac=way, cb=100.0)
    step = _solve(tmp_path_factory, "fm_plant", side_by_side({key: model(way, method) for key, (way, method, _mw) in cases.items()}), ["solve", SOLVE, "solver_mip_gap", b64(0.0)])
    for key, (_way, _method, mw) in cases.items():
        # A plant that stands still leaves room for 20 MW of R1 and R2, which one of the lines can bring after the outage of the other.
        _assert_mw(step, **{f"{key}U": mw, f"{key}L": 100.0 - mw if mw > 0.0 else 80.0})
    assert _outages(step) == sorted((f"{key}U (fast up)", "unit") for key in cases)


# ─── what is an outage ─────────────────────────────────────────────────────


LINES = ["group", "net", "n_1_outage_method", b64("lines")]


def test_plants_are_no_outages_when_the_group_says_lines(tmp_path_factory) -> None:
    """Without the check of the lines U (S, or U behind a link) gives all of the 100 MW, and the reserve still covers it."""
    cases = {f"{what}.{method}.": (what, method) for what in ("unit", "storage", "link") for method in ("lines_and_plants", "lines")}
    models = {}
    for key, (what, method) in cases.items():
        models[key] = _town() if what == "unit" else _replaced_by(what, listed=False)
        models[key].values.append([*LINES[:3], b64(method)])
    step = _solve(tmp_path_factory, "fm_out", side_by_side(models))
    summary = reserve_requirement_report(step.flex_data, step.solution)[0]
    for key, (what, method) in cases.items():
        mw = 85.0 if method == "lines_and_plants" else 100.0
        assert _mw(step, key + ("S|flow" if what == "storage" else "U")) == {t: pytest.approx(mw, abs=1e-4) for t in STEPS}, key
        assert summary.filter(pl.col("node_group") == f"{key}area")["requirement"].to_list() == [pytest.approx(mw, abs=1e-4)] * len(STEPS), key
    assert len(_outages(step)) == 3 and all(".lines_and_plants." in name for name, _kind in _outages(step))


def test_links_inside_and_splitting_lines_stay_outages(tmp_path_factory) -> None:
    """A demand of 80 at D behind the line bd, which has a ratio there; R at D (60 CUR/MWh) holds up to 50 MW: bd ≤ 50, so gA = 50 and R = 30.  The link hv beside ab has a ratio at B."""
    model = Model(lines={"ab": ("AB", LINE), "ab2": ("AB", LINE), "bd": ("BD", LINE)}, demand={"D": 80.0})
    model.unit("gA", "A").unit("R", "D", 100.0).reserve("R", "D", 0.5).link("hv", "A", "B", existing=50.0, is_DC="yes")
    for line, node in (("bd", "D"), ("hv", "B")):
        model.reserve(line, node, 0.0, cls="reserve__upDown__connection__node", large_failure_ratio=1.0)
    costs = [["unit__outputNode", [unit, node], "other_operational_cost", b64(cost)] for unit, node, cost in (("gA", "A", 20.0), ("R", "D", 60.0))]
    step = _solve(tmp_path_factory, "fm_out_inside", model, LINES, *costs)
    _assert_mw(step, gA=50.0, R=30.0)
    assert _outages(step) == [("bd (fast up)", "line")]
    assert _kinds(step) == {"ab": "line", "ab2": "line", "bd": "line", "bd (fast up)": "line", "hv": "link"}


def test_an_outage_list_goes_before_the_method(tmp_path_factory, coded_log) -> None:
    """U is on the list of the group, so *lines* has no effect: 85, and a note says so."""
    model = _town()
    step = _solve(tmp_path_factory, "fm_out_listed", model.add("group__unit", ["net", "U"]), LINES)
    _assert_mw(step, U=85.0, L=15.0)
    noted = [line for line in coded_log().splitlines() if "n_1_outage_method has no effect" in line]
    assert len(noted) == 1 and "net" in noted[0], noted


def _beside_two_lines(ratio: float = 0.0, end: str = "B", **link) -> Model:
    """A demand of 190 at B, two lines of 60 MW from A, and the link hv of 130 MW from A to *end*, with the *ratio* for the reserve at A."""
    line = {**LINE, "existing": 60.0}
    model = Model(lines={"ab": ("AB", line), "ab2": ("AB", line)}, demand={"B": 190.0})
    model.unit("gA", "A").unit("gB", "B")
    if end not in "AB":
        model.node(end)
    model.link("hv", "A", end, **{"existing": 130.0, "is_DC": "yes", **link})
    return model.reserve("hv", "A", 0.0, cls="reserve__upDown__connection__node", large_failure_ratio=ratio) if ratio else model


def test_a_note_names_the_links_inside_that_are_no_outage(tmp_path_factory, coded_log) -> None:
    """Without a ratio the 130 MW of hv are never lost: 60 through the lines, which carry it with one of them out, and 130 through hv."""
    cases = {"inside": _beside_two_lines(), "lines": _beside_two_lines(), "ratio": _beside_two_lines(1.0), "listed": _beside_two_lines().add("group__connection", ["net", "ab"]),
             "leaving": _beside_two_lines(end="out"), "no_capacity": _beside_two_lines(existing=0.0)}
    cases["lines"].values.append(LINES)
    step = _solve(tmp_path_factory, "fm_noted", side_by_side({f"{case}.": model for case, model in cases.items()}))
    for case in ("inside", "lines"):
        assert f"{case}.hv" not in _kinds(step)
        assert sum(_mw(step, f"{case}.hv").values()) == pytest.approx(130.0 * len(STEPS), abs=1e-3)
    assert [line for line in coded_log().splitlines() if line.startswith("W-0417 all cases")] == ["W-0417 all cases: inside.hv; lines.hv"]


def test_one_circuit_needs_its_size(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError, match="E has large_failure_method equal_circuit_share, which needs the size of one circuit.*virtual_unitsize above 0"):
        _solve(tmp_path_factory, "fm_no_size", double_line(), ["connection", "E", "large_failure_method", b64("equal_circuit_share")])


# ─── a plant with a flow that its size does not limit ──────────────────────


def _with_heat(method: str, share: float, ratio: float, lines: float) -> Model:
    """The plant of 2 x 50 MW with heat, 20 MW with ``conversion_flow_coeff`` 0, as a second output outside the network, in the reserve group."""
    plant = {"mw": 2.0, "virtual_unitsize": 50.0, "conversion_method": "constant_efficiency", "efficiency": 0.5, "large_failure_method": method}
    plant |= {"startup_method": "integer", "startup_cost": 0.0} if method == "full_subunit_when_online" else {}
    model = _town(plant=plant, ab=lines, ac=lines, cb=100.0).node("heat").add("node", "fuel", node_type="balance", inflow=1000.0, penalty_down=0.0)
    model.add("unit__inputNode", ["U", "fuel"]).add("unit__outputNode", ["U", "heat"], conversion_flow_coeff=0.0)
    model.values.append(["node", "heat", "inflow", b64(-20.0)])
    return model.reserve("U", "heat", share, **({"large_failure_ratio": ratio} if ratio else {}))


#: ``(method, share, ratio of the heat, MW of a line, MW of the plant, requirement)``
FREE_FLOW = [
    # The heat is no part of a full subunit: as without it, 50 <= 2 x 30.
    ("full_subunit_always", 0.0, 0.0, 30.0, 100.0, 50.0), ("full_subunit_when_online", 0.0, 0.0, 30.0, 100.0, 50.0), ("exact_subunit", 0.0, 0.0, 30.0, 100.0, 50.0),
    # Of the reserve held there, 0.1 · 100, one subunit has 5, and all that fails is asked for at the node of the plant: 55 <= 60.
    ("full_subunit_always", 0.1, 0.0, 30.0, 100.0, 55.0), ("full_subunit_when_online", 0.1, 0.0, 30.0, 100.0, 55.0), ("exact_subunit", 0.1, 0.0, 30.0, 100.0, 55.0),
    # An equal share of what flows, the heat with its ratio too: U / 2 <= 2 x 20 through the lines, and (80 + 20) / 2 in all.
    ("equal_subunit_share", 0.0, 0.0, 20.0, 80.0, 40.0), ("equal_subunit_share", 0.0, 1.0, 20.0, 80.0, 50.0),
    # All of it: U <= 2 x 20, and 40 + 20.
    ("whole_flow", 0.0, 1.0, 20.0, 40.0, 60.0)]


def test_a_plant_with_a_flow_without_a_limit(tmp_path_factory) -> None:
    cases = {f"{method}.{share}.{ratio}.": (_with_heat(method, share, ratio, way), mw, need) for method, share, ratio, way, mw, need in FREE_FLOW}
    step = _solve(tmp_path_factory, "fm_free", side_by_side({key: model for key, (model, _mw, _need) in cases.items()}), ["solve", SOLVE, "solver_mip_gap", b64(0.0)])
    assert _outages(step) == sorted((f"{key}U (fast up)", "unit") for key in cases) and len(cases) == 9
    summary = reserve_requirement_report(step.flex_data, step.solution)[0]
    assert summary["shortfall"].to_list() == [pytest.approx(0.0, abs=1e-4)] * len(STEPS) * 9
    for key, (_model, mw, need) in cases.items():
        _assert_mw(step, **{f"{key}L": 100.0 - mw})
        assert summary.filter(pl.col("node_group") == f"{key}area")["requirement_n_1"].to_list() == [pytest.approx(need, abs=1e-3)] * len(STEPS), key
