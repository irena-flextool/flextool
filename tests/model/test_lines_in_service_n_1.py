"""N-1 security with AC lines that the solve builds, retires or extends in whole units (``engine/model/_n_1_switched.py``).

Hand values, CUR per hour, in the model of ``test_lines_in_service``: gA at A costs 20 CUR/MWh, gB at B 50, the load is at B, every line has 100 MW
and a reactance of 0.1 p.u. (susceptance b = 1000 MW/rad) unless the test says otherwise.  P is the output of gA, X the cost of the
unit of the line A-B that the solve decides, per hour in service.

**A second line A-B beside the triangle** (A-B, A-C, C-B), load 180.  Out: after the outage of A-B all of P is on A-C-B: P = 100, 2000 + 4000 =
**6000**.  Built: P has shares 0.4, 0.4 on the two lines A-B and 0.2 on A-C-B; after the outage of one the other has 2/3 P: P = 150, 3000 + 1500 =
**4500** + X.  Built below X = 1500 (without N-1 security below 900).

*The bound of the angle* while the line is out: 1000 · 0.1 = 100 MW before an outage; the outage of A-B moves 100 MW over A-C-B, which has 0.2 / 100
per MW: 200 more, 300.  All of P on A-C-B holds 0.002 · P rad between A and B, 2 P MW on the open line: 300 at P = 150, the most before an outage, which
overloads that cost nothing allow.

*The bound of the flow* of the line in service: 100 + the 100 that A-B can lose.  A-C-B with a hundredth of the susceptance leaves both at 100 / 101 of P after an outage.

**The outage of the new line itself**: load 300 and a new line of 200 MW.  Out: P = 100, 2000 + 10000 = **12000**.  Built: after its outage 2/3 P
on A-B: P = 150, 3000 + 7500 = **10500** + X.

**Retirement** of A-B of the triangle, load 150.  Kept, P = 100: 2000 + 2500 = **4500** + F.  Retired, A-C and C-B are the only way to B, and
the outage of a line that is the only way may lose nothing: P = 0, **7500**.  Kept below F = 3000 (without N-1 security below 1500).
"""
from __future__ import annotations

import copy

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model._n_1_flows import Steps
from flextool.engine.preprocess.flex_data._n_1_security import _fewest_in_service
from flextool.engine.output._n_1_report import largest_overload, line_report, lost_report
from tests.engine._unit_db import RunCache, b64, build, cstr_over, utf8
from tests.model._n_1_db import ONE_CIRCUIT, SOLVE, dc_model, names
from tests.model.test_lines_in_service import (AB, AC, CB, LINE, NEW, RELAXED, RETIRABLE, _ac, _chain, _cost, _flows, _in_service, _new_line,
                                               _said)
from tests.model.test_whole_units import ENDS, _decided, _from_a, _per_hour

pytestmark = pytest.mark.solver

_RUNS = RunCache()
TRIANGLE = {"ab": AB, "ac": AC, "cb": CB}
N_1 = "dc_power_flow_n_1"
METHODS = pytest.mark.parametrize("rounds", ["all_constraints", "violated_constraints"])


def _solve_method(method: str) -> list:
    return [["solve", SOLVE, "n_1_solve_method", b64(method)]]


def _listed(model: tuple[list, list], *outages: str) -> tuple[list, list]:
    """The *outages* are those that the group lists."""
    return [*model[0], *(["group__connection", ["net", c], None] for c in outages)], model[1]


def _guarded(model: tuple[list, list], *lines: str) -> tuple[list, list]:
    """Only the *lines* are protected."""
    return ([*model[0], ["group", "guard", None], *(["group__connection", ["guard", c], None] for c in lines)],
            [*model[1], ["group", "guard", "n_1_monitored_lines", b64("yes")]])


def _steps(tmp_path_factory, model: tuple[list, list]) -> dict:
    return _RUNS.get(tmp_path_factory, alt="lis_n1", base_chain=["init"], entities=model[0], values=model[1])[0]


def _step(tmp_path_factory, model: tuple[list, list]):
    return next(iter(_steps(tmp_path_factory, model).values()))


def _report(step) -> dict[str, dict]:
    """``{line: its row}`` of the N-1 report in the first step."""
    report = line_report(step.flex_data, step.solution, Steps(step.flex_data, None))
    return {row["connection"]: row for row in report.filter(pl.col("time") == "t0001").iter_rows(named=True)}


def _lost(step) -> dict[str, float]:
    report = lost_report(step.flex_data, step.solution, Steps(step.flex_data, None))
    return {} if report is None else {o: mw for o, t, mw in report.select("outage", "time", "lost").iter_rows() if t == "t0001"}


def _solved_with(step, table: str = "n_1_switched", **fields) -> float:
    """The cost per hour of the solve *step* with other values in a table of the data: ``{column: factor}``."""
    data = copy.copy(step.flex_data)
    setattr(data, table, getattr(data, table).with_columns(pl.col(name) * factor for name, factor in fields.items()))
    solution = build(data).solve(options={"mip_rel_gap": 0.0})
    assert solution.optimal
    return solution.obj / (5.0 * 8760.0)


# ─── a new line ────────────────────────────────────────────────────────────


@METHODS
@pytest.mark.parametrize("x, built, cost", [(800.0, 1.0, 5300.0), (1400.0, 1.0, 5900.0), (1600.0, 0.0, 6000.0)])
def test_a_second_line(tmp_path_factory, x, built, cost, rounds) -> None:
    step = _step(tmp_path_factory, _ac(NEW, 180.0, TRIANGLE, x=x, method=N_1, extra=_solve_method(rounds)))
    assert _decided(step) == _in_service(step.solution) == {"p2020": built}
    assert _per_hour(step) == pytest.approx(cost, rel=1e-7)
    assert (step.flex_data.n_1_rows is None) == (rounds == "all_constraints")


def test_the_results_are_those_of_the_network_that_was_built(tmp_path_factory) -> None:
    """Built, P = 150: A-B and the new line have 60 and 100 after the outage of each other, A-C-B 30 and 50.  Out, P = 100: A-B 66.7 and 100 after the outage of A-C, A-C-B
    33.3 and 100 after that of A-B; the line that is not there is in no row and is no outage."""
    step = _step(tmp_path_factory, _ac(NEW, 180.0, TRIANGLE, x=1400.0, method=N_1))
    rows = _report(step)
    assert {p: (row["flow_after"], row["rating_after"], row["overload"]) for p, row in rows.items()} == {
        "ab": (pytest.approx(100.0, abs=1e-3), 100.0, 0.0), "link": (pytest.approx(100.0, abs=1e-3), 100.0, 0.0),
        "ac": (pytest.approx(50.0, abs=1e-3), 100.0, 0.0), "cb": (pytest.approx(50.0, abs=1e-3), 100.0, 0.0)}
    assert (rows["ab"]["outage"], rows["link"]["outage"], rows["ac"]["outage"]) == ("link", "ab", "ab")
    step = _step(tmp_path_factory, _ac(NEW, 180.0, TRIANGLE, x=1600.0, method=N_1))
    rows = _report(step)
    assert {p: (abs(row["flow_after"]), row["outage"]) for p, row in rows.items()} == {
        p: (pytest.approx(100.0, abs=1e-3), outage) for p, outage in (("ab", "ac"), ("ac", "ab"), ("cb", "ab"))}
    assert largest_overload(step.flex_data, step.solution) is None and _lost(step) == {}


FREE = [["group", "net", "penalty_n_1_overload", b64(0.0)]]


@pytest.mark.parametrize("others", [{}, {"invest_method": "retire_no_limit", "capacity_integrality_method": "integer", "existing": 1.0, "virtual_unitsize": 100.0,
                                         "fixed_cost": 0.0, "lifetime_technical": 40.0}], ids=["over_sure_lines", "over_lines_that_can_go"])
def test_the_bound_of_the_angle_after_an_outage_is_reached(tmp_path_factory, others) -> None:
    """Free overloads, X = 5000: not built, P = 150: 3000 + 1500 = 4500, and 300 MW on the open line after the outage of A-B.  With 0.9 of the bound P = 135: 5000 or more.
    A-C and C-B exist, or can also be retired, free of cost: then the bound is that of the longest path that they can make."""
    lines = {"ab": AB, "ac": ("A", "C", {**LINE, **others}), "cb": ("C", "B", {**LINE, **others})}
    step = _step(tmp_path_factory, _ac(NEW, 180.0, lines, x=5000.0, method=N_1, extra=FREE))
    assert _decided(step) == {"p2020": 0.0}
    assert step.flex_data.n_1_switched.filter((pl.col("o") == "ab") & (pl.col("p") == "link"))["big_m"].to_list() == [pytest.approx(300.0)]
    assert _solved_with(step, big_m=1.0) == pytest.approx(4500.0, rel=1e-7)
    assert _solved_with(step, big_m=0.9) == pytest.approx(2700.0 + 45.0 * 50.0, rel=1e-7)


def test_the_bound_of_the_flow_after_an_outage_is_no_rating(tmp_path_factory) -> None:
    """Only A-C and C-B are protected, x = 5 each.  Load 180, X = 100: built, P = 180: 3600 + 100, and the new line has 178 MW after the outage of A-B.  Three quarters of the bound (half of
    either part of it) are 150 MW: P = 151.5: 3030 + 1425 + 100."""
    long = {**LINE, "reactance": 5.0}
    step = _step(tmp_path_factory, _guarded(_ac(NEW, 180.0, {"ab": AB, "ac": ("A", "C", long), "cb": ("C", "B", long)}, x=100.0, method=N_1), "ac", "cb"))
    assert _decided(step) == {"p2020": 1.0}
    assert _per_hour(step) == pytest.approx(3700.0, rel=1e-7)
    assert _solved_with(step, most_flow=0.75) == pytest.approx(4555.0, rel=1e-7)


def test_the_most_that_a_flow_changes_is_needed(tmp_path_factory) -> None:
    """A row is left out where the most that the flow changes fits between capacity and rating after an outage.  A-C-B has the reactance of A-B, ratings are 150 MW, load 200, X = 9000: after
    the outage of A-B all of P is on A-C-B: P = 150: 3000 + 2500.  With half of the 100 MW that A-B can lose the row would go: P = 200, 4000."""
    lines = {name: (a, b, {"existing": 100.0, "reactance": x, "post_outage_rating_ratio": 1.5}) for name, a, b, x in (
        ("ab", "A", "B", 0.1), ("ac", "A", "C", 0.05), ("cb", "C", "B", 0.05))}
    step = _step(tmp_path_factory, _ac(NEW, 200.0, lines, x=9000.0, method=N_1))
    assert _per_hour(step) == pytest.approx(5500.0, rel=1e-7)
    assert _solved_with(step, "n_1_switched_pair", most=0.5) == pytest.approx(4000.0, rel=1e-7)


def test_the_bounds_come_from_what_a_line_can_carry(tmp_path_factory, monkeypatch) -> None:
    """A-B can be retired and built again without a limit: 1e6 MW, but the angles of its nodes let it carry no more than 1000 · 2π.  Every bound follows the most capacity of a
    line (``most_capacity``): 300 MW on A-C and C-B in place of 100."""
    from flextool.engine.preprocess.flex_data import _dc_network

    def bound(link: dict, x: float, column: str) -> float:
        step = _step(tmp_path_factory, _ac(link, 180.0, {**TRIANGLE, "ac": AC}, x=x, method=N_1))
        return step.flex_data.n_1_switched.filter((pl.col("o") == "ac") & (pl.col("p") == "link"))[column].item()

    assert bound({**RETIRABLE, "invest_method": "invest_retire_no_limit"}, 1500.0, "most_flow") == pytest.approx(2000.0 * 3.14159265 + 100.0)
    assert bound(NEW, 1500.0, "most_flow") == pytest.approx(200.0)
    original = _dc_network.most_capacity
    monkeypatch.setattr(_dc_network, "most_capacity", lambda d, procs: original(d, procs).with_columns(
        most=pl.when(pl.col("p").is_in(["ac", "cb"])).then(300.0).otherwise(pl.col("most"))))
    monkeypatch.setitem(globals(), "_RUNS", RunCache())        # a run of a patched engine is not kept
    assert bound(NEW, 1500.0, "most_flow") == pytest.approx(400.0)


def test_an_overload_of_a_new_line_has_its_price(tmp_path_factory) -> None:
    """A MW above the ratings costs 5.  Load 180, X = 100.  Built, P = 180: each of the lines A-B has 2/3 · 180 = 120 after the outage of the other, 2 · 20 · 5 =
    200: 3600 + 200 + 100.  Not built it would be P = 150 (100 MW on A-B before the outage), 50 MW above on A-C and on C-B, 50 on A-B: 4500 + 750."""
    cheap = [["group", "net", "penalty_n_1_overload", b64(5.0)]]
    step = _step(tmp_path_factory, _ac(NEW, 180.0, TRIANGLE, x=100.0, method=N_1, extra=cheap))
    assert _per_hour(step) == pytest.approx(3900.0, rel=1e-7)
    mw, line, outage = largest_overload(step.flex_data, step.solution)
    assert mw == pytest.approx(20.0, abs=1e-3) and {line, outage} == {"ab", "link"}


def test_a_line_that_is_not_built_carries_nothing_after_an_outage(tmp_path_factory) -> None:
    """Free overloads, X = 1600: P = 150 is the most that A-B takes before an outage, 4500.  The line that is out has flow 0 after each outage: Δu = f."""
    step = _step(tmp_path_factory, _ac(NEW, 180.0, TRIANGLE, x=1600.0, method=N_1, extra=FREE))
    assert _decided(step) == {"p2020": 0.0}
    assert _per_hour(step) == pytest.approx(4500.0, rel=1e-7)
    assert utf8(step.solution.value("v_n_1_switched_flow"))["value"].abs().max() <= 1e-6
    assert _report(step)["ac"]["flow_after"] == pytest.approx(150.0, abs=1e-3)


@METHODS
@pytest.mark.parametrize("x, built, cost", [(1400.0, 1.0, 11900.0), (1600.0, 0.0, 12000.0)], ids=["built", "not_built"])
def test_the_outage_of_the_new_line(tmp_path_factory, x, built, cost, rounds) -> None:
    step = _step(tmp_path_factory, _ac(NEW, 300.0, TRIANGLE, x=x, size=200.0, method=N_1, extra=_solve_method(rounds)))
    assert _decided(step) == {"p2020": built}
    assert _per_hour(step) == pytest.approx(cost, rel=1e-7)
    if built:
        on = _flows(step)
        assert (on["ab"], on["link"], on["ac"]) == tuple(pytest.approx(v, abs=1e-3) for v in (60.0, 60.0, 30.0))


def test_only_the_lines_that_are_protected_have_a_rating(tmp_path_factory) -> None:
    """Only A-C and C-B are protected.  Load 300, a new line of 200 MW, X = 1000: before an outage 0.4 P ≤ 100 on A-B: P = 250.  After the outage of A-B the new
    line has 167 and A-C-B 83, after that of the new line A-B has 167, above its rating: 5000 + 2500 + 1000."""
    step = _step(tmp_path_factory, _guarded(_ac(NEW, 300.0, TRIANGLE, x=1000.0, size=200.0, method=N_1), "ac", "cb"))
    assert _per_hour(step) == pytest.approx(8500.0, rel=1e-7)
    assert set(_report(step)) == {"ac", "cb"}


# ─── a new area ────────────────────────────────────────────────────────────


def _two_areas(x1: float, x2: float, *, extra=()) -> tuple[list, list]:
    """B-C exists, A is alone; load 180 at C, where gC costs 50; new: A-B at *x1*, A-C at *x2*."""
    ents, vals = _ac(NEW, 0.0, {"c2": ("A", "C", _new_line(x2)), "cb": CB}, x=x1, method=N_1, extra=extra)
    ents += [["unit", "gC", None], ["unit__outputNode", ["gC", "C"], None]]
    return ents, vals + [["node", "C", "inflow", b64(-180.0)], ["unit", "gC", "existing", b64(400.0)], ["unit", "gC", "conversion_method", b64("none")],
                         ["unit__outputNode", ["gC", "C"], "other_operational_cost", b64(50.0)]]


def test_lines_that_join_a_new_area(tmp_path_factory) -> None:
    """X = 1000 and 2000: only A-B, P = 100 on it and on C-B: 7000, as without N-1 security: its outage splits the network.  So does that of C-B.  X = 100 and
    200: both, P = 150: 3000 + 1500 + 300 = 4800, and B-C has 50.  Its outage leaves 150 on A-C, 100 are allowed; but B-C splits the network of the lines that
    exist, so nothing is asked for.  The results show it: 50 MW above the rating, not priced."""
    step = _step(tmp_path_factory, _two_areas(1000.0, 2000.0))
    assert _in_service(step.solution) == {"p2020": 1.0} and _in_service(step.solution, "c2") == {"p2020": 0.0}
    assert _per_hour(step) == pytest.approx(7000.0, rel=1e-7)
    assert _lost(step) == {"link": pytest.approx(100.0, abs=1e-3), "cb": pytest.approx(100.0, abs=1e-3)}
    step = _step(tmp_path_factory, _two_areas(100.0, 200.0))
    assert _per_hour(step) == pytest.approx(4800.0, rel=1e-7)
    assert _lost(step) == {}
    row = _report(step)["c2"]
    assert (row["overload"], row["priced"]) == (pytest.approx(50.0, abs=1e-3), 0.0)


# ─── a line that can go ────────────────────────────────────────────────────


@METHODS
@pytest.mark.parametrize("f, retired, cost", [(1600.0, 0.0, 6100.0), (2900.0, 0.0, 7400.0), (3100.0, 1.0, 7500.0)])
def test_a_line_that_can_be_retired(tmp_path_factory, f, retired, cost, rounds) -> None:
    """The objective has F of what exists as a saving."""
    step = _step(tmp_path_factory, _ac(RETIRABLE, 150.0, {"ac": AC, "cb": CB}, x=f, method=N_1, extra=_solve_method(rounds)))
    assert _decided(step, "v_divest_p") == {"p2020": retired} and _in_service(step.solution) == {"p2020": 1.0 - retired}
    assert _per_hour(step) + f == pytest.approx(cost, rel=1e-7)
    if retired:
        assert _flows(step)["ac"] == pytest.approx(0.0, abs=1e-4)
        assert _lost(step) == {"ac": pytest.approx(0.0, abs=1e-3), "cb": pytest.approx(0.0, abs=1e-3)}


def test_an_area_that_only_new_lines_join_shifts_its_angles(tmp_path_factory) -> None:
    """D-E is joined by one or two new lines that are worth nothing: P = 100 as without them, 6000.  After the outage of A-B the angle of B falls by 0.2 / 3 rad
    more, and D and E follow it, or lie between."""
    double = {"existing": 100.0, "reactance": 0.1}
    for joins in ({"n1": ("B", "D", _new_line(500.0))}, {"n1": ("B", "D", _new_line(500.0)), "n2": ("A", "E", _new_line(2500.0))}):
        lines = {**TRIANGLE, "d1": ("D", "E", double), "d2": ("D", "E", double), **joins}
        step = _step(tmp_path_factory, _ac(NEW, 180.0, lines, x=1600.0, method=N_1, extra=()))
        assert _decided(step) == {"p2020": 0.0} and {_in_service(step.solution, p)["p2020"] for p in joins} == {0.0}
        assert _per_hour(step) == pytest.approx(6000.0, rel=1e-7)
        assert "v_n_1_area_angle" in step.solution._vars


def test_the_bound_of_a_line_that_is_retired_is_needed(tmp_path_factory) -> None:
    """The line beside the triangle exists and can go: F = 1600: out, 6000 as above.  Half of the bound: P = 75 without it, so it stays: 4500 + 1600 = 6100."""
    step = _step(tmp_path_factory, _ac(RETIRABLE, 180.0, TRIANGLE, x=1600.0, method=N_1))
    assert _decided(step, "v_divest_p") == {"p2020": 1.0}
    assert _solved_with(step, big_m=1.0) + 1600.0 == pytest.approx(6000.0, rel=1e-7)
    assert _solved_with(step, big_m=0.5) + 1600.0 == pytest.approx(6100.0, rel=1e-7)


@pytest.mark.parametrize("extend, p, cost", [(10.0, 100.0, 5500.0), (40.0, 0.0, 7500.0)], ids=["extended", "ends"])
def test_a_line_that_can_be_extended(tmp_path_factory, extend, p, cost) -> None:
    """A-B of the triangle ends its life with the first period, load 150 in both: 4500 in the first.  Kept at 10 CUR/MW per hour: 4500 + 1000; at 40 it would be 8500:
    it ends, and A-C-B is the only way."""
    link = {**ENDS, "existing": 1.0, "reactance": 0.1, "life_extension_cost": extend * 43.8, "life_extension_years": 5.0}
    step = _step(tmp_path_factory, _ac(link, 0.0, {"ac": AC, "cb": CB}, x=0.0, loads={"p2020": 150.0, "p2025": 150.0}, method=N_1))
    assert 2.0 * _per_hour(step, 2) == pytest.approx(4500.0 + cost, rel=1e-7)
    assert _from_a(step) == {"p2020": pytest.approx(100.0, abs=1e-4), "p2025": pytest.approx(p, abs=1e-4)}


def test_two_circuits_that_can_be_retired(tmp_path_factory) -> None:
    """A-B has two circuits of 100 MW and the reactance 0.1 of both, beside A-C-B.  Load 180, F = 100 each.  The solve can leave one of them, so the outage of the
    whole line counts, also when it keeps both: all of P on A-C-B: P = 100, 6000.  One circuit is enough for it: the outage of A-C leaves 100 on its 100 MW, and
    that of a half of it P / 2 on 50 MW: 6000 + 100.  A solve that cannot retire any has one outage of a circuit: 500 beside 500 MW/rad, a half of P, 90, on
    the 100 MW of the other, and after that of A-C all of P on 200 MW: P = 180, 3600.  With *whole_flow* it loses both: P = 100, as the solve that can retire one."""
    link = {**RETIRABLE, "existing": 2.0, **ONE_CIRCUIT}
    step = _step(tmp_path_factory, _ac(link, 180.0, {"ac": AC, "cb": CB}, x=100.0, method=N_1))
    assert _decided(step, "v_divest_p") == {"p2020": 1.0}
    assert _per_hour(step) + 200.0 == pytest.approx(6100.0, rel=1e-7)
    step = _step(tmp_path_factory, _ac({**link, "invest_method": "not_allowed"}, 180.0, {"ac": AC, "cb": CB}, x=100.0, method=N_1))
    assert _flows(step)["gA"] == pytest.approx(180.0, abs=1e-4)
    link = {**RETIRABLE, "existing": 2.0, "invest_method": "not_allowed"}
    step = _step(tmp_path_factory, _ac(link, 180.0, {"ac": AC, "cb": CB}, x=100.0, method=N_1))
    assert _flows(step)["gA"] == pytest.approx(100.0, abs=1e-4)


@METHODS
@pytest.mark.parametrize("limit", [None, 100.0], ids=["all", "one"])
@pytest.mark.parametrize("fails", [{}, ONE_CIRCUIT], ids=["whole_flow", "equal_circuit_share"])
def test_circuits_that_can_be_retired_and_are_in_service_in_part(tmp_path_factory, fails, limit, rounds) -> None:
    """K of 3 x 100 MW (1000 MW/rad) with ``availability`` 0.5 beside E of 400 MW (500), load 300; keeping K costs nothing.  All of it is kept, 1.5 circuits in service: K carries 2/3 P.  When one
    fails, a third of K is left: 333 beside 500 MW/rad, 0.4 P on 50 MW: P = 125, 2500 + 8750 = 11250.  The solve can leave none (or two, *one*): then no more than one is in service, and
    its outage is that of the whole line, which E covers."""
    k = {"existing": 3.0, "virtual_unitsize": 100.0, "reactance": 0.1, "availability": 0.5, "capacity_integrality_method": "integer", "invest_method": "retire_no_limit",
         "fixed_cost": 0.0, "lifetime_technical": 40.0, "discount_rate": 0.0, **fails}
    k |= {} if limit is None else {"invest_method": "retire_total", "retire_max_total": limit}
    invest = [["solve", SOLVE, name, names(["p2020"])] for name in ("invest_periods", "realized_invest_periods")]
    entities, values = dc_model({"K": ("A", "B", k), "E": ("A", "B", {"existing": 400.0, "reactance": 0.2})}, 300.0)
    step = _step(tmp_path_factory, (entities, [*values, *invest, ["solve", SOLVE, "solver_mip_gap", b64(0.0)], *_solve_method(rounds)]))
    assert _flows(step)["gA"] == pytest.approx(125.0, abs=1e-4)
    assert step.obj / 8760.0 == pytest.approx(11250.0, rel=1e-7)


@pytest.mark.parametrize("built, left, available, in_service, whole", [
    (3.0, 0.0, 1.0, 2.0, True), (3.0, 2.0, 1.0, 2.0, False), (3.0, 1.0, 1.0, 2.0, True),
    # Two of which a half is in service are one circuit: of three it is 1.5, also where four can be kept.
    (3.0, 0.0, 0.5, 1.5, True), (4.0, 0.0, 0.5, 1.5, True), (3.0, 2.0, 0.5, 1.5, True), (4.0, 3.0, 0.5, 1.5, False),
    # A part of a circuit stays.  At an availability above 1 the fewest are two all the same, and the outage of one that is left is the whole line.
    (2.5, 0.0, 1.0, 1.5, True), (2.0, 0.0, 1.02, 2.04, True), (2.0, 2.0, 1.02, 2.04, False),
    # Never more than one in service: only the outage of the whole line.
    (2.0, 0.0, 0.5, 1.0, True)])
def test_the_fewest_circuits_that_count(built, left, available, in_service, whole) -> None:
    assert _fewest_in_service(built, left, available, False) == (pytest.approx(in_service), whole)


# ─── links, coarse steps, relaxed integers ─────────────────────────────────


@pytest.mark.parametrize("fails, integer, limit, p", [
    ("equal_circuit_share", False, None, 260.0), ("equal_circuit_share", True, None, 200.0), ("equal_circuit_share", True, 80.0, 200.0), ("whole_flow", False, None, 200.0)])
def test_a_link_whose_poles_can_be_retired(tmp_path_factory, fails, integer, limit, p) -> None:
    """Two lines A-B and a DC link of 2 x 80 MW beside them, load 300, free of cost.  The outage of a line: 100 MW on both lines; that of a pole: 100 + F / n on
    200 MW.  n = 2: F = 160, P = 260.  A solve that can retire a pole in whole units counts the fewest that it can leave, 1: F = 100, P = 200, as
    where both poles fail."""
    link = {"existing": 2.0, "large_failure_method": fails, "is_DC": "yes", "invest_method": "retire_no_limit" if limit is None else "retire_total"}
    link |= {} if limit is None else {"retire_max_total": limit}
    step = _step(tmp_path_factory, _listed(_ac(link, 300.0, {"l1": AB, "l2": AB}, x=0.0, size=80.0, integer=integer, method=N_1), "l1", "l2", "link"))
    assert _flows(step)["gA"] == pytest.approx(p, abs=1e-3)


def test_three_poles_of_which_one_can_go(tmp_path_factory) -> None:
    """3 x 80 MW, at most 80 MW can be retired: n = 2.  S on the lines: S ≤ 100 and S + F / 2 ≤ 200: P = S + F = 200 + F / 2 = 320 at F = 240, of a load of 400 (n = 3:
    340, n = 1: 200)."""
    link = {"existing": 3.0, "is_DC": "yes", **ONE_CIRCUIT, "invest_method": "retire_total", "retire_max_total": 80.0}
    step = _step(tmp_path_factory, _listed(_ac(link, 400.0, {"l1": AB, "l2": AB}, x=0.0, size=80.0, method=N_1), "l1", "l2", "link"))
    assert _flows(step)["gA"] == pytest.approx(320.0, abs=1e-3)


@pytest.mark.parametrize("coarse", ["ABC", "AB"], ids=["all_nodes", "two_nodes"])
@pytest.mark.parametrize("x, cost", [(1400.0, 5900.0), (1600.0, 6000.0)], ids=["built", "not_built"])
def test_nodes_that_balance_over_two_steps(tmp_path_factory, coarse, x, cost) -> None:
    """The steps are alike, so the values are those of one step.  With C at the solve's step A-C and C-B have a flow per step."""
    ents, vals = _ac(NEW, 180.0, TRIANGLE, x=x, method=N_1)
    ents += [["group", "slow", None], *(["group__node", ["slow", n], None] for n in coarse)]
    step = _step(tmp_path_factory, (ents, [*vals, ["group", "slow", "new_stepduration", b64(2.0)]]))
    assert _per_hour(step) == pytest.approx(cost, rel=1e-7)
    assert cstr_over(build(step.flex_data), "n_1_rating_forward_coarse").height > 0


def test_overloads_of_coarse_lines_are_those_of_the_model(tmp_path_factory) -> None:
    """Ratings of 300 MW after an outage but of the new line, 5 for a MW above it: P = 180, 20 above.  Only the new line, whose flow after an outage can be all of it or nothing, has a row and with it an overload.  The network that
    is built has rows of its own, which say nothing about the model's."""
    more = {**LINE, "post_outage_rating_ratio": 3.0}
    lines = {name: (a, b, more) for name, (a, b, _line) in TRIANGLE.items()}
    ents, vals = _ac(NEW, 180.0, lines, x=100.0, method=N_1, extra=[["group", "net", "penalty_n_1_overload", b64(5.0)]])
    ents += [["group", "slow", None], *(["group__node", ["slow", n], None] for n in "ABC")]
    step = _step(tmp_path_factory, (ents, [*vals, ["group", "slow", "new_stepduration", b64(2.0)]]))
    assert _decided(step) == {"p2020": 1.0}
    assert {p: row["priced"] for p, row in _report(step).items()} == {"ab": 0.0, "ac": 0.0, "cb": 0.0, "link": pytest.approx(20.0, abs=1e-3)}


@pytest.mark.parametrize("rounds", ["all_constraints", "violated_constraints"])
def test_relaxed_integers_have_every_outage_and_no_statement(tmp_path_factory, capsys, rounds) -> None:
    """X = 1600: built in part the line lets more flow than none of it, at a cost below 6000 (whole units).  Its flows after an outage are not those of a network, so
    the results have none: its lines have rows without a loading."""
    step = _step(tmp_path_factory, _ac(NEW, 180.0, TRIANGLE, x=1600.0, method=N_1, extra=[*RELAXED, *_solve_method(rounds)]))
    share = _in_service(step.solution)["p2020"]
    assert 0.01 < share < 0.99 and _per_hour(step) < 6000.0 * (1.0 - 1e-6)
    assert step.flex_data.n_1_rows is None
    report = line_report(step.flex_data, step.solution, Steps(step.flex_data, None))
    assert set(report["connection"]) == {"link", *TRIANGLE} and report["flow_after"].null_count() == report["overload"].null_count() == report.height == 8
    assert largest_overload(step.flex_data, step.solution) is None
    assert "N-1 secure" not in capsys.readouterr().out


# ─── an investment solve and a dispatch after it ───────────────────────────


@pytest.mark.parametrize("load, size, x, p", [(180.0, 100.0, 1400.0, 150.0), (180.0, 100.0, 1600.0, 100.0), (300.0, 200.0, 1400.0, 150.0)],
                         ids=["built", "not_built", "its_own_outage"])
def test_the_dispatch_has_the_security_of_the_investment_solve(tmp_path_factory, load, size, x, p) -> None:
    ents, vals = _chain(NEW, load, TRIANGLE, method=N_1, x=x, size=size)
    steps = _steps(tmp_path_factory, (ents, [v for v in vals if v[2] != "reduce_network_detail_method"]))
    inv, disp = steps["inv"], steps["disp"]
    assert disp.flex_data.dc_line_switched is None and disp.flex_data.n_1_switched is None
    assert _flows(inv)["gA"] == pytest.approx(p, abs=1e-3) and _flows(disp)["gA"] == pytest.approx(p, abs=1e-3)
    assert _cost(inv) == pytest.approx(_cost(disp), abs=0.1)
    first, second = _report(inv), _report(disp)
    assert {k: (row["flow_after"], row["rating_after"], row["overload"]) for k, row in first.items()} == {
        k: (pytest.approx(row["flow_after"], abs=1e-3), pytest.approx(row["rating_after"]), pytest.approx(row["overload"], abs=1e-3))
        for k, row in second.items()}


# ─── what is refused ───────────────────────────────────────────────────────


def test_a_linear_new_line_is_refused_with_both_ways_out(tmp_path_factory) -> None:
    linear = {**_new_line(1000.0), "capacity_integrality_method": "linear"}
    with pytest.raises(FlexToolConfigError, match="build from zero: c2.*capacity_integrality_method.*integer.*reduce_network_detail_method.*n_1"):
        _step(tmp_path_factory, _ac(NEW, 180.0, {**TRIANGLE, "c2": ("A", "B", linear)}, x=1000.0, method=N_1))


def test_outages_that_reserve_replaces_are_refused(tmp_path_factory) -> None:
    """gA fails and gB has reserve for it, in the network of a line that the solve decides."""
    ents, vals = _ac(NEW, 180.0, TRIANGLE, x=1000.0, method=N_1)
    ents += [["reserve", "fast", None], ["group", "res", None], ["group__node", ["res", "B"], None], ["group__node", ["res", "A"], None],
             ["reserve__upDown__group", ["fast", "up", "res"], None],
             ["reserve__upDown__unit__node", ["fast", "up", "gA", "A"], None], ["reserve__upDown__unit__node", ["fast", "up", "gB", "B"], None]]
    vals += [["reserve__upDown__group", ["fast", "up", "res"], "reserve_method", b64("large_failure_only")],
             ["reserve__upDown__unit__node", ["fast", "up", "gA", "A"], "large_failure_ratio", b64(1.0)]]
    with pytest.raises(FlexToolConfigError, match=r"cannot yet.*link.*gA"):
        _step(tmp_path_factory, (ents, vals))


def test_the_warning_of_an_insecure_solve_and_its_tables(tmp_path_factory, coded_log) -> None:
    """The two new lines to a new area: W-0411 names the 50 MW on A-C that the solve did not ask to avoid."""
    from tests.engine._unit_db import write_run_outputs

    ents, vals = _two_areas(100.0, 201.0)
    steps, work, scenario = _RUNS.get(tmp_path_factory, alt="lis_n1", base_chain=["init"], entities=ents, values=vals, results=True)
    write_run_outputs(steps, work, scenario, tmp_path_factory.mktemp("lis_n1_out"))
    [said] = _said(coded_log(), "W-0411")
    assert "50 MW" in said


def test_names(tmp_path_factory) -> None:
    """The rows and variables of the outages, and that a model without a line to decide has none of them."""
    of_new = build(_step(tmp_path_factory, _ac(NEW, 180.0, TRIANGLE, x=1400.0, method=N_1)).flex_data)
    assert {n for n in of_new._vars if n.startswith("v_n_1_")} == {"v_n_1_switched_flow"}
    assert cstr_over(of_new, "n_1_switched_angle_max").height == cstr_over(of_new, "n_1_switched_in_service_back").height == 3 * 2      # outages of the triangle x steps
    areas = build(_step(tmp_path_factory, _with_a_loop(tmp_path_factory)).flex_data)
    assert "v_n_1_area_angle" in areas._vars and cstr_over(areas, "n_1_area_balance").height > 0


def _with_a_loop(_factory) -> tuple[list, list]:
    """Two new lines from the triangle to D, where a load is."""
    lines = {**TRIANGLE, "c2": ("A", "D", _new_line(10.0)), "c3": ("B", "D", _new_line(10.0))}
    ents, vals = _ac(NEW, 100.0, lines, x=1400.0, method=N_1)
    return ents, vals + [["node", "D", "inflow", b64(-50.0)]]
