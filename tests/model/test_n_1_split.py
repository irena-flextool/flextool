"""N-1 security of the DC power flow: the outage of a line that splits the network (``engine/model/_n_1_injection.py``).

Hand values, per hour.  **The bridge**: line ab (100 MW) from A to B, line cb from C to B.  A demand of 80 MW at B; gA at A 20, gB at B 60 and gC at C 50
CUR/MWh.  ab imports f = 80 − gB − gC; its outage cuts A off.  Reserve is upward and free of charge.

* **no_ratio**: nothing is required: f = 80, 1600; the 80 MW are lost, without a price.
* **weak_line** (cb 30 MW, gB holds no reserve, gC does, ``large_failure_ratio`` 1 of ab at B): after the outage cb carries gC + f ≤ 30: f = 30, gB = 50:
  600 + 3000 = 3600, nothing is lost.  With *dc_power_flow_n_0* 1600.
* **two_providers** (gB holds up to 20 MW): d_B ≤ 20, gC + d_C ≤ 30, d_B + d_C = f: f = 50, gB = 30: 1000 + 1800 = 2800.
* **strong_line** (cb 100 MW): f ≤ 20 + (100 − gC) and gC + f − 20 ≤ 100: f = 80, 1600.
* **wrong_side** (cb 100 MW, twice that after an outage; gC only 40 MW; gA holds reserve too): f ≤ 20 + 40 − gC, what gA holds does not count: f = 60,
  gB = 20: 2400.  No deployment can overload cb (1 · 100 ≤ (2 − 1) · 100), so there is no variable and no row for it.
* **town** (only gB, 100 MW, holds reserve, up to 50 MW): f ≤ 50: gB = 30, 2800.  No provider is behind cb: no variable at all.
* **half** (as the town, ratio 0.5): 0.5 f ≤ 50: f = 80; 40 MW are replaced, 40 lost.
* **export** (downward reserve, ratio at A; gA is 100 MW and holds up to 50): A loses an export of f ≤ 50: 2800.  What gB could give less does not count.
* **one_circuit** (ab 2 × 50 MW, twice that after an outage, reserve of the town, *equal_circuit_share* as in all cases with circuits): one circuit fails: f / 2 ≤ 50 and f ≤ 100: f = 80.
* **both_circuits** (*whole_flow*): all of f is lost: f ≤ 50: 2800.  **last_circuit** (1 × 100 MW): as the town.
* **one_in_service** (2 × 50 MW, ``availability`` 0.5; gB holds nothing, gA holds enough on the wrong side): the one circuit in service is the whole line: f ≤ 0:
  gB = 80, as with 1 × 50 MW.
* **circuit_in_a_step** (2 × 50 MW, twice that after an outage; gB holds 30 MW): step 1, both in service: f / 2 ≤ 30: f = 60.  Step 2, ``availability`` 0.5: f ≤ 30.
* **part_of_a_circuit** (the same with 0.75, 1.5 circuits): f / 1.5 ≤ 30: f = 45.  What is left of ab, 25 MW, carries it (≤ 50).
* **in_a_step**: a second line ab2 beside ab, out of service in step 2.  Step 1: nothing is split, 80 MW.  Step 2: f ≤ 50, 2800.
* **both_ends**: the ratio at A and B.  RA (30 MW) at A and RB (40 MW) at B, 200 CUR/MWh, hold reserve; LA at A costs 300; gA is 100 MW.  Step 1, 80 MW at B:
  f ≤ 40: gA = gB = 40.  Step 2, 150 MW at A: gA = 100, the import f + RA ≤ 30 (RA holds what it does not give), so f = 30, LA = 20.
* **generator**: the town of ``test_n_1_injection`` with U behind a line xa: what fits through its lines after the outage of xa is 85 MW: L = 15.
* **storage_replaces**: a storage S at B in place of the reserve of gB, 40 MW at 70 CUR/MWh, so that it only holds reserve: f ≤ 40: gB = 40.
* **storage_fails**: S at C, 60 MW, free, needs reserve too, and only gB holds some, 20 MW: S ≤ 20 and f ≤ 20: gB = 40.
* **link_in_a_step**: a link hv beside ab with the ratio at B, and ab out of service in step 2, where hv alone joins the two: there hv ≤ 50, gB = 30.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.model._n_1_flows import Steps
from flextool.engine.output._n_1_report import largest_overload, largest_uncovered, line_report, lost_report
from flextool.engine.output._reserve_report import reserve_requirement_report
from tests.db_utils import named_apart
from tests.engine._unit_db import RunCache, b64, build, cstr_over, unitsize, utf8
from tests.model._n_1_db import ROLLING, SOLVE, STEPS, by_index, names
from tests.model.test_n_1_injection import LINK, Model, _benders, _mw, _outages, _with_providers

pytestmark = pytest.mark.solver

_RUNS = RunCache()


def _bridge(*, ab: dict | None = None, cb: float = 100.0, more: dict | None = None, **kwargs) -> Model:
    lines = {"ab": ("AB", {"existing": 100.0, **(ab or {})}), "cb": ("CB", {"existing": cb}), **(more or {})}
    return _plant(Model(**{"demand": {"B": 80.0}, "lines": lines, **kwargs}), "gA", 400.0, 20.0)


def _plant(model: Model, name: str, mw: float, cost: float, share: float | None = None) -> Model:
    node = name[1]
    model.add("unit", name, existing=mw, conversion_method="none").add("unit__outputNode", [name, node], other_operational_cost=cost)
    return model if share is None else model.reserve(name, node, share)


def _ratio(model: Model, node: str = "B", ratio: float = 1.0, line: str = "ab") -> Model:
    return model.reserve(line, node, 0.0, cls=LINK, large_failure_ratio=ratio)


def _three(cb: float, *, b: float | None, c: tuple[float, float] = (100.0, 1.0), **kwargs) -> Model:
    return _plant(_plant(_ratio(_bridge(cb=cb, **kwargs)), "gB", 100.0, 60.0, b), "gC", c[0], 50.0, c[1])


def _town(ratio: float = 1.0, **kwargs) -> Model:
    return _plant(_ratio(_bridge(**kwargs), ratio=ratio), "gB", 100.0, 60.0, 0.5)


def _wrong_side() -> Model:
    model = _three(100.0, b=0.2, c=(40.0, 1.0), post_outage_rating_ratio=2.0)
    return model.reserve("gA", "A", 1.0)


def _export() -> Model:
    model = _plant(_ratio(_bridge(ud="down"), "A"), "gB", 100.0, 60.0, 1.0).reserve("gA", "A", 0.5)
    model.values = [v if v != ["unit", "gA", "existing", b64(400.0)] else [*v[:3], b64(100.0)] for v in model.values]
    return model


def _both_ends() -> Model:
    demand = {"A": by_index("time", {"t0001": 0.0, "t0002": -150.0}), "B": by_index("time", {"t0001": -80.0, "t0002": 0.0})}
    model = _ratio(_ratio(Model(demand=demand, lines={"ab": ("AB", {"existing": 100.0})})), "A")
    for name, mw, cost, share in (("gA", 100.0, 20.0, None), ("gB", 100.0, 60.0, None), ("RA", 30.0, 200.0, 1.0), ("RB", 40.0, 200.0, 1.0), ("LA", 400.0, 300.0, None)):
        _plant(model, name, mw, cost, share)
    return model


def _generator() -> Model:
    lines = {"ab": ("AB", {"existing": 40.0}), "ac": ("AC", {"existing": 60.0}), "cb": ("CB", {"existing": 50.0}), "xa": ("XA", {"existing": 100.0})}
    return _ratio(_with_providers(Model(lines=lines)).unit("U", "X", 100.0).unit("L", "A"), "A", line="xa")


def _circuits(share: float, available) -> Model:
    """ab of 2 × 50 MW; gB holds the reserve (*share*), or without a share gA on the other side."""
    model = _plant(_ratio(_bridge(ab={**PAIR, "availability": available})), "gB", 100.0, 60.0, share or None)
    return model if share else model.reserve("gA", "A", 1.0)


def _storage(node: str, mw: float, share: float, cost: float = 0.0, **reserve) -> Model:
    model = _plant(_ratio(_bridge()), "gB", 100.0, 60.0, None if share else 0.2)
    model.add("storage", "S", storage_method="discharge_only", unit_size_energy=1000.0, unit_size_flow=mw, efficiency=1.0, number_of_existing_storages=1.0,
              storage_state_start=1.0, storage_start_end_method="fix_start", other_operational_cost=cost)
    return model.add("storage__node", ["S", node]).reserve("S", None, share, cls="reserve__upDown__storage", **reserve)


def _link_in_a_step() -> Model:
    model = _plant(_bridge(ab={"availability": IN_STEP_1}), "gB", 100.0, 60.0, 0.5).link("hv", "A", "B", existing=100.0, is_DC="yes")
    return _ratio(model, line="hv")


IN_STEP_1 = by_index("time", {"t0001": 1.0, "t0002": 0.0})
HALF_IN_STEP_2 = by_index("time", {"t0001": 1.0, "t0002": 0.5})
PAIR = {"large_failure_method": "equal_circuit_share", "virtual_unitsize": 50.0, "existing": 2.0, "post_outage_rating_ratio": 2.0}
OF_AB = [("ab (fast up)", "line")]
#: ``{case: (model, the output of each process [MW], in both steps or in each, the outages that need reserve, the MW that ab loses)}``
CASES = {
    "no_ratio": (_plant(_bridge(), "gB", 100.0, 60.0, 0.5), {"gA": 80.0}, [], 80.0),
    "weak_line": (_three(30.0, b=None), {"gA": 30.0, "gB": 50.0, "gC": 0.0}, OF_AB, 0.0),
    "n_0": (_three(30.0, b=None, method="dc_power_flow_n_0"), {"gA": 80.0}, [], None),
    "two_providers": (_three(30.0, b=0.2), {"gA": 50.0, "gB": 30.0, "gC": 0.0}, OF_AB, 0.0),
    "strong_line": (_three(100.0, b=0.2), {"gA": 80.0}, OF_AB, 0.0),
    "wrong_side": (_wrong_side(), {"gA": 60.0, "gB": 20.0, "gC": 0.0}, OF_AB, 0.0),
    "town": (_town(), {"gA": 50.0, "gB": 30.0}, OF_AB, 0.0),
    "half": (_town(0.5), {"gA": 80.0, "gB": 0.0}, OF_AB, 40.0),
    "export": (_export(), {"gA": 50.0, "gB": 30.0}, [("ab (fast down)", "line")], 50.0),
    "one_circuit": (_town(ab=PAIR), {"gA": 80.0, "gB": 0.0}, [], None),
    "both_circuits": (_town(ab={**PAIR, "large_failure_method": "whole_flow"}), {"gA": 50.0, "gB": 30.0}, [("ab (fast up)", "all_circuits")], 0.0),
    "last_circuit": (_town(ab={"virtual_unitsize": 100.0, "existing": 1.0}), {"gA": 50.0, "gB": 30.0}, [("ab (fast up)", "all_circuits")], 0.0),
    "one_in_service": (_circuits(0.0, 0.5), {"gA": 0.0, "gB": 80.0}, [("ab (fast up)", "circuit")], 0.0),
    "circuit_in_a_step": (_circuits(0.3, HALF_IN_STEP_2), {"gA": (60.0, 30.0), "gB": (20.0, 50.0)}, [("ab (fast up)", "circuit")], (None, 0.0)),
    "part_of_a_circuit": (_circuits(0.3, 0.75), {"gA": 45.0, "gB": 35.0}, [], None),
    "storage_replaces": (_storage("B", 40.0, 1.0, 70.0), {"gA": 40.0, "gB": 40.0}, OF_AB, 0.0),
    "storage_fails": (_storage("C", 60.0, 0.0, large_failure_ratio=1.0), {"gA": 20.0, "gB": 40.0}, [("S (fast up)", "storage"), *OF_AB], 0.0),
    "in_a_step": (_town(more={"ab2": ("AB", {"existing": 100.0, "availability": IN_STEP_1})}), {"gA": (80.0, 50.0), "gB": (0.0, 30.0)}, OF_AB, (None, 0.0)),
    "both_ends": (_both_ends(), {"gA": (40.0, 100.0), "gB": (40.0, 30.0), "RA": 0.0, "RB": 0.0, "LA": (0.0, 20.0)},
                  [("ab at A (fast up)", "line"), ("ab at B (fast up)", "line")], 0.0),
    "generator": (_generator(), {"U": 85.0, "L": 15.0}, [("xa (fast up)", "line")], 0.0),
    "link_in_a_step": (_link_in_a_step(), {"gA": (80.0, 50.0), "gB": (0.0, 30.0)}, [("hv (fast up)", "link")], (None, 0.0)),
}


def _solve(tmp_path_factory, alt: str, model: Model, *extra, only: bool = True):
    entities, values = model.rows(*extra)
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=entities, values=values)
    return next(iter(steps.values())) if only else steps


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    return _all_cases(tmp_path_factory, "all_constraints")


@pytest.fixture(scope="module", params=["all_constraints", "violated_constraints"])
def solved_both_ways(tmp_path_factory, request):
    return _all_cases(tmp_path_factory, request.param)


def _all_cases(tmp_path_factory, method: str):
    """The cases side by side in one model: every name of case c ends with _c."""
    entities, values = [], [["solve", SOLVE, "n_1_solve_method", b64(method)]]
    for case, (model, *_expected) in CASES.items():
        named = named_apart(f"_{case}", *model.rows())
        entities += named[0]
        values += [v for v in named[1] if v not in values]
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt="split_cases", base_chain=["init"], entities=entities, values=values)
    [step] = steps.values()
    return step


def _by_step(mw) -> dict:
    return {t: v if v is None else pytest.approx(v, abs=1e-4) for t, v in zip(STEPS, mw if isinstance(mw, tuple) else (mw, mw))}


def _of_case(case: str, name: str) -> "str | None":
    """The *name* of an outage without the suffix of the *case*; None when it is of another."""
    process, _space, rest = name.partition(" ")
    start, _bar, end = process.partition("_")
    return " ".join(filter(None, (start, rest.replace(f"_{case}", "")))) if end == case or end == f"{case}__all_circuits" else None


@pytest.mark.parametrize("case", CASES)
def test_the_side_that_loses_replaces_it(solved_both_ways, case) -> None:
    solved = solved_both_ways
    _model, output, outages, lost = CASES[case]
    assert {name: _mw(solved, f"{name}_{case}") for name in output} == {name: _by_step(mw) for name, mw in output.items()}
    assert [(name, kind) for o, kind in _outages(solved) if (name := _of_case(case, o))] == outages
    report = lost_report(solved.flex_data, solved.solution, Steps(solved.flex_data, None))
    line = {"generator": "xa", "link_in_a_step": "hv"}.get(case, "ab")
    found = {t: mw for o, t, mw in report.select("outage", "time", "lost").iter_rows() if _of_case(case, o) == line}
    assert {t: found.get(t) for t in STEPS} == _by_step(lost)


def _cells(step, name: str) -> dict[str, int]:
    """``{case: how many}`` of a row family or a variable of the LP."""
    d = step.flex_data
    frame = cstr_over(build(d), name) if name.startswith("n_1") else (
        step.solution.value(name) if name in step.solution._vars else None)
    if frame is None:
        return {}
    label = "o" if "o" in frame.columns else "p_fail"
    cases = [next((c for c in CASES if _of_case(c, o)), o) for o in frame[label].cast(pl.Utf8).str.strip_suffix("|flow").to_list()]
    return {c: cases.count(c) for c in sorted(set(cases))}


def test_only_the_lines_that_could_be_too_weak_have_rows(solved) -> None:
    """Of a line on the side one row per direction and step (two steps here), and a variable per node with a provider that changes its flow.  The
    generator has three lines, two nodes.  The storage that fails is an outage of its own beside the line, and cb is behind both.  Where other reserve is counted than that of the side there is v_n_1_replaced; without a line that is all."""
    weak = {"weak_line": 2, "two_providers": 2, "strong_line": 2}
    assert _cells(solved, "n_1_injection_rating_forward") == {**weak, "generator": 6, "storage_fails": 4}
    assert _cells(solved, "n_1_injection_rating_back") == {**weak, "generator": 6, "storage_fails": 4}
    assert _cells(solved, "v_n_1_deployed") == {**weak, "generator": 4, "storage_fails": 4}
    assert _cells(solved, "v_n_1_replaced") == {**weak, "generator": 2, "storage_fails": 4, "wrong_side": 2, "one_in_service": 2, "export": 2,
                                                "both_ends": 2}


def test_a_network_that_replaces_all_is_secure(solved_both_ways) -> None:
    solved = solved_both_ways
    d, sol = solved.flex_data, solved.solution
    assert largest_overload(d, sol) is None and largest_uncovered(d, sol) is None
    _summary, _provider, violations = reserve_requirement_report(d, sol)
    assert violations.height == 0, violations


def test_the_splitting_line_is_the_worst_outage_of_the_lines_on_its_side(solved) -> None:
    """After the outage of ab line cb is full with the 30 MW that gC deploys.  No outage is checked for ab itself: cb has no ratio."""
    report = line_report(solved.flex_data, solved.solution, Steps(solved.flex_data, None))
    rows = report.filter(pl.col("connection").str.ends_with("_two_providers")).select("connection", "flow_after", "rating_after", "outage", "outage_kind")
    assert rows.drop("flow_after", "rating_after").rows() == [("cb_two_providers", "ab_two_providers (fast_two_providers up)", "line")] * 2
    assert rows["flow_after"].to_list() == rows["rating_after"].to_list() == [pytest.approx(30.0, abs=1e-4)] * 2


def test_a_loss_that_the_side_cannot_replace_is_not_secure(tmp_path_factory) -> None:
    """gB has 10 MW and gA holds reserve on the other side: f = 80, of which 10 MW are replaced and 70 are short, at 5000 each (unserved
    energy costs 10 000).  They are lost.  Without the ratio the same 80 MW are lost and nothing is required."""
    model = _plant(_ratio(_bridge()), "gB", 10.0, 60.0, 1.0).reserve("gA", "A", 1.0)
    step = _solve(tmp_path_factory, "split_short", model)
    d, sol = step.flex_data, step.solution
    assert _mw(step, "gA") == _by_step(80.0)
    assert largest_uncovered(d, sol) == (pytest.approx(70.0, abs=1e-4), "ab (fast up)")
    assert lost_report(d, sol, Steps(d, None)).filter(pl.col("outage") == "ab")["lost"].to_list() == [pytest.approx(70.0, abs=1e-4)] * 2
    summary, _provider, violations = reserve_requirement_report(d, sol)
    assert violations.height == 0 and summary["counted"].to_list() == [pytest.approx(10.0, abs=1e-4)] * 2
    without = _solve(tmp_path_factory, "split_no_ratio", _plant(_bridge(), "gB", 10.0, 60.0, 1.0))
    assert largest_uncovered(without.flex_data, without.solution) is None


def test_coarse_steps(tmp_path_factory) -> None:
    """The network balances over both hours together, 60 and 100 MW of demand are 80: as two_providers."""
    model = _three(30.0, b=0.2, demand={"B": by_index("time", {"t0001": -60.0, "t0002": -100.0})})
    step = _solve(tmp_path_factory, "split_coarse", model, ["group", "net", "new_stepduration", b64(2.0)])
    assert [_mw(step, name)["t0001"] for name in ("gA", "gB", "gC")] == [pytest.approx(mw, abs=1e-4) for mw in (50.0, 30.0, 0.0)]


def test_rolls(tmp_path_factory) -> None:
    """One step each: two_providers, and then a demand of 40 MW: d_B + d_C = 40 ≤ 20 + 30."""
    model = _three(30.0, b=0.2, demand={"B": by_index("time", {"t0001": -80.0, "t0002": -40.0})})
    steps = _solve(tmp_path_factory, "split_rolls", model, *ROLLING, only=False)
    got: dict[str, float] = {}
    for step in steps.values():
        got |= _mw(step, "gA")
    assert got == _by_step((50.0, 40.0))


def _unlisted_notes(log: str) -> list[str]:
    return [line for line in log.splitlines() if "is not in the N-1 outage list" in line]


def test_the_ratio_of_a_line_that_is_not_listed_asks_for_reserve_anywhere(tmp_path_factory, coded_log) -> None:
    """The outage list has cb only.  The requirement of ab stays that of its reserve group, which gA on the other side can hold: f = 80.  One note
    names ab; none names a line that does not split the network, or one that is on the list."""
    model = _wrong_side().add("group__connection", ["net", "cb"])
    step = _solve(tmp_path_factory, "split_unlisted", model)
    assert _mw(step, "gA") == _by_step(80.0) and _outages(step) == []
    [note] = _unlisted_notes(coded_log())
    assert "('ab')" in note


@pytest.mark.parametrize("circuits, noted", [(1.0, False), (0.5, True)], ids=["two_circuits", "one_in_service"])
def test_the_note_of_a_line_that_is_not_listed_is_about_what_splits_the_network(tmp_path_factory, coded_log, circuits, noted) -> None:
    """ab, 2 × 50 MW, is not on the list: the outage of one of two circuits splits nothing, that of the last one in service does."""
    model = _circuits(0.3, circuits).add("group__connection", ["net", "cb"])
    _solve(tmp_path_factory, f"split_unlisted_{noted}", model)
    assert len(_unlisted_notes(coded_log())) == noted


# ─── the circuits that earlier solves built, retired or kept ───────────────


def _two_solves(tmp_path_factory, alt: str, model: Model, **first):
    """The second of two solves of the same period: s1 decides the capacities without N-1, s2 dispatches with it."""
    own = {"period_timeset": by_index("period", {"p2020": "2day"}), "solve_mode": b64("single_solve"),
           "years_represented": by_index("period", {"p2020": 1.0}), "realized_periods": names(["p2020"])}
    decides = {"reduce_network_detail_method": b64("n_1"), "invest_periods": names(["p2020"]), "realized_invest_periods": names(["p2020"]), **first}
    model.entities += [["solve", s, None] for s in ("s1", "s2")]
    values = [["solve", s, k, v] for s, more in (("s1", decides), ("s2", {})) for k, v in {**own, **more}.items()]
    return _solve(tmp_path_factory, alt, model, ["model", "flexTool", "solves", names(["s1", "s2"])], *values, only=False)["s2"]


_COSTS = {"lifetime_technical": 20.0, "discount_rate": 5.0}


def test_the_last_circuit_after_an_earlier_solve_retired_the_other(tmp_path_factory) -> None:
    """2 × 100 MW, of which s1 retires 100 MW (it earns 100 000 CUR/kW for them).  In s2 ab is one circuit, and its outage splits the network: only
    gA on the other side holds reserve, so f = 0 and gB = 80."""
    away = {**_COSTS, "invest_method": "retire_total", "retire_max_total": 100.0, "net_salvage_value": 100000.0}
    model = _ratio(_bridge(ab={"large_failure_method": "equal_circuit_share", "virtual_unitsize": 100.0, "existing": 2.0, "post_outage_rating_ratio": 2.0, **away}))
    step = _two_solves(tmp_path_factory, "split_retired", _plant(model, "gB", 100.0, 60.0).reserve("gA", "A", 1.0))
    assert _mw(step, "gA") == _by_step(0.0) and _outages(step) == [("ab (fast up)", "circuit")]


def test_the_circuits_that_an_earlier_solve_built(tmp_path_factory) -> None:
    """1 × 100 MW, which s1 builds to the 240 MW of the demand.  In s2 one of 2.4 circuits fails: 240 / 2.4 = 100 MW, all that gB can hold (0.25 · 400),
    and the 140 MW left carry 240 (≤ 280).  Nothing is split."""
    built = {**_COSTS, "invest_method": "invest_total", "invest_max_total": 200.0, "invest_cost": 0.001}
    model = _ratio(_bridge(ab={"large_failure_method": "equal_circuit_share", "virtual_unitsize": 100.0, "existing": 1.0, "post_outage_rating_ratio": 2.0, **built}, demand={"B": 240.0}))
    step = _two_solves(tmp_path_factory, "split_built", _plant(model, "gB", 400.0, 60.0, 0.25), reduce_system_detail_method=b64("reserves"))
    assert _mw(step, "gA") == _by_step(240.0) and _outages(step) == []
    summary, _provider, violations = reserve_requirement_report(step.flex_data, step.solution)
    assert violations.height == 0 and summary["requirement"].to_list() == [pytest.approx(100.0, abs=1e-3)] * 2


@pytest.mark.parametrize("circuits, import_mw", [pytest.param(1.0, 30.0, marks=pytest.mark.release_only), (2.0, 60.0)], ids=["one_circuit", "two_circuits"])
def test_a_splitting_line_that_is_kept_beyond_its_lifetime(tmp_path_factory, circuits, import_mw) -> None:
    """100 MW whose lifetime ends at p2025; the solve extends it at almost no cost.  gB holds 30 MW.  One circuit: f ≤ 30.  Two: f / 2 ≤ 30, in
    both periods the same, because the line has the circuits that it had."""
    kept = {"lifetime_method": "reinvest_choice", "lifetime_technical": 5.0, "life_extension_cost": 0.01, "life_extension_years": 10.0}
    model = _ratio(_bridge(ab={"large_failure_method": "equal_circuit_share", "virtual_unitsize": 100.0 / circuits, "existing": circuits, "post_outage_rating_ratio": 2.0, **kept}))
    periods = ["p2020", "p2025"]
    step = _solve(tmp_path_factory, f"split_kept_{circuits:g}", _plant(model, "gB", 100.0, 60.0, 0.3),
                  ["solve", SOLVE, "period_timeset", by_index("period", dict.fromkeys(periods, "2day"))],
                  ["solve", SOLVE, "years_represented", by_index("period", dict.fromkeys(periods, 5.0))],
                  *(["solve", SOLVE, name, names(periods)] for name in ("invest_periods", "realized_invest_periods", "realized_periods")))
    flows = utf8(step.solution.value("v_flow")).filter(pl.col("p") == "gA").select("d", "t", "value").rows()
    assert {(d, t): v * unitsize(step, "gA") for d, t, v in flows} == {(d, t): pytest.approx(import_mw, abs=1e-4) for d in periods for t in STEPS}


# ─── a flow in both directions at once ─────────────────────────────────────


class _Circulating:
    """The *solution* with *mw* more on the connection *line* in both directions: as good a solution, because it costs nothing."""

    def __init__(self, solution, line: str, share: float) -> None:
        self._solution, self._line, self._share = solution, line, share

    def __getattr__(self, name: str):
        return getattr(self._solution, name)

    def value(self, name: str):
        frame = self._solution.value(name)
        if name not in ("v_flow", "v_flow_back"):
            return frame
        return frame.with_columns(value=pl.col("value") + pl.when(pl.col("p").cast(pl.Utf8) == self._line).then(self._share).otherwise(0.0))


def test_a_circulating_flow_is_no_loss(tmp_path_factory) -> None:
    """The bridge of ``test_a_loss_that_the_side_cannot_replace_is_not_secure``: f = 80, of which 10 MW are replaced.  With 15 MW more in each direction
    ab still brings 80 MW: 70 are lost and not covered."""
    model = _plant(_ratio(_bridge()), "gB", 10.0, 60.0, 1.0).reserve("gA", "A", 1.0)
    step = _solve(tmp_path_factory, "split_short", model)
    d, sol = step.flex_data, _Circulating(step.solution, "ab", 15.0 / unitsize(step, "ab"))
    assert largest_uncovered(d, sol) == (pytest.approx(70.0, abs=1e-4), "ab (fast up)")
    assert lost_report(d, sol, Steps(d, None)).filter(pl.col("outage") == "ab")["lost"].to_list() == [pytest.approx(70.0, abs=1e-4)] * 2


@pytest.mark.nightly_heavy
def test_in_one_region_of_a_benders_solve(tmp_path_factory) -> None:
    [step] = _benders(tmp_path_factory, "split_benders", _three(30.0, b=0.2), region_A="ABC")
    output = _mw(step, "gA")
    assert step.is_benders and list(output.values()) == pytest.approx([50.0] * 48, abs=1e-3)


def test_a_solve_without_reserves_only_reports_what_is_lost(tmp_path_factory) -> None:
    step = _solve(tmp_path_factory, "split_no_reserves", _three(30.0, b=0.2), ["solve", SOLVE, "reduce_system_detail_method", b64("reserves")])
    assert _mw(step, "gA") == _by_step(80.0)
    lost = lost_report(step.flex_data, step.solution, Steps(step.flex_data, None)).filter(pl.col("outage") == "ab")
    assert lost["lost"].to_list() == [pytest.approx(80.0, abs=1e-4)] * 2


def test_a_splitting_line_that_the_solve_builds_more_of(tmp_path_factory) -> None:
    """two_providers with 40 MW of ab, which can grow at little cost: f = 50 as with 100 MW, so 10 MW are built.  With 2.4 times the capacity after an
    outage cb takes d_C = 80 − 20 = 60 ≤ 72: f = 80.  Its rows stay: the 40 MW that ab has would clear them (1 · 40 ≤ 1.4 · 30), but it can grow."""
    built = {"existing": 40.0, "invest_method": "invest_no_limit", "invest_cost": 0.001, "lifetime_technical": 20.0, "discount_rate": 5.0}
    periods = [["solve", SOLVE, name, names(["p2020"])] for name in ("invest_periods", "realized_invest_periods")]
    step = _solve(tmp_path_factory, "split_invest", _three(30.0, b=0.2, ab=built), *periods)
    assert _mw(step, "gA") == _by_step(50.0)
    wide = _solve(tmp_path_factory, "split_invest_wide", _three(30.0, b=0.2, ab=built, post_outage_rating_ratio=2.4), *periods)
    assert _mw(wide, "gA") == _by_step(80.0) and cstr_over(build(wide.flex_data), "n_1_injection_rating_forward").height == 2
