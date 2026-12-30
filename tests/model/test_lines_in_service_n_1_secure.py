"""What "N-1 secure" means in a solve that decides on AC lines in whole units: nothing that could not be checked counts as harmless, and no factor that
matters is lost.

Hand values, CUR per hour, in the model of ``test_lines_in_service_n_1``: gA at A costs 20 CUR/MWh, gB at B 50, the load is at B, lines have 100 MW and a
reactance of 0.1 p.u.; P is the output of gA, F the cost of a unit of the line that can be retired.

**Two networks.**  A triangle A-B-C with N-1 security, load 180: P = 100, 2000 + 4000 = **6000**.  At a price of 5 for a MW above the rating P = 150 (100 MW on A-B before an outage)
with 50 MW above on each line: 3000 + 1500 + 750 = **5250**.  Beside it the triangle D-G-E with the same units and load and a new line D-E at X = 1500, built with relaxed integers to 0.3:
**4050** without N-1 security (``test_a_second_line_relaxed``).

**A lone connection.**  A-B and a line beside it that can be retired, load 90 at B, F = 1000: kept, 1800 + 1000 = **2800**; retired, A-B is the only way and may carry nothing: 4500.

**Circuits.**  A-B has two circuits of 100 MW with the reactance 0.1 together.  *Beside A-C-B of 30 MW*, load 100: with one of them retired all of P goes over A-C-B after the outage of the other: P = 30,
600 + 3500 = **4100**.  *Beside two lines of 150 MW* with a reactance of 0.4 each, load 300: the circuit that is left has 500 of 1000 MW/rad: P / 2 ≤ 100: P = 200, 4000 + 5000 =
**9000**; the loss of all of A-B, 100 MW on each of the others, would let more through.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.model import _n_1_check, _n_1_flows
from flextool.engine.model._n_1_flows import Steps, as_built
from flextool.engine.output._n_1_report import largest_overload, line_report
from tests.engine._unit_db import RunCache, b64, utf8, write_run_outputs
from tests.model._n_1_db import N_1_METHODS, dc_model, with_methods
from tests.model.test_lines_in_service import AB, AC, CB, LINE, NEW, RELAXED, RETIRABLE, _ac, _chain, _cost, _flows, _in_service, _new_line, _said
from tests.model.test_lines_in_service_n_1 import METHODS, N_1, TRIANGLE, _guarded, _listed, _lost, _report, _solve_method
from tests.model.test_n_1_results import _cells
from tests.model.test_whole_units import ENDS, _decided, _from_a, _per_hour

pytestmark = pytest.mark.solver

_RUNS = RunCache()


def _run(tmp_path_factory, model: tuple[list, list], **kwargs) -> tuple:
    return _RUNS.get(tmp_path_factory, alt="lis_n1_secure", base_chain=["init"], entities=model[0], values=model[1], **kwargs)


def _step(tmp_path_factory, model: tuple[list, list]):
    return next(iter(_run(tmp_path_factory, model)[0].values()))


# ─── a line built in part ──────────────────────────────────────────────────


def _two_networks(rounds: str, *, price: float | None = None, second: str = "dc_power_flow_n_0") -> tuple[list, list]:
    """The triangle A-B-C, and D-G-E with a new line and the method *second*."""
    ents, vals = _ac({"existing": 1.0, "reactance": 0.1}, 180.0, {"ac": AC, "cb": CB}, x=0.0, method=N_1, integer=False, extra=[*RELAXED, *_solve_method(rounds)])
    ents.append(["group", "net2", None])
    vals += [["group", "net2", "transfer_method", b64(second)], ["node", "E", "inflow", b64(-180.0)]]
    vals += [] if price is None else [["group", g, "penalty_n_1_overload", b64(price)] for g in ("net", "net2")]
    for n in "DEG":
        ents += [["node", n, None], ["group__node", ["net2", n], None]]
        vals += [["node", n, "node_type", b64("balance")], ["node", n, "penalty_up", b64(1e4)], ["node", n, "penalty_down", b64(1e4)]]
    for unit, n, cost in (("gD", "D", 20.0), ("gE", "E", 50.0)):
        ents += [["unit", unit, None], ["unit__outputNode", [unit, n], None]]
        vals += [["unit", unit, "existing", b64(400.0)], ["unit", unit, "conversion_method", b64("none")], ["unit__outputNode", [unit, n], "other_operational_cost", b64(cost)]]
    for line, a, b, values in (("de", "D", "E", LINE), ("dg", "D", "G", LINE), ("ge", "G", "E", LINE), ("new", "D", "E", _new_line(1500.0))):
        ents += [["connection", line, None], ["connection__node__node", [line, a, b], None]]
        vals += [["connection", line, k, b64(v)] for k, v in values.items()]
    return ents, vals


@METHODS
def test_a_line_built_in_part_leaves_the_other_networks_their_security(tmp_path_factory, rounds, capsys) -> None:
    step = _step(tmp_path_factory, _two_networks(rounds))
    assert _in_service(step.solution, "new") == {"p2020": pytest.approx(0.3, abs=1e-6)}
    assert _flows(step)["gA"] == pytest.approx(100.0, abs=1e-3)
    assert _per_hour(step) == pytest.approx(6000.0 + 4050.0, rel=1e-7)
    assert {p: (abs(row["flow_after"]), row["overload"]) for p, row in _report(step).items()} == dict.fromkeys(("link", "ac", "cb"), (pytest.approx(100.0, abs=1e-3), 0.0))
    said = [line for line in capsys.readouterr().out.splitlines() if "N-1 secure" in line]
    assert [": N-1 secure after" in line for line in said] == ([True] if rounds == "violated_constraints" else [])


def test_the_overload_of_the_other_network_is_in_the_results(tmp_path_factory, coded_log) -> None:
    ents, vals = _two_networks("all_constraints", price=5.0)
    steps, work, scenario = _run(tmp_path_factory, (ents, vals), results=True)
    [step] = steps.values()
    assert _per_hour(step) == pytest.approx(5250.0 + 4050.0, rel=1e-7)
    assert largest_overload(step.flex_data, step.solution)[0] == pytest.approx(50.0, abs=1e-3)
    folder = write_run_outputs(steps, work, scenario, tmp_path_factory.mktemp("lis_n1_secure_out"))
    assert {p: list(v.values()) for (p, what), v in _cells(folder, "n_1_loading_dt_e").items() if what == "overload"} == dict.fromkeys(("link", "ac", "cb"), [pytest.approx(50.0, abs=1e-3)] * 2)
    [said] = _said(coded_log(), "W-0411")
    assert "is not N-1 secure: 3 lines" in said and "not checked" not in said


def test_a_network_that_is_not_checked_is_not_secure(tmp_path_factory, coded_log) -> None:
    """D-G-E has N-1 security too, and a line built in part: the results have no loading of its lines, but what the solve paid for them, and the warning says it."""
    steps, work, scenario = _run(tmp_path_factory, _two_networks("all_constraints", price=5.0, second=N_1), results=True)
    [step] = steps.values()
    assert 0.01 < _in_service(step.solution, "new")["p2020"] < 0.99
    paid = sum(utf8(step.solution.value(f"vq_n_1_overload_{side}"))["value"].sum() for side in ("forward", "back"))
    report = line_report(step.flex_data, step.solution, Steps(step.flex_data, None))
    of = {name: report.filter(pl.col("connection").is_in(lines)) for name, lines in (("first", ["link", "ac", "cb"]), ("second", ["de", "dg", "ge", "new"]))}
    assert (of["first"].height, of["second"].height) == (6, 8)
    assert of["first"]["overload"].to_list() == [pytest.approx(50.0, abs=1e-3)] * 6
    assert of["second"].select("flow_after", "rating_after", "outage", "overload", "overload_outage").null_count().row(0) == (8,) * 5
    assert report["priced"].sum() == pytest.approx(paid, rel=1e-6) and of["second"]["priced"].sum() > 1.0
    folder = write_run_outputs(steps, work, scenario, tmp_path_factory.mktemp("lis_n1_part_out"))
    [said] = _said(coded_log(), "W-0411")
    assert "3 lines" in said and "4 lines not checked in 2 steps" in said
    by_period = _cells(folder, "n_1_loading_d_e")
    assert [by_period["de", what]["p2020"] for what in ("loading_max", "overload_hours")] == [None, None]
    assert by_period["ac", "overload_hours"]["p2020"] > 0.0


def test_only_networks_that_are_not_checked(tmp_path_factory, coded_log) -> None:
    """Without any overload in the network that is checked the solve is still not said to be secure."""
    steps, work, scenario = _run(tmp_path_factory, _two_networks("all_constraints", second=N_1), results=True)
    write_run_outputs(steps, work, scenario, tmp_path_factory.mktemp("lis_n1_only_out"))
    [said] = _said(coded_log(), "W-0411")
    assert "is not known to be N-1 secure: 4 lines not checked in 2 steps" in said


# ─── a retirement that leaves a lone connection ────────────────────────────


@with_methods("protected", {"+".join(lines): (lines,) for lines in (("bd",), ("bd", "ab"), ("bd", "link"), ("ab",), ("link",))})
def test_a_lone_connection_carries_nothing_whatever_is_protected(tmp_path_factory, protected, rounds) -> None:
    """The line that can be retired, the one that would be left, or only a third line to D, where nothing is, is protected."""
    model = _ac(RETIRABLE, 90.0, {"ab": AB, "bd": ("B", "D", LINE)}, x=1000.0, method=N_1, extra=_solve_method(rounds))
    step = _step(tmp_path_factory, _guarded(model, *protected))
    assert _decided(step, "v_divest_p") == {"p2020": 0.0}
    assert _per_hour(step) + 1000.0 == pytest.approx(2800.0, rel=1e-7)
    assert "ab" not in _lost(step)


@with_methods("protected", {"bd": (("bd",),), "ab2": (("ab2",),)}, both=0)
def test_a_link_that_is_left_alone_carries_nothing(tmp_path_factory, protected, rounds) -> None:
    """In the place of A-B a DC link, which is an outage: F = 1000: 2800."""
    lines = {"dc": ("A", "B", {"existing": 100.0, "is_DC": "yes"}), "bd": ("B", "D", LINE), "ab2": ("B", "D", LINE)}
    model = _listed(_ac(RETIRABLE, 90.0, lines, x=1000.0, method=N_1, extra=_solve_method(rounds)), "link", "dc", "bd", "ab2")
    step = _step(tmp_path_factory, _guarded(model, *protected))
    assert _decided(step, "v_divest_p") == {"p2020": 0.0}
    assert _per_hour(step) + 1000.0 == pytest.approx(2800.0, rel=1e-7)


# ─── reactances of very different size ─────────────────────────────────────

#: Both extremes with a new line and with one that goes, each method with both extremes.
_ON_A_PULL_REQUEST = {(1e-5, 0.1, "new", "all_constraints"), (1e-5, 0.1, "retired", "violated_constraints"), (0.1, 1e-5, "new", "violated_constraints"),
                      (0.1, 1e-5, "retired", "all_constraints")}


@pytest.mark.parametrize("x, others, line, rounds", [
    pytest.param(x, others, line, rounds, id=f"{x}-{others}-{name}-{rounds}", marks=() if (x, others, name, rounds) in _ON_A_PULL_REQUEST else pytest.mark.release_only)
    for x, others in ((1e-5, 0.1), (2e-5, 0.4), (1e-4, 2.0), (0.1, 1e-5), (100.0, 0.1), (0.1, 2.0)) for name, line in (("new", NEW), ("retired", RETIRABLE)) for rounds in N_1_METHODS])
def test_small_factors_count(tmp_path_factory, x, others, line, rounds) -> None:
    """A line beside the triangle that is too dear (F = 90 000): without it 6000, whatever its reactance *x* is and that of the *others*."""
    lines = {name: (a, b, {**LINE, "reactance": others}) for name, (a, b, _values) in TRIANGLE.items()}
    step = _step(tmp_path_factory, _ac({**line, "reactance": x}, 180.0, lines, x=90000.0, method=N_1, extra=_solve_method(rounds)))
    assert _in_service(step.solution) == {"p2020": 0.0}
    assert _per_hour(step) + (90000.0 if line is RETIRABLE else 0.0) == pytest.approx(6000.0, rel=1e-6)
    assert largest_overload(step.flex_data, step.solution) is None


@pytest.mark.parametrize("x, others", [(1e-5, 0.1), (0.1, 1e-5), (1e-7, 0.1)])
def test_the_flows_before_an_outage_keep_small_reactances(tmp_path_factory, x, others) -> None:
    """Without N-1 security: A-B at 100 MW and 2/3 of P: 4500; the rows of the flows have the susceptance itself, which is large."""
    lines = {name: (a, b, {**LINE, "reactance": others}) for name, (a, b, _values) in TRIANGLE.items()}
    step = _step(tmp_path_factory, _ac({**RETIRABLE, "reactance": x}, 180.0, lines, x=90000.0))
    assert _per_hour(step) + 90000.0 == pytest.approx(4500.0, rel=1e-6)


@pytest.mark.parametrize("ab", [1000.0, 0.2], ids=["large_unit", "small_units"])
def test_a_small_share_of_a_large_flow_counts(tmp_path_factory, ab) -> None:
    """Load 1000 over A-B of 1000 MW, in units of *ab* MW, and two lines beside it: E of 1000 MW with the same reactance and S with 0.04 % of their susceptance and a rating of 0.2 MW.
    After the outage of A-B, the only one, S has 0.0004 / 1.0004 of P: P = 500.2, however small the share of the flow of one unit is."""
    lines = {"ab": ("A", "B", {"existing": 1000.0 / ab, "virtual_unitsize": ab, "reactance": 0.01}), "e": ("A", "B", {"existing": 1000.0, "reactance": 0.01}),
             "s": ("A", "B", {"existing": 0.2, "reactance": 25.0})}
    whole = [["group", "net", "penalty_n_1_overload", b64(1e6)]]
    ents, vals = _listed(dc_model(lines, 1000.0, method=N_1, extra=whole), "ab")
    vals = [[*v[:3], b64(2000.0)] if v[2] == "existing" and v[1] in ("gA", "gB") else v for v in vals]
    step = _step(tmp_path_factory, (ents, vals))
    assert _flows(step)["gA"] == pytest.approx(0.2 * 1.0004 / 0.0004, rel=1e-6)
    assert largest_overload(step.flex_data, step.solution) is None


# ─── a line whose life has ended ───────────────────────────────────────────


@with_methods("given", {"existed": ({"existing": 1.0},), "never_existed": ({},)}, both=0)
def test_a_line_that_can_be_built_again_is_new_after_its_end(tmp_path_factory, given, rounds) -> None:
    """The line beside A-B ends with p2020 and can be built again, at a price that is too high; load 90.  In p2025 nothing of it is there, so A-B may carry the load, as with a line that
    never existed: 1800 in each period."""
    link = {**ENDS, "invest_method": "invest_no_limit", "reactance": 0.1, **given}
    step = _step(tmp_path_factory, _ac(link, 0.0, {"ab": AB}, x=50000.0, loads={"p2020": 90.0, "p2025": 90.0}, method=N_1, extra=_solve_method(rounds)))
    assert _from_a(step) == {d: pytest.approx(90.0, abs=1e-4) for d in ("p2020", "p2025")}
    assert 2.0 * _per_hour(step, 2) == pytest.approx(3600.0, rel=1e-7)


# ─── circuits of a line that can be retired ────────────────────────────────


@METHODS
def test_the_last_circuit_that_a_retirement_leaves(tmp_path_factory, rounds) -> None:
    """F = 500: one circuit goes, and the investment solve finds what the dispatch after it finds."""
    small = {"existing": 30.0, "reactance": 0.1}
    ents, vals = _chain({**RETIRABLE, "existing": 2.0}, 100.0, {"ac": ("A", "C", small), "cb": ("C", "B", small)}, method=N_1, x=500.0)
    vals = [v for v in vals if v[2] != "reduce_network_detail_method"] + [["solve", s, "n_1_solve_method", b64(rounds)] for s in ("inv", "disp")]
    steps = _run(tmp_path_factory, (ents, vals))[0]
    assert _decided(steps["inv"], "v_divest_p") == {"p2020": 1.0}
    for step in steps.values():
        assert _flows(step)["gA"] == pytest.approx(30.0, abs=1e-3) and _cost(step) == pytest.approx(4100.0, rel=1e-6)
        assert largest_overload(step.flex_data, step.solution) is None


@pytest.mark.parametrize("rounds", [pytest.param("all_constraints", marks=pytest.mark.release_only), "violated_constraints"])
def test_the_circuit_that_is_left_when_none_is_retired(tmp_path_factory, rounds) -> None:
    beside = {"existing": 150.0, "reactance": 0.4}
    ents, vals = _chain({**RETIRABLE, "existing": 2.0}, 300.0, {"e1": ("A", "B", beside), "e2": ("A", "B", beside)}, method=N_1, x=1.0)
    vals = [v for v in vals if v[2] != "reduce_network_detail_method"] + [["solve", s, "n_1_solve_method", b64(rounds)] for s in ("inv", "disp")]
    steps = _run(tmp_path_factory, (ents, vals))[0]
    assert _decided(steps["inv"], "v_divest_p") == {"p2020": 0.0}
    for step in steps.values():
        assert _flows(step)["gA"] == pytest.approx(200.0, abs=1e-3) and _cost(step) == pytest.approx(9000.0, rel=1e-6)


# ─── what is missing is not harmless ───────────────────────────────────────


def _second_line(tmp_path_factory):
    """The triangle with a line beside it, built (X = 100), solved in rounds: P = 150."""
    return _step(tmp_path_factory, _ac(NEW, 180.0, TRIANGLE, x=100.0, method=N_1, extra=_solve_method("violated_constraints")))


def test_a_pair_without_factors_stops_the_check(tmp_path_factory, monkeypatch) -> None:
    """The network that was built has no factor of the outage of A-B on the new line: the check, with no row of the model, may not take it for harmless."""
    step = _second_line(tmp_path_factory)
    check, nothing = _n_1_check.N1Check(step.flex_data), _n_1_check.Chosen()
    assert check.of(step.flex_data, step.solution, nothing).violated == 0

    def without(d, solution, _plan):
        built = as_built(d, solution)
        built.n_1_pair = built.n_1_pair.filter(~((pl.col("p") == "link") & (pl.col("o") == "ab")))
        return built

    monkeypatch.setattr(_n_1_check, "as_built", without)
    with pytest.raises(ValueError, match="nothing is known about the flow of link after the outage of ab"):
        check.of(step.flex_data, step.solution, nothing)


def test_an_outage_without_a_flow_stops_the_report(tmp_path_factory) -> None:
    step = _second_line(tmp_path_factory)
    built = as_built(step.flex_data, step.solution)
    built.n_1_outage_arc = built.n_1_outage_arc.filter(pl.col("o") != "ab")
    with pytest.raises(ValueError, match="no flow of what fails in ab"):
        largest_overload(built, step.solution)


def test_lines_that_are_not_checked_are_no_statement_of_security(tmp_path_factory, monkeypatch, capsys) -> None:
    """If a solve in rounds ends with a line in part (the last has whole numbers, so it does not come to that), the console does not say that it is secure."""
    monkeypatch.setattr(_n_1_flows, "IN_PART", -1.0)         # 0 and 1 are between -1 and 2: every line is one built in part
    monkeypatch.setitem(globals(), "_RUNS", RunCache())      # a run of a patched engine is not kept
    _second_line(tmp_path_factory)
    said = capsys.readouterr().out
    assert "not known to be N-1 secure after " in said and "not checked: ab, ac, cb, link" in said
