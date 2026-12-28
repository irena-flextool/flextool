"""N-1 security of the DC power flow: line outages (``engine/model/_n_1_security.py``).

Hand values, per hour.  Equal reactances 0.1 p.u. at base 100 give a susceptance of 1000.  gA at A costs 20 CUR/MWh, gB at B 50;
P = the output of gA, all of it goes from A to B.

**Triangle** A, B, C, lines ab, ac, cb of 100 MW, demand 180 MW at B.  ab carries 2/3 P, ac and cb 1/3 P.

* N-0: 2/3 P ≤ 100: P = 150, gB = 30.
* N-1: with ab out, ac and cb carry P; with ac or cb out, ab does: P ≤ 100 r (r = ``post_outage_rating_ratio``).  r = 1: P = 100,
  gB = 80.  r = 1.2: P = 120 (2/3 P = 80 ≤ 100), gB = 60.
* r = 1 on all lines, only ab protected: its outages ac and cb, P ≤ 100.  Only the outage ab, all lines protected: ac and cb
  carry P: P ≤ 100.  Only ac protected and only the outage cb: with cb out ac carries nothing: P = 150.
* without gB and without shed load P = 150 at a demand of 150: with ab out ac and cb are at 150, 50 MW over; with ac or cb out ab is.
  Overload 50 MW on each of the 3 lines, 150 · 5000 CUR.

**Double line** A-B: D of 2 circuits of 100 MW (susceptance 1000) beside E (100 MW, reactance 0.2: 500), demand 300 at B.  D carries
2/3 P, E 1/3 P.  N-0: P = 300.  One circuit of D out: the other and E have equal reactances and carry P/2 each, on 100 MW: P = 200.
E out: D carries P on 200 MW.  So N-1: P = 200, gB = 100.  Both circuits of D together: E carries P: P = 100, gB = 200.

**Investment**: the triangle, demand 150 at B, gA only.  N-0: ab 100, ac and cb 50, no investment.  N-1: each line must carry 150 when
another fails: 50 MW more on each of the three lines.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._unit_db import FLEXTOOL_ROOT, RunCache, b64, build, cstr_over, unitsize, utf8

pytestmark = pytest.mark.solver

_RUNS = RunCache()
SOLVE = "y2020_2day_dispatch"
STEPS = ("t0001", "t0002")


def _map(index: str, values: dict) -> list:
    return b64({"index_type": "str", "index_name": index, "data": [[k, v] for k, v in values.items()]}, "map")


def _names(values: list[str]) -> list:
    return b64({"value_type": "str", "data": values}, "array")


def _model(lines: dict[str, tuple[str, str, dict]], demand: float, *, method: str = "dc_power_flow_n_1",
           units: dict[str, float] | None = None, extra=(), entities=()) -> tuple[list, list]:
    """*lines*: ``{name: (first node, second node, {parameter: value})}``; *units*: ``{gA or gB: CUR/MWh}``."""
    nodes = sorted({n for a, b, _v in lines.values() for n in (a, b)})
    ents: list = [["group", "net", None]]
    vals: list = [["group", "net", "transfer_method", b64(method)], ["node", "B", "inflow", b64(-demand)],
                  ["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 2.0]]}, "map")]]
    for n in nodes:
        ents += [["node", n, None], ["group__node", ["net", n], None]]
        vals += [["node", n, "node_type", b64("balance")], ["node", n, "penalty_up", b64(10000.0)],
                 ["node", n, "penalty_down", b64(10000.0)]]
    for line, (a, b, values) in lines.items():
        ents += [["connection", line, None], ["connection__node__node", [line, a, b], None]]
        vals += [["connection", line, name, value if isinstance(value, list) else b64(value)]
                 for name, value in values.items()]
    for unit, cost in (units or {"gA": 20.0, "gB": 50.0}).items():
        node = unit[1]
        ents += [["unit", unit, None], ["unit__outputNode", [unit, node], None]]
        vals += [["unit", unit, "existing", b64(400.0)], ["unit", unit, "conversion_method", b64("none")],
                 ["unit__outputNode", [unit, node], "other_operational_cost", b64(cost)]]
    return ents + list(entities), vals + list(extra)


def _triangle(demand: float = 180.0, *, ratio=None, **kwargs) -> tuple[list, list]:
    values = {"existing": 100.0, "reactance": 0.1} | ({} if ratio is None else {"post_outage_rating_ratio": ratio})
    return _model({"ab": ("A", "B", values), "ac": ("A", "C", values), "cb": ("C", "B", values)}, demand, **kwargs)


def _double(*, together: bool = False, **kwargs) -> tuple[list, list]:
    d = {"existing": 2.0, "virtual_unitsize": 100.0, "reactance": 0.1} | ({"circuits_fail_together": "yes"} if together else {})
    return _model({"D": ("A", "B", d), "E": ("A", "B", {"existing": 100.0, "reactance": 0.2})}, 300.0, **kwargs)


def _group(name: str, *connections: str, **values) -> tuple[list, list]:
    return ([["group", name, None]] + [["group__connection", [name, c], None] for c in connections],
            [["group", name, k, b64(v)] for k, v in values.items()])


def _solve(tmp_path_factory, alt: str, model: tuple[list, list], *, only: bool = True, chain=("init",)):
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, base_chain=list(chain), entities=model[0], values=model[1])
    return next(iter(steps.values())) if only else steps


def _mw(step, unit: str) -> dict[str, float]:
    size = unitsize(step, unit)
    rows = utf8(step.solution.value("v_flow")).filter(pl.col("p") == unit)
    return {t: v * size for t, v in rows.select("t", "value").iter_rows()}


def _assert_mw(step, **expected: float) -> None:
    for unit, mw in expected.items():
        assert _mw(step, unit) == {t: pytest.approx(mw, abs=1e-5) for t in STEPS}, unit


def _overload(step) -> dict[tuple[str, str], float]:
    """``{(line, step): MW}`` of the overloads above 0, both directions."""
    frames = [utf8(step.solution.value(f"vq_n_1_overload_{side}")) for side in ("forward", "back")]
    return {(p, t): v for p, t, v in pl.concat(frames).select("p", "t", "value").iter_rows() if v > 1e-6}


# ─── the triangle ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("method, ratio, expected", [
    ("dc_power_flow_n_0", None, {"gA": 150.0, "gB": 30.0}),
    ("dc_power_flow_n_1", None, {"gA": 100.0, "gB": 80.0}),
    ("dc_power_flow_n_1", 1.2, {"gA": 120.0, "gB": 60.0}),
], ids=["n_0", "n_1", "n_1_ratio"])
def test_triangle(tmp_path_factory, method, ratio, expected) -> None:
    step = _solve(tmp_path_factory, "n1_tri", _triangle(method=method, ratio=ratio))
    _assert_mw(step, **expected)
    if method == "dc_power_flow_n_1":
        assert _overload(step) == {}


@pytest.mark.parametrize("ratio", [
    _map("period", {"p2020": 1.2}),
    _map("time", dict.fromkeys(STEPS, 1.2)),
], ids=["period", "time"])
def test_the_rating_ratio_has_one_effect_in_every_shape(tmp_path_factory, ratio) -> None:
    _assert_mw(_solve(tmp_path_factory, "n1_shape", _triangle(ratio=ratio)), gA=120.0, gB=60.0)


def test_the_rating_ratio_of_each_step(tmp_path_factory) -> None:
    step = _solve(tmp_path_factory, "n1_steps", _triangle(ratio=_map("time", {"t0001": 1.0, "t0002": 1.2})))
    assert _mw(step, "gA") == {"t0001": pytest.approx(100.0, abs=1e-5), "t0002": pytest.approx(120.0, abs=1e-5)}


def test_listed_outages_and_protected_lines(tmp_path_factory) -> None:
    """The members of the N-1 group are the outages; the lines of a flagged group are the protected ones."""
    def run(alt: str, outages: tuple[str, ...], protected: tuple[str, ...]) -> float:
        ents, vals = _group("guard", *protected, n_1_monitored_lines="yes") if protected else ([], [])
        ents = ents + [["group__connection", ["net", c], None] for c in outages]
        step = _solve(tmp_path_factory, alt, _triangle(entities=ents, extra=vals))
        return _mw(step, "gA")["t0001"]

    assert run("n1_guard_ab", (), ("ab",)) == pytest.approx(100.0, abs=1e-5)
    assert run("n1_out_ab", ("ab",), ()) == pytest.approx(100.0, abs=1e-5)
    assert run("n1_out_cb_guard_ac", ("cb",), ("ac",)) == pytest.approx(150.0, abs=1e-5)


def test_an_overload_is_priced_and_shown(tmp_path_factory) -> None:
    """gA only, demand 150: shedding load costs 10 000 CUR/MWh and saves at most 3 · 5000 of overload per MW, so with a penalty
    of 1000 the load is served and each line is 50 MW over after an outage.  The objective is higher than that of N-0 by the
    price of the overload: (150 · 20 + 150 · 1000) / (150 · 20) = 51 times."""
    alone = {"gA": 20.0}
    secure = _solve(tmp_path_factory, "n1_over", _triangle(150.0, units=alone, extra=[
        ["group", "net", "penalty_n_1_overload", b64(1000.0)]]))
    _assert_mw(secure, gA=150.0)
    assert _overload(secure) == {(line, t): pytest.approx(50.0, abs=1e-5) for line in ("ab", "ac", "cb") for t in STEPS}
    n_0 = _solve(tmp_path_factory, "n1_over_0", _triangle(150.0, units=alone, method="dc_power_flow_n_0"))
    assert secure.solution.obj / n_0.solution.obj == pytest.approx(51.0, rel=1e-6)


def test_a_solve_can_leave_n_1_out(tmp_path_factory) -> None:
    step = _solve(tmp_path_factory, "n1_left_out", _triangle(extra=[
        ["solve", SOLVE, "reduce_network_detail_method", b64("n_1")]]))
    _assert_mw(step, gA=150.0, gB=30.0)
    pb = build(step.flex_data)
    assert cstr_over(pb, "dc_flow_eq") is not None and cstr_over(pb, "n_1_rating_forward") is None


def test_rolls_and_a_single_solve_agree(tmp_path_factory) -> None:
    """Two rolls of one step each give the outputs of the single solve, with the ratio of each step."""
    rolling = [["solve", SOLVE, "solve_mode", b64("rolling_window")], ["solve", SOLVE, "rolling_solve_jump", b64(1.0)],
               ["solve", SOLVE, "rolling_solve_horizon", b64(1.0)], ["solve", SOLVE, "rolling_duration", b64(-1.0)]]
    ratio = _map("time", {"t0001": 1.0, "t0002": 1.2})
    steps = _solve(tmp_path_factory, "n1_rolls", _triangle(ratio=ratio, extra=rolling), only=False)
    got: dict[str, float] = {}
    for step in steps.values():
        got |= _mw(step, "gA")
    assert len(steps) == 2 and got == {"t0001": pytest.approx(100.0, abs=1e-5), "t0002": pytest.approx(120.0, abs=1e-5)}


def test_every_forecast_branch_is_secure(tmp_path_factory) -> None:
    """Two periods with forecast branches (fixture ``stoch_two_period``); a ratio of 1.2 in p2035 and 1 in p2040: every branch of a
    period has the ratio of its period, so gA gives 120 and 100 MW in all of them."""
    ents, vals = _triangle(ratio=_map("period", {"p2035": 1.2, "p2040": 1.0}))
    vals = [v for v in vals if v[0] != "timeset"]
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt="n1_stoch", base_chain=["init", "base", "stoch"], entities=ents,
                                  values=vals, fixture_json=FLEXTOOL_ROOT / "tests" / "fixtures" / "stoch_two_period.json")
    [step] = steps.values()
    size = unitsize(step, "gA")
    rows = utf8(step.solution.value("v_flow")).filter(pl.col("p") == "gA").select("d", pl.col("value") * size)
    by_period = {d: sorted({round(v, 4) for v in g["value"].to_list()}) for (d,), g in rows.group_by("d")}
    assert len(by_period) > 2, by_period
    assert by_period == {d: [120.0 if d.startswith("p2035") else 100.0] for d in by_period}


def test_a_coarse_network_has_one_row_per_coarse_step(tmp_path_factory) -> None:
    """All nodes balance over both hours together, so every flow is constant over them.  The rating is that of the two hours'
    mean, as the capacity is: the ratios 1 and 1.4 give 1.2, gA = 120.
    """
    ratio = _map("time", {"t0001": 1.0, "t0002": 1.4})
    step = _solve(tmp_path_factory, "n1_coarse", _triangle(ratio=ratio, extra=[["group", "net", "new_stepduration", b64(2.0)]]))
    assert _mw(step, "gA") == {"t0001": pytest.approx(120.0, abs=1e-5)}    # one column, at the first hour
    pb = build(step.flex_data)
    assert cstr_over(pb, "n_1_rating_forward") is None
    rows = cstr_over(pb, "n_1_rating_forward_coarse")
    assert rows.height == 6 and set(rows["b_first"].to_list()) == {"t0001"}


@pytest.mark.parametrize("hours, expected", [((0.5, 1.0), 100.0), ((0.0, 1.0), 75.0)], ids=["half", "one_hour_out"])
def test_the_rating_of_a_coarse_line_is_its_average_in_every_row(tmp_path_factory, hours, expected) -> None:
    """Demand 100 at B.  A, B and C balance over both hours together, D every hour: ab, ac and cb are coarse, ad and db are not.  The
    availability of ab averages 0.75 or 0.5, so its flow (the same in both hours) and its rating are at most 75 or 50 MW.

    ab carries P/2, each way round (500) P/4.  With ac, cb, ad or db out ab carries 1000/1500 = 2/3 P; with ab out each way round P/2.
    So 2/3 P ≤ 75 lets P = 100 through, and 2/3 P ≤ 50 gives P = 75.  The rating of each hour alone (50 and 100, or 0 and 100) would
    give 75 and 0: a coarse line's flow is its average, so it cannot keep to the lowest hour."""
    line = {"existing": 100.0, "reactance": 0.1}
    lines = {"ab": ("A", "B", {**line, "availability": _map("time", dict(zip(STEPS, hours)))}),
             "ac": ("A", "C", line), "cb": ("C", "B", line), "ad": ("A", "D", line), "db": ("D", "B", line)}
    step = _solve(tmp_path_factory, "n1_mixed", _model(
        lines, 100.0, extra=[["group", "coarse", "new_stepduration", b64(2.0)]],
        entities=[["group", "coarse", None]] + [["group__node", ["coarse", n], None] for n in "ABC"]))
    assert _mw(step, "gA") == {"t0001": pytest.approx(expected, abs=1e-4)}
    assert _overload(step) == {}


# ─── circuits ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("alt, kwargs, expected", [
    ("n1_dbl_0", {"method": "dc_power_flow_n_0"}, {"gA": 300.0, "gB": 0.0}),
    ("n1_dbl", {}, {"gA": 200.0, "gB": 100.0}),
    ("n1_dbl_both", {"together": True}, {"gA": 100.0, "gB": 200.0}),
], ids=["n_0", "one_circuit", "circuits_fail_together"])
def test_double_line(tmp_path_factory, alt, kwargs, expected) -> None:
    _assert_mw(_solve(tmp_path_factory, alt, _double(**kwargs)), **expected)


_TWO_PERIODS = ("p2020", "p2025")
#: A lifetime of 5 years ends at p2025.
_ENDS = {"lifetime_method": "reinvest_choice", "lifetime_technical": 5.0}


def _two_periods(*solves: str) -> list:
    out = []
    for solve in solves:
        out += [["solve", solve, "period_timeset", _map("period", dict.fromkeys(_TWO_PERIODS, "2day"))],
                ["solve", solve, "years_represented", _map("period", dict.fromkeys(_TWO_PERIODS, 5.0))]]
    return out


def _by_period(step, unit: str) -> dict[str, float]:
    size = unitsize(step, unit)
    rows = utf8(step.solution.value("v_flow")).filter((pl.col("p") == unit) & (pl.col("t") == "t0001"))
    return {d: v * size for d, v in rows.select("d", "value").iter_rows()}


def test_the_circuits_of_a_line_that_is_kept_beyond_its_lifetime(tmp_path_factory) -> None:
    """The lifetime of the line ends at p2025 and the solve extends it (almost no cost).  Its circuits are those of ``existing`` in
    both periods.  Alone (2 × 50 MW, demand 80) one circuit must do: 50.  As D beside E (above): 200."""
    extended = {**_ENDS, "life_extension_cost": 0.01, "life_extension_years": 10.0}
    invest = [["solve", SOLVE, name, _names(list(_TWO_PERIODS))]
              for name in ("invest_periods", "realized_invest_periods", "realized_periods")]
    alone = {"ab": ("A", "B", {"existing": 2.0, "virtual_unitsize": 50.0, "reactance": 0.1, **extended})}
    step = _solve(tmp_path_factory, "n1_ext_alone", _model(alone, 80.0, extra=_two_periods(SOLVE) + invest))
    assert _by_period(step, "gA") == {d: pytest.approx(50.0, abs=1e-4) for d in _TWO_PERIODS}
    beside = {"D": ("A", "B", {"existing": 2.0, "virtual_unitsize": 100.0, "reactance": 0.1, **extended}),
              "E": ("A", "B", {"existing": 100.0, "reactance": 0.2})}
    step = _solve(tmp_path_factory, "n1_ext_beside", _model(beside, 300.0, extra=_two_periods(SOLVE) + invest))
    assert _by_period(step, "gA") == {d: pytest.approx(200.0, abs=1e-4) for d in _TWO_PERIODS}


@pytest.mark.parametrize("existing", [2.0, _map("period", {"p2020": 2.0, "p2025": 0.0})], ids=["constant", "period_map"])
def test_the_circuits_of_a_line_that_an_earlier_solve_rebuilt(tmp_path_factory, existing) -> None:
    """s1 (without N-1) builds the 2 × 50 MW of ab again where they are gone in p2025: at 1 CUR/kW the line is worth it for a demand of
    100.  s2 dispatches with N-1: one circuit must do in both periods, 50 MW each.  With a period map ``existing`` is 0 in p2025: the
    circuits are those of the last period that has any."""
    line = {"existing": existing, "virtual_unitsize": 50.0, "reactance": 0.1, "invest_method": "invest_no_limit",
            "invest_cost": 1.0, "lifetime_technical": 5.0, "lifetime_method": "reinvest_choice"}
    extra = [["model", "flexTool", "solves", _names(["s1", "s2"])], ["solve", "s1", "reduce_network_detail_method", b64("n_1")],
             ["solve", "s1", "invest_periods", _names(list(_TWO_PERIODS))],
             ["solve", "s1", "realized_invest_periods", _names(list(_TWO_PERIODS))],
             ["solve", "s2", "realized_periods", _names(list(_TWO_PERIODS))]]
    extra += [["solve", s, "solve_mode", b64("single_solve")] for s in ("s1", "s2")] + _two_periods("s1", "s2")
    steps = _solve(tmp_path_factory, "n1_rebuilt", _model({"ab": ("A", "B", line)}, 100.0, extra=extra, entities=[
        ["solve", "s1", None], ["solve", "s2", None]]), only=False)
    assert _by_period(steps["s2"], "gA") == {d: pytest.approx(50.0, abs=1e-3) for d in _TWO_PERIODS}


def test_a_line_that_is_the_only_path_is_not_checked(tmp_path_factory, coded_log) -> None:
    """One line A-B of 100 MW, demand 80 at B: its outage splits the network, no row, one note that names it.  As two circuits of
    50 MW the outage of one leaves 50 MW: gA = 50, gB = 30."""
    single = {"ab": ("A", "B", {"existing": 100.0, "reactance": 0.1})}
    _assert_mw(_solve(tmp_path_factory, "n1_radial", _model(single, 80.0)), gA=80.0, gB=0.0)
    notes = [line for line in coded_log().splitlines() if "outage splits the DC power-flow network" in line]
    assert len(notes) == 1 and "ab" in notes[0], notes
    circuits = {"ab": ("A", "B", {"existing": 2.0, "virtual_unitsize": 50.0, "reactance": 0.1})}
    _assert_mw(_solve(tmp_path_factory, "n1_radial_2", _model(circuits, 80.0)), gA=50.0, gB=30.0)


# ─── an is_DC link inside the network ──────────────────────────────────────


def test_the_outage_of_a_link_moves_its_power_to_the_lines(tmp_path_factory) -> None:
    """One line ab of 100 MW and a link A-B of 60 MW (``is_DC``, lossless).  N-0: P = 160, the whole demand.  Outage list: the link.
    ab must then carry all of P: P = 100.  With two poles of 30 MW one pole fails: P − 30 ≤ 100, P = 130."""
    def run(alt: str, link: dict, outages=("link",)):
        lines = {"ab": ("A", "B", {"existing": 100.0, "reactance": 0.1}), "link": ("A", "B", {"is_DC": "yes", **link})}
        return _solve(tmp_path_factory, alt, _model(lines, 160.0, entities=[
            ["group__connection", ["net", c], None] for c in outages]))

    _assert_mw(run("n1_link", {"existing": 60.0}), gA=100.0, gB=60.0)
    _assert_mw(run("n1_poles", {"existing": 2.0, "virtual_unitsize": 30.0}), gA=130.0, gB=30.0)


def test_all_poles_of_a_link_can_fail_together(tmp_path_factory) -> None:
    """ab of 100 MW beside a link of 2 poles of 30 MW, demand 160.  One pole out: P − 30 ≤ 100, P = 130.  Both: ab carries all: 100."""
    link = {"is_DC": "yes", "existing": 2.0, "virtual_unitsize": 30.0}
    for together, expected in (("no", 130.0), ("yes", 100.0)):
        lines = {"ab": ("A", "B", {"existing": 100.0, "reactance": 0.1}),
                 "link": ("A", "B", {**link, "circuits_fail_together": together})}
        step = _solve(tmp_path_factory, f"n1_bipole_{together}", _model(
            lines, 160.0, entities=[["group__connection", ["net", "link"], None]]))
        _assert_mw(step, gA=expected, gB=160.0 - expected)


# ─── lines out of service ──────────────────────────────────────────────────


@pytest.mark.parametrize("method, first, second", [("dc_power_flow_n_0", 180.0, 180.0), ("dc_power_flow_n_1", 100.0, 500.0 / 3.0)],
                         ids=["n_0", "n_1"])
def test_a_line_out_for_maintenance_is_not_in_the_network(tmp_path_factory, method, first, second) -> None:
    """The triangle with two lines A-C and two C-B, demand 180; ab has ``availability`` 0 in the first hour.

    First hour: all of P goes A-C-B on two lines each: 180 in N-0, and P ≤ 100 with one of the four out.  Second hour: ab (1000)
    beside 2000 and 2000 in a row (1000) carries P/2, so N-0 gives 180.  With one of the four out the way round has 1000 and 2000 in
    a row (2000/3), and ab carries 1000 / (1000 + 2000/3) = 3/5 of P ≤ 100: P = 166.7 (the line left beside the failed one 2/5)."""
    line = {"existing": 100.0, "reactance": 0.1}
    lines = {"ab": ("A", "B", {**line, "availability": _map("time", {"t0001": 0.0, "t0002": 1.0})}),
             "ac": ("A", "C", line), "cb": ("C", "B", line), "ac2": ("A", "C", line), "cb2": ("C", "B", line)}
    step = _solve(tmp_path_factory, "n1_maintenance", _model(lines, 180.0, method=method))
    assert _mw(step, "gA") == {"t0001": pytest.approx(first, abs=1e-4), "t0002": pytest.approx(second, abs=1e-4)}
    assert "ab" not in cstr_over(build(step.flex_data), "dc_flow_eq").filter(pl.col("t") == "t0001")["p"].to_list()


# ─── investment ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method, each", [("dc_power_flow_n_0", 0.0), ("dc_power_flow_n_1", 50.0)], ids=["n_0", "n_1"])
def test_n_1_reinforces_the_lines(tmp_path_factory, method, each) -> None:
    lines = ("ab", "ac", "cb")
    extra = [["solve", SOLVE, "invest_periods", _names(["p2020"])],
             ["solve", SOLVE, "realized_invest_periods", _names(["p2020"])]]
    for line in lines:
        extra += [["connection", line, "invest_method", b64("invest_no_limit")],
                  ["connection", line, "invest_cost", b64(100.0)], ["connection", line, "lifetime_technical", b64(20.0)]]
    step = _solve(tmp_path_factory, "n1_invest", _triangle(150.0, method=method, units={"gA": 20.0}, extra=extra))
    built = {p: v * unitsize(step, p) for p, v in utf8(step.solution.value("v_invest_p")).select("p", "value").iter_rows()}
    assert built == {line: pytest.approx(each, abs=1e-4) for line in lines}
    _assert_mw(step, gA=150.0)
    if each:
        assert _overload(step) == {}


@pytest.mark.parametrize("hours, expected", [({"t0001": 0.0, "t0002": 0.0}, 180.0), ({"t0001": 0.0, "t0002": 1.0}, 100.0)],
                         ids=["both_hours", "one_hour"])
def test_a_coarse_line_is_out_when_it_is_out_the_whole_step(tmp_path_factory, hours, expected) -> None:
    """The network of the test above, N-0, balanced over both hours together: a line's capacity is its mean over them.  Out in both
    hours: 180 over A-C-B.  Out in one: ab has 50 MW and carries P/2, P = 100."""
    line = {"existing": 100.0, "reactance": 0.1}
    lines = {"ab": ("A", "B", {**line, "availability": _map("time", hours)}),
             "ac": ("A", "C", line), "cb": ("C", "B", line), "ac2": ("A", "C", line), "cb2": ("C", "B", line)}
    step = _solve(tmp_path_factory, "n1_coarse_out", _model(lines, 180.0, method="dc_power_flow_n_0", extra=[
        ["group", "net", "new_stepduration", b64(2.0)]]))
    assert _mw(step, "gA") == {"t0001": pytest.approx(expected, abs=1e-4)}


def test_a_line_that_an_earlier_solve_built_is_kept_as_far_as_n_1_needs_it(tmp_path_factory) -> None:
    """Two lines A-B: l1 100 MW (susceptance 1000), p2 (500) built with 100 MW in p2020; demand 150, ratio 2.  l1 carries 2/3 P = 100,
    p2 50.  In p2025 p2 can be retired, which saves its fixed cost of 10 CUR/kW a year.  With l1 out it carries 150, so
    2 · capacity ≥ 150: 75 MW stay and 25 go, without overload.  For the flow before an outage 50 would do; 25 MW less costs 50 MW of
    overload (2190 MCUR a year), more than the 0.25 MCUR it saves."""
    line = {"reactance": 0.1, "post_outage_rating_ratio": 2.0}
    p2 = {**line, "reactance": 0.2, "existing": 0.0, "invest_method": "invest_retire_period", "invest_cost": 1.0,
          "invest_min_period": _map("period", {"p2020": 100.0, "p2025": 0.0}),
          "invest_max_period": _map("period", {"p2020": 100.0, "p2025": 0.0}),
          "retire_max_period": _map("period", {"p2020": 0.0, "p2025": 1000.0}),
          "fixed_cost": 10.0, "lifetime_technical": 40.0, "lifetime_method": "reinvest_choice"}
    extra = [["model", "flexTool", "solves", _names(["s1", "s2"])], ["solve", "s1", "reduce_network_detail_method", b64("n_1")]]
    for solve, period in (("s1", "p2020"), ("s2", "p2025")):
        extra += [["solve", solve, "period_timeset", _map("period", {period: "2day"})],
                  ["solve", solve, "solve_mode", b64("single_solve")],
                  ["solve", solve, "years_represented", _map("period", {period: 5.0})]]
        extra += [["solve", solve, name, _names([period])]
                  for name in ("invest_periods", "realized_invest_periods", "realized_periods")]
    model = _model({"l1": ("A", "B", {**line, "existing": 100.0}), "p2": ("A", "B", p2)}, 150.0, extra=extra,
                   entities=[["solve", "s1", None], ["solve", "s2", None]])
    steps = _solve(tmp_path_factory, "n1_retire", model, only=False)
    last = steps["s2"]
    retired = utf8(last.solution.value("v_divest_built_p"))["value"].sum() * unitsize(last, "p2")
    assert retired == pytest.approx(25.0, abs=1e-3)
    _assert_mw(last, gA=150.0)
    assert _overload(last) == {}


# ─── which rows ────────────────────────────────────────────────────────────


def test_rows_that_cannot_matter_are_left_out(tmp_path_factory) -> None:
    """Triangle, 3 lines × 2 other outages × 2 steps = 12 rows a direction.  After an outage another line carries at most its own 100
    and the 100 MW of the failed one: with a ratio of 2 no row can bind, with 1.9 all can."""
    for ratio, rows in ((1.9, 12), (2.0, None)):
        pb = build(_solve(tmp_path_factory, f"n1_rows_{ratio}", _triangle(ratio=ratio)).flex_data)
        over = cstr_over(pb, "n_1_rating_forward")
        assert (None if over is None else over.height) == rows


def test_every_outage_of_a_meshed_network_against_its_own_power_flow(tmp_path_factory) -> None:
    """IEEE 14 bus (20 lines).  The dispatch is what N-1 gives; the flows after each line outage come from a power flow of the network
    without that line (numpy, no factor of the model).  The overload of each line, direction and step is the worst of them above
    the line's capacity, 0 without any: it is priced, so it is no larger, and the rows hold, so it is no smaller."""
    import numpy as np

    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt="n1_case14", base_chain=["base"], entities=[],
                                  values=[["group", "ac_network", "transfer_method", b64("dc_power_flow_n_1")]],
                                  fixture_json=FLEXTOOL_ROOT / "tests" / "fixtures" / "case14_dc_power_flow.json")
    [step] = steps.values()
    fd = step.flex_data
    arcs = utf8(fd.process_source_toSink_dc)
    lines = sorted(utf8(fd.connection_dc_power_flow)["p"].to_list())
    ends = {p: (s, k) for p, s, k in arcs.select("p", "source", "sink").iter_rows() if p in lines}
    b = dict(utf8(fd.p_connection_susceptance.frame).select("p", "value").iter_rows())
    size = dict(utf8(fd.p_unitsize.frame).select("p", "value").iter_rows())
    count = {p: v for p, _d, v in utf8(fd.p_process_existing_count.frame).select("p", "d", "value").iter_rows()}
    nodes = sorted({n for e in ends.values() for n in e})
    at = {n: i for i, n in enumerate(nodes)}
    flow: dict[tuple[str, str], float] = {}
    for name, sign in (("v_flow", 1.0), ("v_flow_back", -1.0)):
        for p, t, v in utf8(step.solution.value(name)).filter(pl.col("p").is_in(lines)).select("p", "t", "value").iter_rows():
            flow[p, t] = flow.get((p, t), 0.0) + sign * v * size[p]
    worst: dict[tuple[str, str, int], float] = {}
    for t in utf8(fd.dt)["t"].to_list():
        injected = np.zeros(len(nodes))
        for p in lines:
            injected[at[ends[p][0]]] += flow[p, t]
            injected[at[ends[p][1]]] -= flow[p, t]
        for out in lines:
            left = [p for p in lines if p != out]
            laplacian = np.zeros((len(nodes), len(nodes)))
            for p in left:
                i, j = (at[n] for n in ends[p])
                laplacian[i, i] += b[p]
                laplacian[j, j] += b[p]
                laplacian[i, j] -= b[p]
                laplacian[j, i] -= b[p]
            if np.linalg.matrix_rank(laplacian) < len(nodes) - 1:
                continue    # the outage splits the network
            angle = np.linalg.lstsq(laplacian, injected, rcond=None)[0]
            for p in left:
                after = b[p] * (angle[at[ends[p][0]]] - angle[at[ends[p][1]]])
                for direction in (1, -1):
                    worst[p, t, direction] = max(worst.get((p, t, direction), 0.0), direction * after - count[p] * size[p])
    expected = {key: over for key, over in worst.items() if over > 1e-5}
    found = {}
    for direction, side in ((1, "forward"), (-1, "back")):
        for p, t, v in utf8(step.solution.value(f"vq_n_1_overload_{side}")).select("p", "t", "value").iter_rows():
            if v > 1e-5:
                found[p, t, direction] = v
    assert expected and found == {key: pytest.approx(over, abs=1e-4) for key, over in expected.items()}


def test_the_run_log_has_the_size_of_the_problem(tmp_path_factory, coded_log, monkeypatch) -> None:
    """3 lines × 3 outages × 2 steps; each line has rows for the 2 other outages, in 2 directions: 24 rows."""
    from flextool.engine.model import _n_1_security
    from flextool.run_record import set_log_only_sink

    log: list[str] = []
    set_log_only_sink(log.append)
    monkeypatch.setattr(_n_1_security, "MANY_ROWS", 23)
    try:
        _solve(tmp_path_factory, "n1_size", _triangle(179.0))
    finally:
        set_log_only_sink(None)
    [line] = [x for x in log if x.startswith("N-1 security")]
    assert "3 lines x 3 outages x 2 steps, 24 rows" in line
    assert "many rows of N-1 security: 24 (3 lines, 3 outages, 2 steps)" in coded_log()


@pytest.mark.parametrize("first, second, same", [
    (_map("period", {"p2020": 3000.0}), _map("period", {"p2020": 3000.0}), True),
    (None, b64(5000.0), True),
    (_map("period", {"p2020": 3000.0}), _map("period", {"p2020": 3001.0}), False),
], ids=["equal_maps", "default_written_out", "different_maps"])
def test_groups_that_share_a_line_need_the_same_penalty(tmp_path_factory, first, second, same) -> None:
    ents, vals = _triangle()
    ents += [["group", "net2", None]] + [["group__node", ["net2", n], None] for n in "ABC"]
    vals += [["group", "net2", "transfer_method", b64("dc_power_flow_n_1")]]
    vals += [["group", g, "penalty_n_1_overload", v] for g, v in (("net", first), ("net2", second)) if v is not None]
    if same:
        _assert_mw(_solve(tmp_path_factory, "n1_shared", (ents, vals)), gA=100.0, gB=80.0)
        return
    with pytest.raises(FlexToolConfigError, match=r"different penalty_n_1_overload: 'ab' \(net, net2\)"):
        _solve(tmp_path_factory, "n1_shared", (ents, vals))


# ─── refused input ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("alt, model, message", [
    ("n1_low", _triangle(ratio=0.9), r"post_outage_rating_ratio below 1: 'ab' \(0.9\), 'ac' \(0.9\), 'cb' \(0.9\)"),
    ("n1_low_step", _triangle(ratio=_map("time", {"t0001": 1.0, "t0002": 0.95})), r"post_outage_rating_ratio below 1: 'ab' \(0.95\)"),
    ("n1_unit", _triangle(entities=[["group__unit", ["net", "gA"], None]]), r"outages of units and storages are not .*gA"),
    ("n1_limits", _triangle(entities=[["group__connection", ["net", "ab"], None]],
                            extra=[["group", "net", "invest_method", b64("invest_total")],
                                   ["group", "net", "invest_max_total", b64(10.0)]]), r"'net' are its outage list.*invest_method invest_total"),
    ("n1_not_line", _triangle(entities=[["group", "guard", None], ["connection", "other", None], ["node", "Z", None],
                                        ["connection__node__node", ["other", "Z", "A"], None],
                                        ["group__connection", ["guard", "other"], None]],
                              extra=[["group", "guard", "n_1_monitored_lines", b64("yes")],
                                     ["connection", "other", "existing", b64(1.0)],
                                     ["node", "Z", "node_type", b64("balance")]]), r"'guard' has n_1_monitored_lines yes, but other is no"),
], ids=["ratio", "ratio_in_one_step", "unit_outage", "member_limits", "not_a_line"])
def test_refused_input(tmp_path_factory, alt, model, message) -> None:
    with pytest.raises(FlexToolConfigError, match=message):
        _solve(tmp_path_factory, alt, model)


def test_a_new_line_is_refused_only_where_n_1_is_on(tmp_path_factory) -> None:
    ents, vals = _triangle(extra=[["solve", SOLVE, "invest_periods", _names(["p2020"])],
                                  ["solve", SOLVE, "realized_invest_periods", _names(["p2020"])]])
    ents += [["connection", "new", None], ["connection__node__node", ["new", "A", "B"], None]]
    vals += [["connection", "new", "reactance", b64(0.1)], ["connection", "new", "invest_method", b64("invest_no_limit")],
             ["connection", "new", "invest_cost", b64(100.0)], ["connection", "new", "lifetime_technical", b64(20.0)]]
    with pytest.raises(FlexToolConfigError, match="new lines that this solve can build from zero: new"):
        _solve(tmp_path_factory, "n1_new", (ents, vals))
    left_out = vals + [["solve", SOLVE, "reduce_network_detail_method", b64("n_1")]]
    assert _solve(tmp_path_factory, "n1_new_0", (ents, left_out)).solution is not None
