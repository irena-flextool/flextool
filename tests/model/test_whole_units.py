"""Capacity decided in whole units: ``connection.capacity_integrality_method`` *integer* (``engine/model/_whole_units.py``).

Hand values, CUR per hour.  gA at A costs 20 CUR/MWh, gB at B 50, 400 MW each, the load is at B, so each MW from A to B saves 30.
The link A-B has units of 50 MW; X = the cost of one unit per hour in service, given as ``fixed_cost`` = X · 8760 / 50 000 CUR/kW/a.

**One period**, nothing exists:

* load 130, X = 1000.  Any capacity: 2.6 units, 2600 + 2600 = 5200.  Whole: 2 units: 100 · 20 + 30 · 50 + 2000 = **5500** (3: 5600; 1: 6000).
* load 70, X = 1000.  Any: 1.4 units, 1400 + 1400 = 2800.  Whole: 1: 1000 + 1000 + 1000 = **3000** (2: 3400; 0: 3500).
* load 70, X = 500.  Any: 1400 + 700 = 2100.  Whole: 2: 1400 + 1000 = **2400** (1: 2500).
* load 130, X = 500, at most 120 MW.  Any: 2.4 units: 2400 + 500 + 1200 = 4100.  Whole: 2: 3500 + 1000 = **4500**.

**Retirement**, 2.6 units exist, load 130, X = 1600: any: all go, 6500.  Whole: the 0.6 stay: 600 + 5000 + 960 = **6560**.

**Two periods**, X = 1000, load 70 then 130: any: 1.4, then 1.2 more: 2800 + 5200.  Whole: 1, then 1 more: 3000 + 5500.  With a lifetime of
the first period only: 1, then 2.  Load 130 then 70 with retirement: 2, then 1 of them goes: 5500 + 3000.

**Extension**: 2.6 units exist and end with the first period; load 130, then 150.  Keeping a MW costs 1 per hour, a new one 10.  Any: 2.6 kept,
0.4 built: 3000 + 130 + 200 = 3330.  Whole: 2 kept, 1 built: 3000 + 100 + 500 = **3600** (2 kept: 4600; the 2.6 and 0.4 add up to 3 whole
units too, but neither is whole).

**AC line** of 100 MW beside the lines A-C and C-B (equal reactances), load 45, X = 1000 per line: any: 30 MW: 900 + 300 = 1200 (not built it
holds the angles of A and B equal, so nothing flows: 2250).  Whole: not built, A-C-B carries it all: **900**; load 180: ``test_lines_in_service``.
"""
from __future__ import annotations

import polars as pl
import pytest
import spinedb_api as api

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._lp_rows import assert_same_lp
from tests.engine._unit_db import RunCache, b64, unitsize, utf8
from tests.model._n_1_db import SOLVE, by_index, dc_model, names

pytestmark = pytest.mark.solver

_RUNS = RunCache()
_PERIODS = ("p2020", "p2025")
SIZE = 50.0


def _model(link: dict, load: float, *, integer: bool = True, solves=(SOLVE,), loads: dict | None = None, extra=(), x: float = 1000.0,
           size: float = SIZE, lines: dict | None = None, method: str = "regular") -> tuple[list, list]:
    """The model of the module text; *loads*: ``{period: MW}``, two periods, *solves*: one for both or one for each."""
    link = {"virtual_unitsize": size, "fixed_cost": x * 8760.0 / (1000.0 * size), "invest_cost": 0.0, "discount_rate": 0.0,
            "lifetime_technical": 40.0,
            **({"capacity_integrality_method": "integer"} if integer else {}), **link}
    ents, vals = dc_model({"link": ("A", "B", link), **(lines or {})}, load, method=method)
    for i, solve in enumerate(solves):
        own = [_PERIODS[0]] if loads is None else list(_PERIODS) if len(solves) == 1 else [_PERIODS[i]]
        ents += [["solve", solve, None]] if solve != SOLVE else []
        vals += [["solve", solve, name, names(own)] for name in ("invest_periods", "realized_invest_periods", "realized_periods")]
        vals += [["solve", solve, "solve_mode", b64("single_solve")], ["solve", solve, "solver_mip_gap", b64(0.0)],
                 ["solve", solve, "period_timeset", by_index("period", dict.fromkeys(own, "2day"))],
                 ["solve", solve, "years_represented", by_index("period", dict.fromkeys(own, 5.0))]]
    if loads is not None:
        vals = [v for v in vals if v[2] != "inflow"]
        ents += [["unit", "gL", None], ["unit__inputNode", ["gL", "B"], None], ["profile", "load", None],
                 ["unit__node__profile", ["gL", "B", "load"], None]]
        vals += [["unit", "gL", "existing", b64(1000.0)], ["unit", "gL", "conversion_method", b64("none")],
                 ["profile", "load", "profile", by_index("period", {d: mw / 1000.0 for d, mw in loads.items()})],
                 ["unit__node__profile", ["gL", "B", "load"], "profile_method", b64("fixed")]]
    if solves != (SOLVE,):
        vals.append(["model", "flexTool", "solves", names(list(solves))])
    return ents, vals + list(extra)


def _steps(tmp_path_factory, alt: str, model: tuple[list, list]) -> dict:
    return _RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=model[0], values=model[1])[0]


def _step(tmp_path_factory, alt: str, model: tuple[list, list]):
    return next(iter(_steps(tmp_path_factory, alt, model).values()))


def _decided(step, family: str = "v_invest_p") -> dict[str, float]:
    """``{period: units}`` of the decisions about the link."""
    frame = utf8(step.solution.value(family)).filter(pl.col("p") == "link")
    return dict(frame.group_by("d").agg(pl.col("value").sum()).sort("d").iter_rows())


def _per_hour(step, periods: int = 1) -> float:
    return step.solution.obj / (periods * 5.0 * 8760.0)


CAN_BUILD = {"invest_method": "invest_no_limit"}
LIMITED = {"invest_method": "invest_total", "invest_max_total": 120.0}


@pytest.mark.parametrize("is_dc", ["yes", "no"], ids=["dc_link", "plain"])
@pytest.mark.parametrize("load, x, link, any_units, any_cost, units, cost", [
    (130.0, 1000.0, CAN_BUILD, 2.6, 5200.0, 2.0, 5500.0),
    (70.0, 1000.0, CAN_BUILD, 1.4, 2800.0, 1.0, 3000.0),
    (70.0, 500.0, CAN_BUILD, 1.4, 2100.0, 2.0, 2400.0),
    (130.0, 500.0, LIMITED, 2.4, 4100.0, 2.0, 4500.0),
], ids=["down", "1.4_down", "1.4_up", "limit"])
def test_what_is_built(tmp_path_factory, is_dc, load, x, link, any_units, any_cost, units, cost) -> None:
    for integer, want, want_cost in ((False, any_units, any_cost), (True, units, cost)):
        step = _step(tmp_path_factory, f"wu_{integer}", _model({**link, "is_DC": is_dc}, load, x=x, integer=integer))
        assert _decided(step) == {"p2020": want if integer else pytest.approx(want, abs=1e-6)}
        assert _per_hour(step) == pytest.approx(want_cost, rel=1e-7)


def test_a_partial_unit_stays(tmp_path_factory) -> None:
    """The objective has the fixed cost of what exists as a saving of what is retired: 1600 · 2.6 = 4160 less than the cost."""
    link = {"existing": 2.6, "invest_method": "retire_no_limit"}
    for integer, retired, flow, cost in ((False, 2.6, 0.0, 6500.0), (True, 2.0, 30.0, 6560.0)):
        step = _step(tmp_path_factory, f"wu_ret_{integer}", _model(link, 130.0, x=1600.0, integer=integer))
        assert _decided(step, "v_divest_p") == {"p2020": pytest.approx(retired, abs=1e-6)}
        assert _from_a(step) == {"p2020": pytest.approx(flow, abs=1e-5)}
        assert _per_hour(step) + 4160.0 == pytest.approx(cost, rel=1e-7)


def _from_a(step) -> dict[str, float]:
    size = unitsize(step, "gA")
    rows = utf8(step.solution.value("v_flow")).filter((pl.col("p") == "gA") & (pl.col("t") == "t0001"))
    return {d: v * size for d, v in rows.select("d", "value").iter_rows()}


GROWING, FALLING = {"p2020": 70.0, "p2025": 130.0}, {"p2020": 130.0, "p2025": 70.0}
ENDS = {"lifetime_method": "reinvest_choice", "lifetime_technical": 5.0}


@pytest.mark.parametrize("link, any_units, units", [
    (CAN_BUILD, [1.4, 1.2], [1.0, 1.0]), ({**CAN_BUILD, **ENDS}, [1.4, 2.6], [1.0, 2.0]),
], ids=["kept", "ends"])
def test_two_periods(tmp_path_factory, link, any_units, units) -> None:
    for integer, want, cost in ((False, any_units, 2800.0 + 5200.0), (True, units, 3000.0 + 5500.0)):
        step = _step(tmp_path_factory, f"wu_two_{integer}", _model(link, 0.0, loads=GROWING, integer=integer))
        assert _decided(step) == {p: pytest.approx(u, abs=1e-6) for p, u in zip(_PERIODS, want)}
        assert 2.0 * _per_hour(step, 2) == pytest.approx(cost, rel=1e-7)


def test_a_built_unit_is_retired_whole(tmp_path_factory) -> None:
    """At most 2.6 units are built: a free unit could be built and retired at once."""
    link = {"invest_method": "invest_retire_total", "invest_max_total": 130.0, "retire_max_total": 130.0, "lifetime_method": "reinvest_choice"}
    for integer, built, retired, cost in ((False, 2.6, 1.2, 5200.0 + 2800.0), (True, 2.0, 1.0, 5500.0 + 3000.0)):
        step = _step(tmp_path_factory, f"wu_gone_{integer}", _model(link, 0.0, loads=FALLING, integer=integer))
        assert _decided(step)["p2020"] == pytest.approx(built, abs=1e-6)
        assert _decided(step, "v_divest_built_p") == {"p2020": 0.0, "p2025": pytest.approx(retired, abs=1e-6)}
        assert 2.0 * _per_hour(step, 2) == pytest.approx(cost, rel=1e-7)


def test_an_extension_is_whole_by_itself(tmp_path_factory) -> None:
    """1 CUR/MW per hour over 5 years is 43.8 CUR/kW.  The first period costs 2600."""
    per_mw_hour = 5.0 * 8.760
    link = {**CAN_BUILD, **ENDS, "existing": 2.6, "invest_cost": 10.0 * per_mw_hour, "life_extension_cost": per_mw_hour,
            "life_extension_years": 5.0}
    for integer, kept, built, cost in ((False, 2.6, 0.4, 3330.0), (True, 2.0, 1.0, 3600.0)):
        step = _step(tmp_path_factory, f"wu_ext_{integer}", _model(link, 0.0, x=0.0, loads={"p2020": 130.0, "p2025": 150.0}, integer=integer))
        assert _decided(step, "v_extend_p") == {"p2025": pytest.approx(kept, abs=1e-6)}
        assert _decided(step) == {"p2020": 0.0, "p2025": pytest.approx(built, abs=1e-6)}
        assert 2.0 * _per_hour(step, 2) == pytest.approx(2600.0 + cost, rel=1e-7)


@pytest.mark.parametrize("last", [{}, {"reduce_unit_detail_method": "integers"}], ids=["whole", "relaxed"])
def test_the_next_solve_is_handed_whole_units(tmp_path_factory, last) -> None:
    """s1 builds 1 unit, s2 one more; relaxed s1 hands on what it built, 1.4."""
    extra = [["solve", "s1", name, b64(value)] for name, value in last.items()]
    steps = _steps(tmp_path_factory, "wu_chain", _model(CAN_BUILD, 0.0, loads=GROWING, solves=("s1", "s2"), extra=extra))
    first = 1.4 if last else 1.0
    carried = utf8(steps["s2"].flex_data.p_entity_all_existing.frame).filter(pl.col("e") == "link")
    assert carried.select("d", "value").rows() == [("p2025", pytest.approx(first * SIZE, abs=1e-6) if last else 50.0)]
    assert _decided(steps["s1"]) == {"p2020": pytest.approx(first, abs=1e-6)}
    # Relaxed: 1.4 + 1 = 2.4 units (120 MW) cost 2400 + 500 and 1000 · 2.4; 2 more cost 2600 + 3400.
    assert _decided(steps["s2"]) == {"p2025": 1.0}


def test_noise_of_the_solver_is_not_handed_on(tmp_path_factory) -> None:
    """A value 3e-7 units off its whole number becomes that number, one 0.4 off (no whole unit) stays."""
    from flextool.engine.output._solution_noise import _whole_decisions

    step = _step(tmp_path_factory, "wu_True", _model({**CAN_BUILD, "is_DC": "yes"}, 130.0))
    column = step.solution._vars["v_invest_p"].frame["col_id"].to_numpy()
    for off, after in ((3e-7, 2.0), (0.4, 2.4)):
        x = step.solution.col_value.copy()
        x[column] += off
        _whole_decisions(step.solution, x)
        assert list(x[column]) == [pytest.approx(after, abs=0.0 if after == 2.0 else 1e-9)]


def test_relaxed_is_the_lp_of_linear(tmp_path_factory) -> None:
    relax = [["solve", SOLVE, "reduce_unit_detail_method", b64("integers")]]
    linear = _step(tmp_path_factory, "wu_lin", _model(CAN_BUILD, 130.0, integer=False))
    relaxed = _step(tmp_path_factory, "wu_relax", _model(CAN_BUILD, 130.0, extra=relax))
    assert _decided(relaxed) == {"p2020": pytest.approx(2.6, abs=1e-6)}
    assert_same_lp(linear, relaxed)


def test_an_ac_line_is_built_whole_or_is_not_there(tmp_path_factory) -> None:
    beside = {name: (*ends, {"existing": 100.0, "reactance": 0.1}) for name, ends in (("ac", ("A", "C")), ("cb", ("C", "B")))}
    for integer, units, cost in ((False, 0.3, 1200.0), (True, 0.0, 900.0)):
        step = _step(tmp_path_factory, f"wu_ac_{integer}", _model(
            {**CAN_BUILD, "reactance": 0.1}, 45.0, size=100.0, lines=beside, method="dc_power_flow_n_0", integer=integer))
        assert _decided(step) == {"p2020": pytest.approx(units, abs=1e-6)}
        assert _per_hour(step) == pytest.approx(cost, rel=1e-7)


@pytest.mark.parametrize("link", [
    {"existing": 1.0, "invest_method": "retire_no_limit"},
    {**ENDS, "existing": 1.0, "invest_method": "invest_no_limit", "life_extension_cost": 1.0, "life_extension_years": 5.0},
], ids=["retired", "extended"])
def test_n_1_security_of_a_line_that_can_go_whole_is_refused(tmp_path_factory, link) -> None:
    """The line A-B beside A-C-B, 100 MW each: any size, or no N-1 security, is accepted.  With relaxed integers the line can be in the
    network in part, which the factors of the outages do not know either."""
    beside = {name: (*ends, {"existing": 100.0, "reactance": 0.1}) for name, ends in (("ac", ("A", "C")), ("cb", ("C", "B")))}

    def solve(integer: bool = True, method: str = "dc_power_flow_n_1", **parameters):
        extra = [["solve", SOLVE, name, b64(value)] for name, value in parameters.items()]
        return _step(tmp_path_factory, "wu_n_1", _model({**link, "reactance": 0.1}, 0.0, loads={"p2020": 150.0, "p2025": 150.0}, x=1600.0,
                                                        size=100.0, lines=beside, method=method, integer=integer, extra=extra))

    for relaxed in ({}, {"reduce_unit_detail_method": "integers"}):
        with pytest.raises(FlexToolConfigError, match="retire, or can extend beyond their lifetime, in whole units: link"):
            solve(**relaxed)
    if "life_extension_cost" not in link:       # (an extension has a new line beside it)
        assert solve(integer=False).solution.optimal
    for step in (solve(method="dc_power_flow_n_0"), solve(reduce_network_detail_method="n_1")):
        assert step.solution.optimal


def test_n_1_security_of_a_line_that_is_reinforced_whole(tmp_path_factory) -> None:
    """Accepted.  After the outage of A-B, 100 MW fit over A-C-B whatever A-B has: nothing is built, 100 * 20 + 50 * 50 = 4500."""
    link = {"existing": 1.0, "reactance": 0.1, "invest_method": "invest_total", "invest_max_total": 100.0}
    beside = {name: (*ends, {"existing": 100.0, "reactance": 0.1}) for name, ends in (("ac", ("A", "C")), ("cb", ("C", "B")))}
    step = _step(tmp_path_factory, "wu_n_1_more", _model(link, 150.0, size=100.0, lines=beside, method="dc_power_flow_n_1"))
    assert _decided(step) == {"p2020": 0.0}
    assert _per_hour(step) == pytest.approx(4500.0, rel=1e-7)


# ─── the input ─────────────────────────────────────────────────────────────


def _mw(value: float, shape: str):
    return value if shape == "constant" else by_index("period", {"p2020": value})


@pytest.mark.parametrize("shape", ["constant", "map"])
@pytest.mark.parametrize("link, message", [
    ({"virtual_unitsize": 0.0, **CAN_BUILD}, "needs the size of one unit"),
    ({"invest_method": "invest_period", "invest_min_period": 60.0, "invest_max_period": 90.0},
     "between invest_min_period 60 MW and invest_max_period 90 MW"),
    ({"invest_method": "cumulative_limits", "cumulative_min_capacity": 60.0, "cumulative_max_capacity": 90.0},
     "between cumulative_min_capacity 60 MW and cumulative_max_capacity 90 MW"),
    ({"invest_method": "retire_period", "retire_min_period": 110.0, "retire_max_period": 200.0, "existing": 2.6},
     "between retire_min_period 110 MW and the 100 MW that whole units of existing allow to retire"),
    # 0.6 units are 30 MW, which stay; 0.8 are 40 MW, so 40 or 90 MW are in service
    ({"invest_method": "cumulative_limits", "cumulative_max_capacity": 25.0, "existing": 0.6},
     "beside the 30 MW of existing that are a part of a unit and cannot be retired, is within cumulative_max_capacity 25 MW"),
    ({"invest_method": "cumulative_limits", "cumulative_min_capacity": 45.0, "cumulative_max_capacity": 85.0, "existing": 0.8},
     "beside the 40 MW .* between cumulative_min_capacity 45 MW and cumulative_max_capacity 85 MW"),
    # 2 of the 2.6 units can go, and 1 of 60 MW that can be built
    ({"invest_method": "invest_retire_total", "invest_max_total": 60.0, "retire_min_total": 160.0, "retire_max_total": 200.0,
      "existing": 2.6}, "between retire_min_total 160 MW and the 150 MW that whole units of existing and of what can be built"),
], ids=["no_size", "invest", "cumulative", "retire", "part_above_maximum", "part_between", "retire_what_is_built"])
def test_input_errors(tmp_path_factory, link, message, shape) -> None:
    link = {k: _mw(v, shape) if k.endswith(("_period", "_capacity", "existing")) else v for k, v in link.items()}
    with pytest.raises(FlexToolConfigError, match="connection 'link' has capacity_integrality_method integer.*" + message):
        _step(tmp_path_factory, "wu_err", _model(link, 130.0))


def test_limits_with_a_partial_unit_in_service(tmp_path_factory) -> None:
    """0.4 units exist: 20 MW, and 70 MW with one unit more, which 60 to 90 MW allows."""
    link = {"invest_method": "cumulative_limits", "cumulative_min_capacity": 60.0, "cumulative_max_capacity": 90.0, "existing": 0.4}
    assert _decided(_step(tmp_path_factory, "wu_cum", _model(link, 130.0))) == {"p2020": 1.0}


def test_the_part_of_a_unit_ends_with_its_lifetime(tmp_path_factory) -> None:
    """40 MW of 0.8 units exist in the first period only; then 45 to 85 MW are one unit."""
    link = {**ENDS, "invest_method": "cumulative_limits", "existing": 0.8, "cumulative_min_capacity": _by_period(0.0, 45.0),
            "cumulative_max_capacity": _by_period(45.0, 85.0)}
    assert _decided(_step(tmp_path_factory, "wu_part_ends", _model(link, 0.0, loads=GROWING))) == {"p2020": 0.0, "p2025": 1.0}


def test_a_minimum_retirement_can_take_what_is_built(tmp_path_factory) -> None:
    """130 MW must go: the 2 whole units of the 2.6, and one that is built for it."""
    link = {"invest_method": "invest_retire_total", "invest_cost": 1.0, "existing": 2.6, "invest_max_total": 60.0,
            "retire_min_total": 130.0, "retire_max_total": 200.0}
    step = _step(tmp_path_factory, "wu_min_retired", _model(link, 130.0))
    assert _decided(step, "v_divest_p")["p2020"] + _decided(step, "v_divest_built_p")["p2020"] == 3.0


def _by_period(first: float, second: float) -> list:
    return by_index("period", {"p2020": first, "p2025": second})


def test_limits_of_periods_without_a_decision_are_not_checked(tmp_path_factory) -> None:
    """60 to 90 MW allows no unit, but nothing is decided in p2025: a dispatch solve has it, or no solve at all (p2035)."""
    link = {"invest_method": "cumulative_limits", "cumulative_min_capacity": by_index("period", dict(p2020=50.0, p2025=60.0, p2035=60.0)),
            "cumulative_max_capacity": by_index("period", dict(p2020=100.0, p2025=90.0, p2035=90.0))}
    ents, vals = _model(link, 0.0, loads=FALLING, solves=("s1", "s2"))
    vals = [v for v in vals if not (v[1] == "s2" and v[2] in ("invest_periods", "realized_invest_periods"))]
    assert _decided(_steps(tmp_path_factory, "wu_dispatch", (ents, vals))["s1"]) == {"p2020": 2.0}


def test_limits_of_a_solve_that_relaxes_the_integers_are_not_checked(tmp_path_factory) -> None:
    link = {"invest_method": "invest_total", "invest_min_total": 60.0, "invest_max_total": 90.0}
    relax = [["solve", SOLVE, "reduce_unit_detail_method", b64("integers")]]
    step = _step(tmp_path_factory, "wu_relaxed_limits", _model(link, 130.0, extra=relax))
    assert _decided(step) == {"p2020": pytest.approx(1.8, abs=1e-6)}


def test_the_periods_of_a_two_dimensional_map() -> None:
    """The outer names of a 2-D period map are those of the solves that it makes."""
    from flextool.input_derivation._validators._time_facts import _leaves

    assert _leaves(api.Map(["first", "second"], [api.Array(["p2020"]), api.Array(["p2025", "p2030"])])) == ["p2020", "p2025", "p2030"]


@pytest.mark.parametrize("shape", ["constant", "map"])
def test_a_limit_below_one_unit_is_named(tmp_path_factory, coded_log, shape) -> None:
    link = {"invest_method": "invest_period", "invest_max_period": _mw(40.0, shape)}
    step = _step(tmp_path_factory, "wu_small", _model(link, 130.0))
    assert _decided(step) == {"p2020": 0.0}
    found = [line for line in coded_log().splitlines() if "is below one whole unit" in line]
    assert len(found) == 1 and "link" in found[0], found
