"""The bounds of AC lines in whole units (``p_dc_line_most_units``, ``p_dc_line_big_m``, those of N-1 security) hold every plan that a solve can choose.

Hand values, CUR per hour, in the model of ``test_lines_in_service``: gA at A costs 20 CUR/MWh, gB at B 50, the load is at B, a line has a reactance of
0.1 p.u. (susceptance b = 1000 MW/rad).  P is the output of gA.

**A line that is retired and built again.**  A line of 100 MW ends its life after p2020 and has a ``cumulative_max_capacity`` of 200; the solve decides in p2020
only.  Loads 100 and 300.  Best: the line is retired in p2020 and two units are built, which stay in p2025.

* A-B is that line, 10 CUR per unit, beside A-C-B of 100 MW: P = 100, then 300 (200 on A-B, 100 on A-C-B): 2000 + 6000 + 2 · 20 − 10 (the objective has the cost
  of what exists as a saving) = **8030**.  With one unit P = 150 in p2025: 3000 + 7500.
* The same with N-1 security beside two ways A-C-B and A-D-B of 200 MW: P = 300 in p2025, 150 on A-B, 200 after the outage of one of the ways: **8030**.  With
  one unit, or none, 200 MW: 11 000 or more.
* A-B is a new line that is never worth its cost, C-B the *linear* line that is built again, A-C has 200 MW: P = 200 in p2025: **11030**, and A and B are 0.2 + 0.2 rad
  apart: M = 400.

**Two areas** C-D-E and F-G-H, 1 rad (1000 MW) on each line, 1000 MW from C to E and from F to H at 20: 40 000.  Only a new line E-F joins them.  The reference is C, so
E is at −2, and with F tied to E the node H would be at −4, below −π.  M is 1000 · 4, the longest paths of both areas.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._unit_db import RunCache, b64, cstr_over, build, utf8
from tests.model._n_1_db import SOLVE, by_index, dc_model, names
from tests.model.test_lines_in_service import (AC, CB, LINE, NEW, RETIRABLE, _ac, _big_m, _chain, _cost, _flows, _in_service, _new_line,
                                               _said)
from tests.model.test_lines_in_service_n_1 import FREE, N_1, TRIANGLE
from tests.model.test_whole_units import ENDS, _decided, _from_a, _per_hour

pytestmark = pytest.mark.solver

_RUNS = RunCache()
N_0 = "dc_power_flow_n_0"
#: One unit that ends with the first period, two at most.
RENEWED = {"existing": 1.0, "reactance": 0.1, "lifetime_method": "reinvest_choice", "lifetime_technical": 40.0, "age_at_model_start": 35.0,
           "invest_method": "cumulative_limits", "cumulative_max_capacity": 200.0}
WIDE = {"existing": 200.0, "reactance": 0.1}


def _steps(tmp_path_factory, model: tuple[list, list]) -> dict:
    return _RUNS.get(tmp_path_factory, alt="lis_bounds", base_chain=["init"], entities=model[0], values=model[1])[0]


def _step(tmp_path_factory, model: tuple[list, list]):
    return next(iter(_steps(tmp_path_factory, model).values()))


def _first_decides(link: dict, lines: dict, **kwargs) -> tuple[list, list]:
    """Loads of 100 and 300 MW; the solve decides in the first of its two periods only."""
    ents, vals = _ac(link, 0.0, lines, loads={"p2020": 100.0, "p2025": 300.0}, **kwargs)
    decides = ("invest_periods", "realized_invest_periods")
    return ents, [v for v in vals if v[2] not in decides] + [["solve", SOLVE, name, names(["p2020"])] for name in decides]


# ─── what is retired and built again ───────────────────────────────────────


@pytest.mark.parametrize("method, beside, p, cost", [pytest.param(N_0, {"ac": AC, "cb": CB}, 300.0, 8030.0, marks=pytest.mark.release_only),
                                                     (N_1, {"ac": ("A", "C", WIDE), "cb": ("C", "B", WIDE), "ad": ("A", "D", WIDE), "db": ("D", "B", WIDE)}, 300.0, 8030.0)],
                         ids=["n_0", "n_1"])
def test_a_line_that_is_retired_and_built_again(tmp_path_factory, method, beside, p, cost) -> None:
    step = _step(tmp_path_factory, _first_decides(RENEWED, beside, x=10.0, method=method))
    assert _decided(step) == {"p2020": 2.0} and _decided(step, "v_divest_p") == {"p2020": 1.0}
    assert _from_a(step)["p2025"] == pytest.approx(p, abs=1e-3)
    assert 2.0 * _per_hour(step, 2) == pytest.approx(cost, rel=1e-7)
    assert dict(utf8(step.flex_data.p_dc_line_most_units.frame).select("d", "value").iter_rows()) == {"p2020": 2.0, "p2025": 2.0}


def test_a_linear_line_that_is_retired_and_built_again_is_in_the_bound(tmp_path_factory) -> None:
    renewed = {**RENEWED, "virtual_unitsize": 100.0, "fixed_cost": 0.876, "invest_cost": 0.0, "discount_rate": 0.0}
    step = _step(tmp_path_factory, _first_decides(NEW, {"ac": ("A", "C", WIDE), "cb": ("C", "B", renewed)}, x=20000.0))
    assert _in_service(step.solution) == {"p2020": 0.0, "p2025": 0.0}
    assert _big_m(step) == [pytest.approx(400.0)]
    assert 2.0 * _per_hour(step, 2) == pytest.approx(11030.0, rel=1e-7)


def test_the_outage_of_a_line_that_is_built_again_moves_all_of_it(tmp_path_factory) -> None:
    """N-1 security with free overloads.  A-B is retired and built again, free of cost, beside A-C-B of 110 MW and a new line that is never worth its cost.  P = 300 in p2025:
    8000 in all.  After the outage of A-B all of P is on A-C-B, 600 MW on the new line if it were there.  Its bound: 220 before (the length of A-C-B) + the 200 MW
    of A-B · 1000 / 500 = 620."""
    ab = {**RENEWED, "virtual_unitsize": 100.0, "fixed_cost": 0.0, "invest_cost": 0.0, "discount_rate": 0.0, "capacity_integrality_method": "integer"}
    some = {"existing": 110.0, "reactance": 0.1}
    model = _first_decides(NEW, {"ab": ("A", "B", ab), "ac": ("A", "C", some), "cb": ("C", "B", some)}, x=20000.0, method=N_1, extra=FREE)
    step = _step(tmp_path_factory, model)
    assert _in_service(step.solution)["p2025"] == 0.0
    assert 2.0 * _per_hour(step, 2) == pytest.approx(8000.0, rel=1e-7)
    of_link = step.flex_data.n_1_switched.filter((pl.col("o") == "ab") & (pl.col("p") == "link") & (pl.col("d") == "p2025"))
    assert of_link["big_m"].to_list() == [pytest.approx(620.0)]


# ─── the bound of the angles ───────────────────────────────────────────────


def _two_areas(rad: float, method: str) -> tuple[list, list]:
    line = {"existing": 1000.0 * rad, "reactance": 0.1}
    lines = {"l1": ("C", "D", line), "l2": ("D", "E", line), "m1": ("F", "G", line), "m2": ("G", "H", line), "ab": ("A", "B", line),
             "link": ("E", "F", _new_line(1e6))}
    if method == N_1:
        lines["m3"] = ("F", "G", line)      # beside m1, so that the outage of m1 has rows
    units = {"gC": 20.0, "gE": 50.0, "gF": 20.0, "gH": 50.0}
    ents, vals = dc_model(lines, 0.0, method=method, units=units)
    vals = [v for v in vals if v[2] != "inflow" and not (v[0] == "unit" and v[2] == "existing")]
    vals += [["unit", unit, "existing", b64(4000.0)] for unit in units] + [["node", n, "inflow", b64(-1000.0 * rad)] for n in "EH"]
    vals += [["solve", SOLVE, "solver_mip_gap", b64(0.0)], ["group", "net", "reference_node", b64("C")]]
    return ents, vals + [["solve", SOLVE, name, names(["p2020"])] for name in ("invest_periods", "realized_invest_periods")]


@pytest.mark.parametrize("method, rad, m", [        # on a pull request each angle once and each method
    pytest.param(method, rad, m, marks=() if (method == N_1) == (i != 1) else pytest.mark.release_only, id=f"{name}-{method}")
    for i, (name, rad, m) in enumerate((("within_pi", 0.7, 0.0), ("wider", 1.0, 4000.0), ("nearly_two_pi", 1.5, 6000.0))) for method in (N_0, N_1)])
def test_two_areas_within_the_bound_of_the_angles(tmp_path_factory, method, rad, m) -> None:
    """2.8 rad in sum fit below π: M stays 0.  3 rad in each area: its nodes use nearly the whole range, wherever it is hung."""
    step = _step(tmp_path_factory, _two_areas(rad, method))
    assert _in_service(step.solution) == {"p2020": 0.0}
    assert _big_m(step) == [pytest.approx(m, rel=1e-6)]
    assert step.solution.obj / 8760.0 == pytest.approx(40000.0 * rad, rel=1e-7)


# ─── the most units ────────────────────────────────────────────────────────


@pytest.mark.parametrize("method, beside", [pytest.param(N_0, {"ac": AC, "cb": CB}, marks=pytest.mark.release_only), (N_1, TRIANGLE)], ids=["n_0", "n_1"])
def test_a_small_line_in_service_is_in_the_network(tmp_path_factory, method, beside) -> None:
    """A-B has 1 MW and could get any number of units.  Kept, it would hold P at a few MW (its angles tie those of A and B), so it is retired: P = 100, **6000**, in the dispatch
    after it too.  1e6 units, the most without a limit, would let the solve keep the unit and call the line out of the network."""
    link = {"existing": 1.0, "reactance": 0.1, "invest_method": "invest_retire_no_limit", "invest_cost": 1e6}
    ents, vals = _chain(link, 180.0, beside, method=method, x=0.01, size=1.0)
    vals = [v for v in vals if v[2] != "reduce_network_detail_method"]
    steps = _steps(tmp_path_factory, (ents, vals))
    assert _in_service(steps["inv"].solution) == {"p2020": 0.0} and _decided(steps["inv"], "v_divest_p") == {"p2020": 1.0}
    assert _cost(steps["inv"]) == pytest.approx(6000.0, abs=1e-2)
    assert _cost(steps["disp"]) == pytest.approx(6000.0, abs=1e-2)
    [most] = steps["inv"].flex_data.p_dc_line_most_units.frame["value"].to_list()
    assert 6283.0 < most < 13000.0


def test_more_capacity_than_a_line_can_carry_where_it_counts(tmp_path_factory) -> None:
    """A minimum of 100 units of 100 MW, more than the 1000 · 2π MW that the angles allow: the limits of the line count, not what it can carry."""
    link = {**RETIRABLE, "invest_method": "invest_retire_total", "invest_min_total": 10000.0, "invest_max_total": 20000.0, "retire_max_total": 100.0}
    step = _step(tmp_path_factory, _ac(link, 180.0, {"ac": AC, "cb": CB}, x=0.0))
    assert _in_service(step.solution) == {"p2020": 1.0} and _decided(step)["p2020"] >= 100.0
    assert step.flex_data.p_dc_line_most_units.frame["value"].to_list() == [pytest.approx(201.0)]


def test_units_far_too_small_are_named(tmp_path_factory, coded_log) -> None:
    """2π · 1000 MW in units of 10 kW."""
    link = {**RETIRABLE, "existing": 100.0, "invest_method": "invest_retire_no_limit", "invest_cost": 1e6}
    _step(tmp_path_factory, _ac(link, 180.0, {"ac": AC, "cb": CB}, x=0.0001, size=0.01))
    [warned] = _said(coded_log(), "W-0414")
    assert "link" in warned


@pytest.mark.parametrize("limits, method", [
    pytest.param(limits, method, marks=() if (name, method) in (("most_retired", N_0), ("least_capacity", N_1)) else pytest.mark.release_only, id=f"{name}-{method}")
    for name, limits in (("most_retired", {"invest_method": "retire_total", "retire_max_total": 50.0}),
                         ("least_capacity", {"invest_method": "cumulative_limits", "cumulative_min_capacity": 50.0, "cumulative_max_capacity": 100.0}))
    for method in (N_0, N_1)])
def test_a_line_that_cannot_go_is_always_in_the_network(tmp_path_factory, limits, method) -> None:
    """A-B has two circuits of 50 MW, of which one must stay: its row always holds, and the new line beside it is no further than A-B from being tied: M = 100, not the 200 of
    A-C-B."""
    ab = {**RETIRABLE, "existing": 2.0, "virtual_unitsize": 50.0, "lifetime_technical": 40.0, "invest_cost": 0.0, "discount_rate": 0.0, "fixed_cost": 1.0,
          "capacity_integrality_method": "integer", **limits}
    step = _step(tmp_path_factory, _ac(NEW, 180.0, {"ab": ("A", "B", ab), "ac": AC, "cb": CB}, x=3000.0, method=method))
    assert utf8(step.flex_data.dc_line_switched)["p"].to_list() == ["link"]
    assert _big_m(step) == [pytest.approx(100.0)]


# ─── one unit of a new line ────────────────────────────────────────────────


@pytest.mark.parametrize("left_out", ["dc_power_flow", "whole_units_dc_power_flow"])
def test_a_new_line_is_one_unit_without_the_power_flow(tmp_path_factory, left_out) -> None:
    """Load 400, a unit costs 100: 200 MW of each kind of way, 100 on A-B and 100 on A-C-B: 4000 + 10000 + 100.  More units would each save 3000."""
    step = _step(tmp_path_factory, _ac(NEW, 400.0, {"ac": AC, "cb": CB}, x=100.0, extra=[["solve", SOLVE, "reduce_network_detail_method", b64(left_out)]]))
    assert _decided(step) == {"p2020": pytest.approx(1.0, abs=1e-6)} and _flows(step)["gA"] == pytest.approx(200.0, abs=1e-3)
    assert _per_hour(step) == pytest.approx(14100.0, rel=1e-7)
    assert cstr_over(build(step.flex_data), "line_in_service_min") is None


def test_a_minimum_of_a_period_without_decisions_is_no_error(tmp_path_factory) -> None:
    """A minimum of two units in p2025, where no solve decides."""
    link = {**NEW, "invest_method": "cumulative_limits", "cumulative_max_capacity": by_index("period", {"p2020": 100.0, "p2025": 300.0}),
            "cumulative_min_capacity": by_index("period", {"p2020": 0.0, "p2025": 200.0})}
    step = _step(tmp_path_factory, _first_decides(link, {"ac": AC, "cb": CB}, x=100.0))
    assert _decided(step) == {"p2020": 1.0}


def test_a_minimum_of_the_total_above_one_unit(tmp_path_factory) -> None:
    """200 MW in all cannot be built as one unit of 100 MW that stays; a unit that ends its life is built twice."""
    link = {**NEW, "invest_method": "invest_total", "invest_min_total": 200.0, "invest_max_total": 300.0}
    with pytest.raises(FlexToolConfigError, match="link.*invest_min_total 200 MW.*one unit of 100 MW"):
        _step(tmp_path_factory, _ac(link, 180.0, {"ac": AC, "cb": CB}))
    loads = {"p2020": 100.0, "p2025": 100.0}
    step = _step(tmp_path_factory, _ac({**link, **ENDS}, 0.0, {"ac": AC, "cb": CB}, loads=loads))
    assert _decided(step) == {"p2020": 1.0, "p2025": 1.0}
    with pytest.raises(FlexToolConfigError, match="link.*invest_min_total 300 MW.*at most 2 times"):
        _step(tmp_path_factory, _ac({**link, **ENDS, "invest_min_total": 300.0}, 0.0, {"ac": AC, "cb": CB}, loads=loads))


def test_a_new_line_whose_limits_allow_more_is_named(tmp_path_factory, coded_log) -> None:
    one = {**_new_line(3001.0), "invest_method": "invest_total", "invest_max_total": 100.0}
    lines = {"ac": AC, "cb": CB, "c2": ("A", "B", one), "c3": ("A", "B", {**one, "invest_max_total": 200.0}), "old": ("A", "B", {**LINE, "reactance": 9.0})}
    _step(tmp_path_factory, _ac(NEW, 180.0, lines, x=3001.0))
    [noted] = _said(coded_log(), "W-0415")
    assert "2 cases" in noted and "c2" not in noted        # link and c3
