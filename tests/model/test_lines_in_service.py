"""AC lines (modelled with the DC power flow) in whole units: a line is in the network only when it has capacity
(``v_line_in_service``, ``engine/model/_dc_power_flow.py``).

Hand values, CUR per hour, in the model of ``test_whole_units``: gA at A costs 20 CUR/MWh, gB at B 50, the load is at B.  Every line has
100 MW and a reactance of 0.1 p.u. at base 100 (susceptance b = 1000 MW/rad) unless the test says otherwise.  P is the output of gA, X the
cost of one unit of the line A-B per hour in service.  M is the bound of |flow − b · angle difference| while a line is out.

**A new line A-B beside A-C-B**, load 180.  Out: P = 100, 2000 + 4000 = **6000**.  Built, 2/3 P flow on it: P = 150, 3000 + 1500 = **4500** + X:
built below X = 1500.  Out, A-C-B holds an angle difference of 0.1 + 0.1 rad: M = **200**.  With half of it P would be 50 without the line.

**A second line A-B beside the triangle**: out 4500; built, A-B and it take 0.4 P each and A-C-B 0.2 P: P = 180, 3600 + X, so built below X = 900.  M =
1000 · 0.1 = 100, the line beside it.  Relaxed at X = 1500: the line in service to the share y carries 100 y, so P = 150 + 100 y (up to 180); a MW saves 30 and
costs 15: y = 0.3, 3600 + 450 = **4050**.

**A new area**: B-C exists, A is alone, load 180 at C, where gC costs 50.  c1 is A-B at X = 1000, c2 A-C at 2000.  c1 alone: P = 100, 6000 + 1000 =
**7000**; c2 alone 8000; both: P = 150 (A-C has 2/3), 4500 + 3000 = 7500.  M = 1000 · (0.1 through B-C + 0.1 through the other line) = 200.

**A linear line beside a whole one**: A-C exists, C-B is a new *linear* line of at most 100 MW at 1000, A-B whole.  Only C-B: 6000 + 1000 = **7000**.
Both: P = 150, C-B 50 MW: 4500 + 500 + X.  M of A-B = 1000 · (0.1 + 0.1) with the most that C-B can get.
"""
from __future__ import annotations

import copy

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._lp_rows import assert_same_lp
from tests.engine._unit_db import FLEXTOOL_ROOT, RunCache, b64, build, cstr_over, unitsize, utf8
from tests.model._n_1_db import SOLVE, dc_model
from tests.model.test_whole_units import CAN_BUILD, ENDS, _decided, _from_a, _model, _per_hour

pytestmark = pytest.mark.solver

_RUNS = RunCache()
LINE = {"existing": 100.0, "reactance": 0.1}
AC, CB, AB = ("A", "C", LINE), ("C", "B", LINE), ("A", "B", LINE)
NEW = {**CAN_BUILD, "reactance": 0.1}
RETIRABLE = {"existing": 1.0, "invest_method": "retire_no_limit", "reactance": 0.1}
RELAXED = [["solve", SOLVE, "reduce_network_detail_method", b64("whole_units")]]


def _new_line(x: float, **values) -> dict:
    """The parameters of a new line of 100 MW that costs *x* per hour."""
    return {**NEW, "virtual_unitsize": 100.0, "fixed_cost": 0.0876 * x, "invest_cost": 0.0, "discount_rate": 0.0,
            "lifetime_technical": 40.0, "capacity_integrality_method": "integer", **values}


def _ac(link: dict, load: float, lines: dict, *, method: str = "dc_power_flow_n_0", **kwargs) -> tuple[list, list]:
    kwargs = {"size": 100.0, **kwargs}
    return _model(link, load, lines=lines, method=method, **kwargs)


def _steps(tmp_path_factory, model: tuple[list, list]) -> dict:
    return _RUNS.get(tmp_path_factory, alt="lis", base_chain=["init"], entities=model[0], values=model[1])[0]


def _step(tmp_path_factory, model: tuple[list, list]):
    return next(iter(_steps(tmp_path_factory, model).values()))


def _flows(step) -> dict[str, float]:
    """``{line: MW}`` in the first step, from the first node of the line to the second."""
    out: dict[str, float] = {}
    for family, sign in (("v_flow", 1.0), ("v_flow_back", -1.0)):
        for p, v in utf8(step.solution.value(family)).filter(pl.col("t") == "t0001").select("p", "value").iter_rows():
            out[p] = out.get(p, 0.0) + sign * v * unitsize(step, p)
    return out


def _in_service(solution, line: str = "link") -> dict[str, float]:
    frame = utf8(solution.value("v_line_in_service")).filter(pl.col("p") == line)
    return dict(frame.sort("d").select("d", "value").iter_rows())


def _big_m(step, line: str = "link") -> list[float]:
    """The values of M of the line in the steps of the solve, each once."""
    return sorted(set(utf8(step.flex_data.p_dc_line_big_m.frame).filter(pl.col("p") == line)["value"].to_list()))


def _solved_with(step, share_of_m: float):
    """The cost per hour of the solve *step* with M times *share_of_m*."""
    data = copy.copy(step.flex_data)
    data.p_dc_line_big_m = data.p_dc_line_big_m * share_of_m
    solution = build(data).solve(options={"mip_rel_gap": 0.0})
    assert solution.optimal
    return solution.obj / (5.0 * 8760.0)


@pytest.mark.parametrize("x, built, cost, flows", [(1400.0, 1.0, 5900.0, (100.0, 50.0)), (1600.0, 0.0, 6000.0, (0.0, 100.0))],
                         ids=["built", "not_built"])
def test_a_new_line(tmp_path_factory, x, built, cost, flows) -> None:
    step = _step(tmp_path_factory, _ac(NEW, 180.0, {"ac": AC, "cb": CB}, x=x))
    assert _decided(step) == _in_service(step.solution) == {"p2020": built}
    assert _per_hour(step) == pytest.approx(cost, rel=1e-7)
    on = _flows(step)
    assert (on["link"], on["ac"], on["cb"]) == tuple(pytest.approx(v, abs=1e-4) for v in (*flows, flows[1]))
    assert _big_m(step) == [pytest.approx(200.0)]
    assert set(cstr_over(build(step.flex_data), "dc_flow_eq")["p"].to_list()) == {"ac", "cb"}


def test_the_bound_is_reached(tmp_path_factory) -> None:
    """X = 1600: with half of M the line that is out keeps A-C-B at 50 MW, 7500, and building looks better (6100)."""
    step = _step(tmp_path_factory, _ac(NEW, 180.0, {"ac": AC, "cb": CB}, x=1600.0))
    assert _solved_with(step, 1.0) == pytest.approx(6000.0, rel=1e-7)
    assert _solved_with(step, 0.5) == pytest.approx(6100.0, rel=1e-7)


@pytest.mark.parametrize("x, built, cost", [(800.0, 1.0, 4400.0), (1400.0, 0.0, 4500.0)], ids=["built", "not_built"])
def test_a_second_line(tmp_path_factory, x, built, cost) -> None:
    step = _step(tmp_path_factory, _ac(NEW, 180.0, {"ab": AB, "ac": AC, "cb": CB}, x=x))
    assert _decided(step) == {"p2020": built}
    assert _per_hour(step) == pytest.approx(cost, rel=1e-7)
    assert _big_m(step) == [pytest.approx(100.0)]


def test_a_second_line_relaxed(tmp_path_factory) -> None:
    beside = {"ab": AB, "ac": AC, "cb": CB}
    assert _per_hour(_step(tmp_path_factory, _ac(NEW, 180.0, beside, x=1500.0))) == pytest.approx(4500.0, rel=1e-7)
    step = _step(tmp_path_factory, _ac(NEW, 180.0, beside, x=1500.0, extra=RELAXED))
    assert _decided(step) == _in_service(step.solution) == {"p2020": pytest.approx(0.3, abs=1e-6)}
    assert _per_hour(step) == pytest.approx(4050.0, rel=1e-7)


@pytest.mark.parametrize("link, loads, built, in_service, cost", [
    (NEW, (100.0, 180.0), [0.0, 1.0], [0.0, 1.0], 2000.0 + 5500.0),
    ({**NEW, **ENDS}, (180.0, 180.0), [1.0, 1.0], [1.0, 1.0], 11000.0),
    pytest.param(NEW, (180.0, 180.0), [1.0, 0.0], [1.0, 1.0], 11000.0, marks=pytest.mark.release_only),
], ids=["later", "built_twice", "kept"])
def test_two_periods(tmp_path_factory, link, loads, built, in_service, cost) -> None:
    by_period = dict(zip(("p2020", "p2025"), loads))
    step = _step(tmp_path_factory, _ac(link, 0.0, {"ac": AC, "cb": CB}, loads=by_period))
    assert list(_decided(step).values()) == built
    assert list(_in_service(step.solution).values()) == in_service
    assert 2.0 * _per_hour(step, 2) == pytest.approx(cost, rel=1e-7)


def test_a_new_area(tmp_path_factory) -> None:
    ents, vals = _ac(NEW, 0.0, {"c2": ("A", "C", _new_line(2000.0)), "cb": CB})
    ents += [["unit", "gC", None], ["unit__outputNode", ["gC", "C"], None]]
    vals += [["node", "C", "inflow", b64(-180.0)], ["unit", "gC", "existing", b64(400.0)], ["unit", "gC", "conversion_method", b64("none")],
             ["unit__outputNode", ["gC", "C"], "other_operational_cost", b64(50.0)]]
    step = _step(tmp_path_factory, (ents, vals))
    assert _in_service(step.solution) == {"p2020": 1.0} and _in_service(step.solution, "c2") == {"p2020": 0.0}
    assert _per_hour(step) == pytest.approx(7000.0, rel=1e-7)
    assert _big_m(step) == _big_m(step, "c2") == [pytest.approx(200.0)]
    assert _solved_with(step, 0.5) == pytest.approx(7500.0, rel=1e-7)
    assert utf8(step.flex_data.node_reference_angle).rows() == [("A", "p2020")]


def test_a_line_that_is_the_only_way_to_an_area_floats_until_it_is_built(tmp_path_factory) -> None:
    """A-B alone joins A to the rest: no other line gives its nodes an angle difference, so M is 0 and nothing depends on it.  Load 80:
    1600 + X built, 4000 not."""
    for x, cost in ((2000.0, 3600.0), (3000.0, 4000.0)):
        step = _step(tmp_path_factory, _ac(NEW, 80.0, {"cb": CB}, x=x))
        assert _per_hour(step) == pytest.approx(cost, rel=1e-7)
        assert _big_m(step) == [0.0]


@pytest.mark.parametrize("f, retired, cost", [(1400.0, 0.0, 4400.0), (1600.0, 1.0, 4500.0)], ids=["kept", "retired"])
def test_a_line_that_can_be_retired(tmp_path_factory, f, retired, cost) -> None:
    """A-B exists, load 150: kept, P = 150: 3000 + F; retired, P = 100 over A-C-B: 4500.  The objective has F of what exists as a saving."""
    step = _step(tmp_path_factory, _ac(RETIRABLE, 150.0, {"ac": AC, "cb": CB}, x=f))
    assert _decided(step, "v_divest_p") == {"p2020": retired} and _in_service(step.solution) == {"p2020": 1.0 - retired}
    assert _per_hour(step) + f == pytest.approx(cost, rel=1e-7)


def test_circuits_that_can_be_retired(tmp_path_factory) -> None:
    """Two circuits of 50 MW, 500 for both, load 120: A-B carries 80 MW, so both stay, 2400 + 500; any size: 20 MW go, 2400 + 400."""
    link = {**RETIRABLE, "existing": 2.0}
    for integer, retired, cost in ((True, 0.0, 2900.0), (False, 0.4, 2800.0)):
        step = _step(tmp_path_factory, _ac(link, 120.0, {"ac": AC, "cb": CB}, x=250.0, size=50.0, integer=integer))
        assert _decided(step, "v_divest_p") == {"p2020": pytest.approx(retired, abs=1e-6)}
        assert _per_hour(step) + 500.0 == pytest.approx(cost, rel=1e-7)


@pytest.mark.parametrize("extend, cost, flow", [(10.0, 4000.0, 150.0), (20.0, 4500.0, 100.0)], ids=["extended", "ends"])
def test_a_line_that_can_be_extended(tmp_path_factory, extend, cost, flow) -> None:
    """A-B ends its life with the first period, load 150 in both: 3000 in the first.  Kept at 10 CUR/MW per hour: 3000 + 1000; at 20 it would be
    5000, and A-C-B alone carries 100: 4500.  1 CUR/MW per hour over 5 years is 43.8 CUR/kW."""
    link = {**ENDS, "existing": 1.0, "reactance": 0.1, "life_extension_cost": extend * 43.8, "life_extension_years": 5.0}
    step = _step(tmp_path_factory, _ac(link, 0.0, {"ac": AC, "cb": CB}, x=0.0, loads={"p2020": 150.0, "p2025": 150.0}))
    assert 2.0 * _per_hour(step, 2) == pytest.approx(3000.0 + cost, rel=1e-7)
    assert _from_a(step) == {"p2020": pytest.approx(150.0, abs=1e-4), "p2025": pytest.approx(flow, abs=1e-4)}
    assert _in_service(step.solution) == {"p2025": 1.0 if flow == 150.0 else 0.0}       # in p2020 it exists


@pytest.mark.release_only
def test_a_linear_line_is_as_before(tmp_path_factory) -> None:
    """Until it is built it holds the angles of A and B equal: 9000.  A MW on it lets 1.5 MW flow, worth 45: built below X = 4500."""
    limited = {**NEW, "invest_method": "invest_total", "invest_max_total": 100.0}
    for x, cost in ((1600.0, 6100.0), (4600.0, 9000.0)):
        step = _step(tmp_path_factory, _ac(limited, 180.0, {"ac": AC, "cb": CB}, x=x, integer=False))
        assert _per_hour(step) == pytest.approx(cost, rel=1e-7)
        assert step.flex_data.dc_line_switched is None and step.flex_data.p_dc_line_big_m is None


@pytest.mark.parametrize("x, built, cost", [(1900.0, 1.0, 6900.0), (2100.0, 0.0, 7000.0)], ids=["both", "only_linear"])
def test_a_whole_line_beside_a_linear_one(tmp_path_factory, x, built, cost) -> None:
    linear = {**_new_line(1000.0), "capacity_integrality_method": "linear", "invest_method": "invest_total", "invest_max_total": 100.0}
    step = _step(tmp_path_factory, _ac(NEW, 180.0, {"ac": AC, "cb": ("C", "B", linear)}, x=x))
    assert _in_service(step.solution) == {"p2020": built}
    assert _per_hour(step) == pytest.approx(cost, rel=1e-7)
    assert _big_m(step) == [pytest.approx(200.0)]
    if not built:
        assert _solved_with(step, 0.5) == pytest.approx(7100.0, rel=1e-7)


def test_a_new_line_is_one_unit(tmp_path_factory) -> None:
    """Load 300 beside A-C-B, no limit, free of charge: one unit, whose reactance is given: P = 150, 3000 + 7500.  With integers relaxed too."""
    for extra in ([], RELAXED):
        step = _step(tmp_path_factory, _ac(NEW, 300.0, {"ac": AC, "cb": CB}, x=0.0, extra=extra))
        assert _decided(step) == {"p2020": pytest.approx(1.0, abs=1e-6)}
        assert _per_hour(step) == pytest.approx(10500.0, rel=1e-7)


@pytest.mark.parametrize("limit", ["invest_min_period", "cumulative_min_capacity"])
def test_a_new_line_that_must_have_two_units_is_an_error(tmp_path_factory, limit) -> None:
    link = {**NEW, limit: 150.0, limit.replace("_min_", "_max_"): 300.0,
            "invest_method": "invest_period" if "period" in limit else "cumulative_limits"}
    with pytest.raises(FlexToolConfigError, match=f"link.*{limit} 150 MW.*one unit"):
        _step(tmp_path_factory, _ac(link, 180.0, {"ac": AC, "cb": CB}))


def test_a_line_out_of_service_in_a_step(tmp_path_factory) -> None:
    """The line A-B beside A-C-B is built (X = 100).  In the second step its ``availability`` is 0: P = 100 over A-C-B, 6000 + X, in the first 4500 + X.
    In a step without A-C, B is an area that only the new line joins to A: M is 0 there, and P = 100 on A-B: 6000."""
    def on(first: float, second: float) -> list:
        return b64({"index_type": "str", "index_name": "time", "data": [["t0001", first], ["t0002", second]]}, "map")

    step = _step(tmp_path_factory, _ac({**NEW, "availability": on(1.0, 0.0)}, 180.0, {"ac": AC, "cb": CB}, x=100.0))
    assert _per_hour(step) == pytest.approx((4500.0 + 6000.0) / 2 + 100.0, rel=1e-7)
    assert _big_m(step) == [pytest.approx(200.0)]
    step = _step(tmp_path_factory, _ac(NEW, 180.0, {"ac": ("A", "C", {**LINE, "availability": on(1.0, 0.0)}), "cb": CB}, x=100.0))
    assert _per_hour(step) == pytest.approx((4500.0 + 6000.0) / 2 + 100.0, rel=1e-7)
    assert _big_m(step) == [0.0, pytest.approx(200.0)]


def test_a_rating_above_the_capacity_is_in_the_bound(tmp_path_factory) -> None:
    """``availability`` 1.2 on A-C and C-B: 120 MW and 0.24 rad.  X = 1600, not built: 2400 + 3000 = 5400."""
    more = {**LINE, "availability": 1.2}
    step = _step(tmp_path_factory, _ac(NEW, 180.0, {"ac": ("A", "C", more), "cb": ("C", "B", more)}, x=1600.0))
    assert _big_m(step) == [pytest.approx(240.0)]
    assert _per_hour(step) == pytest.approx(5400.0, rel=1e-7)


@pytest.mark.parametrize("x, cost", [(1400.0, 5900.0), pytest.param(1600.0, 6000.0, marks=pytest.mark.release_only)], ids=["built", "not_built"])
def test_nodes_that_balance_over_two_steps(tmp_path_factory, x, cost) -> None:
    """One flow and one angle for both steps, one pair of rows with the mean of M.  The steps are alike, so the values are those of one step."""
    ents, vals = _ac(NEW, 180.0, {"ac": AC, "cb": CB}, x=x)
    ents += [["group", "slow", None], *(["group__node", ["slow", n], None] for n in "ABC")]
    step = _step(tmp_path_factory, (ents, [*vals, ["group", "slow", "new_stepduration", b64(2.0)]]))
    assert _per_hour(step) == pytest.approx(cost, rel=1e-7)
    problem = build(step.flex_data)
    for side in ("max", "min"):
        assert cstr_over(problem, f"dc_flow_switched_{side}_coarse").height == 1 and cstr_over(problem, f"dc_flow_switched_{side}") is None


def test_each_forecast_has_its_own_lines(tmp_path_factory) -> None:
    """Load 180 at B and wind there: 40 MW in the forecast *high*, 20 and then 10 in *low*.  The line saves 30 for each MW of the load left above 100, up to 150: 1200
    in *high*, 1500 in *low*.  At X = 1350 it is built in *low* only."""
    beside = {"link": ("A", "B", _new_line(1350.0)), "ac": AC, "cb": CB}
    ents, vals = dc_model(beside, 180.0, method="dc_power_flow_n_0")
    ents += [["unit", "wB", None], ["unit__outputNode", ["wB", "B"], None], ["unit__node__profile", ["wB", "B", "wprof"], None],
             ["group__unit", ["stoch_g", "wB"], None]]
    vals = [v for v in vals if v[0] != "timeset"] + [
        ["unit", "wB", "existing", b64(100.0)], ["unit", "wB", "conversion_method", b64("none")],
        ["unit__node__profile", ["wB", "B", "wprof"], "profile_method", b64("upper_limit")], ["solve", "stoch_2p_inv", "solver_mip_gap", b64(0.0)]]
    steps = _RUNS.get(tmp_path_factory, alt="lis_fan", base_chain=["init", "base", "stoch", "recourse"], entities=ents, values=vals,
                      fixture_json=FLEXTOOL_ROOT / "tests" / "fixtures" / "stoch_two_period_invest.json")[0]
    in_service = _in_service(next(iter(steps.values())).solution)
    assert in_service == {"p2035_high": 0.0, "p2035_low": 1.0, "p2040_high": 0.0, "p2040_low": 1.0}


def test_without_the_power_flow_only_the_units_are_whole(tmp_path_factory) -> None:
    """``reduce_network_detail_method`` *dc_power_flow*, X = 2900: A-B as a plain connection saves 80 · 30 = 2400: not built, 2000 + 4000."""
    extra = [["solve", SOLVE, "reduce_network_detail_method", b64("dc_power_flow")]]
    step = _step(tmp_path_factory, _ac(NEW, 180.0, {"ac": AC, "cb": CB}, x=2900.0, extra=extra))
    assert _decided(step) == {"p2020": 0.0} and "v_line_in_service" not in step.solution._vars
    assert _per_hour(step) == pytest.approx(6000.0, rel=1e-7)


# ─── an investment solve and a dispatch solve after it ─────────────────────


def _chain(link: dict, load: float, lines: dict, *, method: str, extra=(), **kwargs) -> tuple[list, list]:
    """The solve ``inv`` without N-1 security decides the line, ``disp`` dispatches the same period."""
    ents, vals = _ac(link, load, lines, method=method, solves=("inv", "disp"), extra=extra, **kwargs)
    vals = [v for v in vals if not (v[1] == "disp" and v[2] in ("invest_periods", "realized_invest_periods"))
            and not (v[1] == "inv" and v[2] == "realized_periods")]
    return ents, vals + [["solve", "inv", "reduce_network_detail_method", b64("n_1")]]


def _cost(step) -> float:
    """The cost of the units per hour."""
    size = unitsize(step, "gA")
    flows = {p: v * size for p, t, v in utf8(step.solution.value("v_flow")).select("p", "t", "value").iter_rows() if t == "t0001"}
    return 20.0 * flows["gA"] + 50.0 * flows["gB"]


UNIT_COMMITMENT = [["unit", "gA", "startup_method", b64("integer")], ["unit", "gA", "min_load", b64(0.1)]]


@pytest.mark.parametrize("method, x, extra, built, p, cost", [
    ("dc_power_flow_n_0", 1000.0, [], 0.3, 45.0, 900.0),
    pytest.param("dc_power_flow_n_1", 1000.0, [], 0.3, 30.0, 1350.0, marks=pytest.mark.release_only),
    ("dc_power_flow_n_1", 1000.0, UNIT_COMMITMENT, 0.3, 0.0, 2250.0),
    ("dc_power_flow_n_1", 5000.0, [], 0.0, 45.0, 900.0),
], ids=["n_0", "n_1", "n_1_unit_commitment", "not_built"])
def test_linear_investments_and_a_dispatch(tmp_path_factory, method, x, extra, built, p, cost) -> None:
    """*linear*, load 45.  X = 1000: 30 MW on A-B, 15 over A-C-B; with N-1 security all of P must fit on A-B: 30; gA (400 MW) cannot run
    below 40.  X = 5000: nothing is built and nothing flows (2250), but in the dispatch the line is no part of the network."""
    steps = _steps(tmp_path_factory, _chain(NEW, 45.0, {"ac": AC, "cb": CB}, method=method, x=x, integer=False, extra=extra))
    assert _decided(steps["inv"]) == {"p2020": pytest.approx(built, abs=1e-6)}
    assert _cost(steps["inv"]) == pytest.approx(900.0 if built else 2250.0, abs=1e-3)
    assert _flows(steps["disp"])["gA"] == pytest.approx(p, abs=1e-4)
    assert _cost(steps["disp"]) == pytest.approx(cost, abs=1e-2)
    in_network = set(utf8(steps["disp"].flex_data.dc_line_period)["p"].to_list())
    assert in_network == ({"link", "ac", "cb"} if built else {"ac", "cb"})


@pytest.mark.parametrize("x, p, prices", [(1400.0, 150.0, (20.0, 35.0, 50.0)), pytest.param(1600.0, 100.0, (20.0, None, 50.0), marks=pytest.mark.release_only)], ids=["built", "not_built"])
def test_whole_investments_and_a_dispatch(tmp_path_factory, x, p, prices) -> None:
    """The dispatch has the flows of the investment solve.  Built, A-B is full: a MW more at C comes half from each side, 35 CUR/MWh; not built, A-C and C-B
    are both full, and the price at C is anything between.  The investment solve has the same prices: the line is there or not, and its cost is in none of them."""
    steps = _steps(tmp_path_factory, _chain(NEW, 180.0, {"ac": AC, "cb": CB}, method="dc_power_flow_n_0", x=x))
    inv, disp = _flows(steps["inv"]), _flows(steps["disp"])
    assert disp["gA"] == pytest.approx(p, abs=1e-4)
    assert {k: v for k, v in inv.items()} == {k: pytest.approx(disp[k], abs=1e-4) for k in disp}
    for name in ("inv", "disp"):
        duals = utf8(steps[name].solution.dual("nodeBalance_eq")).filter(pl.col("t") == "t0001")
        at = dict(duals.select("n", pl.col("dual").cast(pl.Float64)).iter_rows())
        scale = 50.0 / at["B"]
        for n, price in zip("ABC", (prices[0], prices[2], prices[1])):
            if price is not None:
                assert at[n] * scale == pytest.approx(price, rel=1e-6), (name, n)


def test_a_line_of_any_size_keeps_its_one_unit_beside_whole_start_ups(tmp_path_factory) -> None:
    """gA starts whole, so the solve has integers, but leaves out whole units of lines.  300 MW at B and a cheap line A-B: it carries twice the flow of A-C-B, so two units would bring all of the 300 MW.
    The reactance is that of one, so one unit is the most, also in the solve with the integers fixed."""
    whole = [["unit", "gA", "startup_method", b64("integer")], ["unit", "gA", "min_load", b64(0.01)]]
    step = _step(tmp_path_factory, _ac(NEW, 300.0, {"ac": AC, "cb": CB}, x=100.0, extra=[*RELAXED, *whole]))
    assert step.solution.fixed_integers == {"v_online_integer"}
    assert _decided(step) == {"p2020": pytest.approx(1.0, abs=1e-6)}


def test_a_solve_after_one_that_built_the_line(tmp_path_factory) -> None:
    """s1 builds A-B for a load of 180, s2 can build again and finds it there: it is an ordinary line, and one unit is the most."""
    steps = _steps(tmp_path_factory, _ac(NEW, 0.0, {"ac": AC, "cb": CB}, x=1000.0, loads={"p2020": 180.0, "p2025": 300.0}, solves=("s1", "s2")))
    assert _decided(steps["s1"]) == {"p2020": 1.0} and _decided(steps["s2"]) == {"p2025": 0.0}
    assert _from_a(steps["s2"]) == {"p2025": pytest.approx(150.0, abs=1e-4)}
    assert steps["s2"].flex_data.dc_line_switched is None


# ─── what FlexTool says about it ───────────────────────────────────────────


def _said(log: str, code: str) -> list[str]:
    """The console lines with the *code*."""
    return [line for line in log.splitlines() if f"[{code}]" in line]


def test_the_warning_names_linear_lines_only(tmp_path_factory, coded_log) -> None:
    lines = {"ac": AC, "cb": CB, "c2": ("A", "B", {**_new_line(5000.0), "capacity_integrality_method": "linear"})}
    _step(tmp_path_factory, _ac(NEW, 180.0, lines, x=1401.0))
    [warned] = _said(coded_log(), "W-0405")
    assert "c2" in warned and "link" not in warned


def test_a_line_with_little_capacity_left_is_named(tmp_path_factory, coded_log) -> None:
    """0.5 MW are the most that can be built, half a percent of a unit; the dispatch has the line in its network."""
    small = {**NEW, "invest_method": "invest_total", "invest_max_total": 0.5}
    steps = _steps(tmp_path_factory, _chain(small, 45.0, {"ac": AC, "cb": CB}, method="dc_power_flow_n_0", x=1000.0, integer=False))
    assert "link" in utf8(steps["disp"].flex_data.dc_line_period)["p"].to_list()
    [noted] = _said(coded_log(), "W-0413")
    assert "link" in noted


@pytest.mark.release_only
def test_whole_units_without_a_decision_change_nothing(tmp_path_factory) -> None:
    """*integer* on a line whose capacity no solve decides changes nothing."""
    fixed = {**LINE, "existing": 1.0, "virtual_unitsize": 100.0, "invest_method": "not_allowed"}
    twins = [_step(tmp_path_factory, _ac(NEW, 180.0, {"ac": ("A", "C", {**fixed, "capacity_integrality_method": method}), "cb": CB},
                                         x=1400.0)) for method in ("linear", "integer")]
    assert_same_lp(*twins)
