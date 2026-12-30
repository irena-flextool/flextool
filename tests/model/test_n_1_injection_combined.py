"""N-1 security with outages of units, together with what else limits a unit or its reserve: ramps, profiles, a minimum output, retirement,
several groups on one network, and the reduced levels of detail.

Hand values, per hour, of the town of ``test_n_1_injection`` (U 10, L 60, R1 and R2 40 CUR/MWh; of an import i_B from B and i_C from C ab, 40 MW, carries
2/3 i_B + 1/3 i_C; without anything else U = 85, L = 15).

* **profile**: R1 can give 30 % of its 100 MW, output and reserve together: i_B = 30, i_C = 50: U = 80, L = 20.
* **ramp**: R2 (50 MW) can raise its output by 30 MW in an hour.  Its reserve is on top of the output of the hour before.  An output of p in the first hour
  lets it hold 30 + p in the second.  In the first i_C = p + 30 and i_B = 45 − p/2 after the outage: U = 75 − p/2 and L = 25 − p/2, 5 CUR more for each MW
  of p.  In the second each MW more of i_C lets U give 1/2 MW more in place of L: 25 CUR less.  So p = 20, all that R2 has beside its reserve: U = 65,
  L = 15, R2 = 20, and then U = 85, L = 15.
* **a full subunit**: 4 × 25 MW with *integer* start-ups at 5 CUR/MW (500 for the plant), demands of 80, 30 and 80 MW.  The import is 30 MW (ab, ac 15) and 20 in the second hour, in which
  these lines are at two thirds.  A full subunit, 25 MW, fits in hours 1 and 3: all 80 MW from U.  In hour 2 it does not.  *full_subunit_when_online*: U stops.  10 MW come over the lines (one of
  them alone must be able to carry it) and L gives 20: 1600 instead of 300, and 500 for the start, less than 5 MW of overload or shortfall (3333 CUR/MWh at least).  *full_subunit_always*: stopping does not help, U = 30.
  *exact_subunit*: U ≤ 20.
* **retirement**: a fixed cost of 1 CUR/kW a year on U, which the solve can retire: it keeps the 85 MW that can be replaced.
* **three groups**: A and B in one N-1 group, A and C in another, B and C in a third, each with its line, and its own penalty.  U is in the lists of the first two.  The line cb is
  in a group without U, so it is not protected against its outage; it is not what limits the import: 85.
* **levels of detail**: U is 2 × 50 MW with *integer* start-ups, ab and ac 10 MW: U = 20 (one unit gives all of it).  Without integers a full subunit of 50 MW must be replaced, whatever U
  gives, and only 20 can come: U = 100, and an overload is paid for.  Without N-1 security, and without the DC power flow: 100.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._unit_db import b64, unitsize, utf8
from tests.model._n_1_db import SOLVE, STEPS, by_index, names
from tests.model.test_n_1_injection import INTEGER, Model, _assert_mw, _mw, _overload, _plant, _solve, _town

pytestmark = pytest.mark.solver


def _each(*values: float) -> dict[str, object]:
    return {f"t{i:04d}": pytest.approx(v, abs=1e-4) for i, v in enumerate(values, start=1)}


def _without_net(model: Model) -> Model:
    """The *model* with a group for each line in the place of the group ``net``."""
    model.entities = [e for e in model.entities if e[1] != "net" and e[1][0] != "net"]
    model.values = [v for v in model.values if v[1] != "net"]
    for group, nodes, penalty in (("net1", "AB", 5000.0), ("net2", "AC", 6000.0), ("net3", "BC", 7000.0)):
        model.add("group", group, transfer_method="dc_power_flow_n_1", penalty_n_1_overload=penalty)
        for n in nodes:
            model.add("group__node", [group, n])
    return model


def test_a_profile_limits_what_can_come(tmp_path_factory) -> None:
    model = _town().add("profile", "wind", profile=0.3).add("unit__node__profile", ["R1", "B", "wind"], profile_method="upper_limit")
    _assert_mw(_solve(tmp_path_factory, "comb_profile", model), U=80.0, L=20.0)


def test_a_ramp_limits_what_can_come(tmp_path_factory) -> None:
    model = _town()
    model.values += [["unit__outputNode", ["R2", "C"], "ramp_method", b64("ramp_limit")], ["unit__outputNode", ["R2", "C"], "ramp_speed_up", b64(0.01)]]
    step = _solve(tmp_path_factory, "comb_ramp", model)
    assert [_mw(step, name) for name in ("U", "L", "R2")] == [_each(65.0, 85.0), _each(15.0, 15.0), _each(20.0, 0.0)]


@pytest.mark.parametrize("method, second, rest", [
    ("full_subunit_when_online", 0.0, 20.0), pytest.param("full_subunit_always", 30.0, 0.0, marks=pytest.mark.release_only), ("exact_subunit", 20.0, 10.0)])
def test_a_full_subunit_must_be_replaced(tmp_path_factory, method, second, rest) -> None:
    plant = {"mw": 4.0, "virtual_unitsize": 25.0, "startup_method": "integer", "startup_cost": 5.0, "large_failure_method": method}
    model = _town(plant=plant, ab=15.0, ac=15.0, cb=100.0, demand={"A": by_index("time", dict(zip(("t0001", "t0002", "t0003"), (-80.0, -30.0, -80.0))))})
    model.values = [v for v in model.values if v[0] != "timeset"]
    model.values += [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 3.0]]}, "map")]] + [
        ["connection", line, "availability", by_index("time", {"t0001": 1.0, "t0002": 2.0 / 3.0, "t0003": 1.0})] for line in ("ab", "ac")]
    step = _solve(tmp_path_factory, f"comb_{method}", model, ["solve", SOLVE, "solver_mip_gap", b64(0.0)])
    assert [_mw(step, name) for name in ("U", "L")] == [_each(80.0, second, 80.0), _each(0.0, rest, 0.0)]


def test_a_failing_unit_that_the_solve_retires(tmp_path_factory) -> None:
    model = _town()
    model.values += [["unit", "U", name, b64(value)] for name, value in (("invest_method", "retire_no_limit"), ("fixed_cost", 1.0), ("lifetime_technical", 20.0))]
    step = _solve(tmp_path_factory, "comb_retired", model, ["solve", SOLVE, "invest_periods", names(["p2020"])],
                  ["solve", SOLVE, "realized_invest_periods", names(["p2020"])])
    _assert_mw(step, U=85.0, L=15.0)
    [retired] = utf8(step.solution.value("v_divest_p")).filter(pl.col("p") == "U")["value"].to_list()
    assert retired * unitsize(step, "U") == pytest.approx(15.0, abs=1e-4)


def test_several_groups_on_one_network(tmp_path_factory) -> None:
    step = _solve(tmp_path_factory, "comb_groups", _without_net(_town()))
    _assert_mw(step, U=85.0, L=15.0)
    assert _overload(step) == {} and step.flex_data.n_1_injection["o"].to_list() == ["U (fast up)"]
    lines = step.flex_data.n_1_injection_line["p"].cast(pl.Utf8).sort().to_list()
    assert lines == ["ab", "ac"]


@pytest.mark.parametrize("parameter, value, output", [
    ("reduce_unit_detail_method", "none", 20.0), ("reduce_unit_detail_method", "integers", 100.0),
    pytest.param("reduce_unit_detail_method", "online", 100.0, marks=pytest.mark.release_only),
    ("reduce_network_detail_method", "n_1", 100.0), pytest.param("reduce_network_detail_method", "dc_power_flow", 100.0, marks=pytest.mark.release_only)])
def test_levels_of_detail(tmp_path_factory, parameter, value, output) -> None:
    step = _solve(tmp_path_factory, f"comb_{parameter[7:11]}_{value}", _plant(INTEGER, 0.0, 10.0), ["solve", SOLVE, parameter, b64(value)],
                  ["solve", SOLVE, "solver_mip_gap", b64(0.0)])
    _assert_mw(step, steps=STEPS, U=output, L=100.0 - output)
    if value != "dc_power_flow" and value != "n_1":
        assert bool(_overload(step)) == (value != "none")
