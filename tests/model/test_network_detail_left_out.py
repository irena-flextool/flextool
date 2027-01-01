"""Every value of ``solve.reduce_network_detail_method``, alone and beside ``reduce_unit_detail_method``: the first is about the network (whole
units of connections, N-1 security, DC power flow), the second about operation (integer start-ups, *exclusive_mip*, failure methods), and neither touches the other.

Hand values, CUR per hour, in the model of ``test_lines_in_service_n_1``: lines A-B, A-C and C-B of 100 MW with equal reactances, a new line A-B of one
unit of 100 MW for X = 1600, the load of 230 MW at B, gA at A costs 20 CUR/MWh, gB at B 50.  With P from gA and y units of the line the cost is
11500 - 30 P + 1600 y.

* *none*: without the line all of P is on A-C-B after the outage of A-B: P = 100, **8500**.  With it P = 150 (two thirds are on the other line A-B after the
  outage of one): 8600.
* *whole_units*: after the outage of A-B, 100 MW on A-C-B and 100 y on the line.  The open line would carry 2 · 100, and that less its flow is at most 300 (1 - y): 200 - 100 y
  <= 300 - 300 y, so y <= 0.5, P = 150, where the outage of the new line holds it too: **7800**.
* *n_1*: without the line P = 150 (A-B is full), 7000; with it P = 230 (0.4 P on each line A-B): **6200**.
* *whole_units_n_1*: P = 150 + 100 y: y = 0.8, **5880**.
* *dc_power_flow*: 200 MW without the line, **5500**; with it 6200.
* *whole_units_dc_power_flow*: P = 200 + 100 y: y = 0.3, **5080**.

**Start-ups**: the node D has nothing to do with the network: load 30, uD of one unit of 100 MW at 20 CUR/MWh with *integer* start-ups and a minimum load of 50 MW, vD at 50.
uD cannot run below 50 MW: **1500**.  Where units are online in part, or none are counted: **600**.

**A line built in part, then a solve in whole units.**  No N-1 security.  A-C and C-B of 30 MW, load 90 at B, gA at 20, gB at 50, a new line q A-B of one unit of 100 MW for 1000.  A solve
without whole units (p2020) builds 0.6 units: each saves 30 CUR/MWh on 60 MW.  The next one (p2025) could only add a whole unit, 1.6 in all, but a new AC line has one at most.  So q keeps 60 MW,
and a minimum of 100 MW there cannot be met.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.solve._solver_dispatch import integer_variables
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess._reduce_detail import apply_reduce_detail, summary_line
from flextool.engine.solve._orchestration._n_1_rounds import _has_integers, n_1_rounds
from tests.engine._lp_rows import assert_same_lp
from tests.engine._unit_db import RunCache, b64, utf8
from tests.model._n_1_db import SOLVE, by_index, dc_model, names
from tests.model.test_lines_in_service import NEW, _ac, _in_service, _said
from tests.model.test_lines_in_service_n_1 import N_1, TRIANGLE
from tests.model.test_lines_in_service_reserve import new
from tests.model.test_n_1_results_of_unlike_solves import P20, P25, _solves
from tests.model.test_whole_units import CAN_BUILD, _decided, _per_hour
from tests.model.test_whole_units import _model as _link_model

pytestmark = pytest.mark.solver

_RUNS = RunCache()
UNIT, NETWORK = "reduce_unit_detail_method", "reduce_network_detail_method"
#: ``{value: (units of the new line, cost)}``.
NETWORKS = {"none": (0.0, 8500.0), "whole_units": (0.5, 7800.0), "n_1": (1.0, 6200.0), "whole_units_n_1": (0.8, 5880.0),
            "dc_power_flow": (0.0, 5500.0), "whole_units_dc_power_flow": (0.3, 5080.0)}
UNITS = {"none": 1500.0, "integers": 600.0, "online": 600.0}
WHOLE = {"v_invest_whole_p", "v_line_in_service"}


def _model(**levels: str) -> tuple[list, list]:
    extra = [["solve", SOLVE, name, b64(value)] for name, value in levels.items()]
    ents, vals = _ac(NEW, 230.0, TRIANGLE, x=1600.0, method=N_1, extra=extra)
    ents += [["node", "D", None]]
    vals += [["node", "D", name, b64(value)] for name, value in (("node_type", "balance"), ("penalty_up", 1e4), ("penalty_down", 1e4), ("inflow", -30.0))]
    for unit, cost, values in (("uD", 20.0, {"existing": 1.0, "virtual_unitsize": 100.0, "startup_method": "integer", "min_load": 0.5, "startup_cost": 0.0}),
                               ("vD", 50.0, {"existing": 100.0})):
        ents += [["unit", unit, None], ["unit__outputNode", [unit, "D"], None]]
        vals += [["unit", unit, name, b64(value)] for name, value in {"conversion_method": "none", **values}.items()]
        vals += [["unit__outputNode", [unit, "D"], "other_operational_cost", b64(cost)]]
    return ents, vals


def _step(tmp_path_factory, model: tuple[list, list]):
    return next(iter(_RUNS.get(tmp_path_factory, alt="net_detail", base_chain=["init"], entities=model[0], values=model[1])[0].values()))


def _integers(step) -> set[str]:
    return {name for name in integer_variables(step.solution) if step.solution._vars[name].frame.height}


@pytest.mark.parametrize("network, unit", [        # on a pull request each network level once and each unit level twice
    pytest.param(network, unit, marks=() if i % len(UNITS) == k else pytest.mark.release_only, id=f"{network}-{unit}")
    for i, network in enumerate(NETWORKS) for k, unit in enumerate(UNITS)])
def test_every_network_level_beside_every_kind_of_unit_level(tmp_path_factory, network, unit) -> None:
    step = _step(tmp_path_factory, _model(**{NETWORK: network, UNIT: unit}))
    units, cost = NETWORKS[network]
    assert _decided(step) == {"p2020": pytest.approx(units, abs=1e-6)}
    assert _per_hour(step) == pytest.approx(cost + UNITS[unit], rel=1e-7)
    whole = set() if network.startswith("whole_units") else WHOLE - ({"v_line_in_service"} if "dc_power_flow" in network else set())
    assert _integers(step) == whole | ({"v_online_integer"} if unit == "none" else set())
    if "dc_power_flow" not in network:
        assert _in_service(step.solution) == {"p2020": pytest.approx(units, abs=1e-6)}
    assert (step.flex_data.n_1_line_group is None) == ("n_1" in network or "dc_power_flow" in network)


def test_no_value_is_the_lp_of_none(tmp_path_factory) -> None:
    assert_same_lp(_step(tmp_path_factory, _model()), _step(tmp_path_factory, _model(**{NETWORK: "none", UNIT: "none"})))


@pytest.mark.parametrize("unit, network", [("integers", "none"), ("none", "whole_units")], ids=["whole_lines", "whole_start_ups"])
def test_solved_again_with_the_rows_that_matter(tmp_path_factory, capsys, unit, network) -> None:
    """Whole lines with start-ups in part: the solves in rounds end at the same cost.  Lines in part with whole start-ups: one solve with every outage."""
    step = _step(tmp_path_factory, _model(**{NETWORK: network, UNIT: unit, "n_1_solve_method": "violated_constraints"}))
    assert _per_hour(step) == pytest.approx(NETWORKS[network][1] + UNITS[unit], rel=1e-7)
    assert ("N-1 secure after" in capsys.readouterr().out) == (network == "none")
    assert (step.flex_data.n_1_rows is None) == (network == "whole_units")


def test_the_rounds_know_which_integers_are_left(tmp_path_factory) -> None:
    """``Problem.keep_integers`` are those of the lines, where the solve has them; *automatic* takes the limit of a problem with integers while any are left."""
    data = _step(tmp_path_factory, _model(**{NETWORK: "none", UNIT: "none"})).flex_data
    found = {}
    for unit in ("none", "integers"):
        for network in ("none", "whole_units", "n_1"):
            found[unit, network] = _has_integers(apply_reduce_detail(data, unit, network=network)[0])
    assert found == {(unit, network): (unit, network) != ("integers", "whole_units") for unit, network in found}
    whole = n_1_rounds(apply_reduce_detail(data, "integers")[0], "violated_constraints", "s", None)
    assert set(whole.keep_integers) >= WHOLE
    assert n_1_rounds(apply_reduce_detail(data, network="whole_units")[0], "violated_constraints", "s", None) is None


def test_the_run_log_names_what_each_level_leaves_out(tmp_path_factory) -> None:
    data = _step(tmp_path_factory, _model(**{NETWORK: "none", UNIT: "none"})).flex_data
    lines = {"n_1": "N-1 security left out for 4 connections (ab, ac, cb, link)",
             "whole_units": "capacity decided in any size, not in whole units, for 1 connection (link)",
             "dc_power_flow": "DC power flow left out: lossless transport limited by capacity for 4 connections (ab, ac, cb, link)"}
    for network, parts in {"whole_units": ("whole_units",), "n_1": ("n_1",), "whole_units_n_1": ("whole_units", "n_1"), "dc_power_flow": ("n_1", "dc_power_flow"),
                           "whole_units_dc_power_flow": ("whole_units", "n_1", "dc_power_flow")}.items():
        _, report = apply_reduce_detail(data, network=network)
        assert summary_line(report, data, "s") == f"Solve s: {NETWORK} = {network}: {'; '.join(lines[part] for part in parts)}."
    _, report = apply_reduce_detail(data, "integers")
    assert summary_line(report, data, "s") == f"Solve s: {UNIT} = integers: integer units online made continuous for 1 unit (uD)."


def _then_whole(**limits) -> tuple[list, list]:
    first = {NETWORK: b64("whole_units")}
    solves = {name: (periods, periods, {"invest_periods": names(list(periods)), "realized_invest_periods": names(list(periods)), "solver_mip_gap": b64(0.0), **more})
              for name, periods, more in (("s1", P20, first), ("s2", P25, {}))}
    entities, values = _solves(**solves)
    old = {"existing": 30.0, "reactance": 0.1}
    return dc_model({"ac": ("A", "C", old), "cb": ("C", "B", old), "q": ("A", "B", new(100.0, 1000.0, **limits))}, 90.0, method="dc_power_flow_n_0", extra=values, entities=entities)


def _chain(tmp_path_factory, model: tuple[list, list]) -> tuple:
    steps = _RUNS.get(tmp_path_factory, alt="built_in_part", base_chain=["init"], entities=model[0], values=model[1])[0]
    return steps["s1"], steps["s2"]


@pytest.mark.parametrize("limits", [{}, {"invest_method": "cumulative_limits", "cumulative_max_capacity": 1000.0, "cumulative_min_capacity": by_index("period", {"p2020": 1.0, "p2025": 60.0})}],
                         ids=["no limit", "a minimum that it has"])
def test_a_line_built_in_part_stays_as_it_was_built(tmp_path_factory, coded_log, limits) -> None:
    first, then = _chain(tmp_path_factory, _then_whole(**limits))
    built = [value for step in (first, then) for value in utf8(step.solution.value("v_invest_p"))["value"].to_list()]
    assert built == pytest.approx([0.6, 0.0], abs=1e-6)
    assert then.flex_data.p_process_existing_count.frame.filter(pl.col("p").cast(pl.Utf8) == "q")["value"].to_list() == pytest.approx([0.6])
    [noted] = _said(coded_log(), "W-0420")
    assert "'q'" in noted


@pytest.mark.parametrize("limits, said", [
    ({"invest_method": "cumulative_limits", "cumulative_max_capacity": 1000.0, "cumulative_min_capacity": by_index("period", {"p2020": 1.0, "p2025": 100.0})}, "cumulative_min_capacity 100 MW"),
    ({"invest_method": "invest_period", "invest_max_period": 1000.0, "invest_min_period": by_index("period", {"p2020": 1.0, "p2025": 50.0})}, "invest_min_period 50 MW")])
def test_a_minimum_above_the_part_is_an_error(tmp_path_factory, limits, said) -> None:
    with pytest.raises(FlexToolConfigError, match=f"connection 'q' has {said} in period p2025, but an earlier solve without whole units built 60 MW of it"):
        _chain(tmp_path_factory, _then_whole(**limits))


def test_a_connection_that_is_exclusive_and_built_whole(tmp_path_factory) -> None:
    """One connection with both: *exclusive_mip* goes with the unit level, its whole units with the network level.  Load 70, any size 50 MW a unit at X = 1000: 1.4 units,
    2800; whole: one, 3000 (``test_whole_units``)."""
    for unit, network, built, cost, integers in (("none", "none", 1.0, 3000.0, {"v_invest_whole_p", "v_exact_forward"}), ("integers", "none", 1.0, 3000.0, {"v_invest_whole_p"}),
                                                 ("none", "whole_units", 1.4, 2800.0, {"v_exact_forward"}), ("integers", "whole_units", 1.4, 2800.0, set())):
        extra = [["solve", SOLVE, NETWORK, b64(network)], ["solve", SOLVE, UNIT, b64(unit)]]
        step = _step(tmp_path_factory, _link_model(CAN_BUILD, 70.0, method="exclusive_mip", extra=extra))
        assert _decided(step) == {"p2020": pytest.approx(built, abs=1e-6)}
        assert _per_hour(step) == pytest.approx(cost, rel=1e-7)
        assert _integers(step) == integers, (unit, network)
