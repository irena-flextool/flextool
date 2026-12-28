"""Inputs the model used to drop or misread without a word, and the input checks reporting together.

Before these checks (MPS hashes of three runs each: the good value, the mistake, no value):

* a ``constraint_*_coeff`` key that is no constraint was dropped: ``wind_battery_invest`` with the battery's energy
  coefficient keyed ``battery_tie_kw_kWh`` gave the LP of no coefficient (the tie lost its term, +4.9 %);
* ``ramp_speed_up`` 0 or −0.1 with ``ramp_method`` *ramp_limit* gave the LP of a unit without any ramp setting;
* a unit named as a connection crashed the LP build (``maxFlow`` duplicate keys);
* a unit or connection named as an active node did the same, or took all memory in the input step (one of the two
  can invest, the other retire);
* a second ``connection__node__node`` row made the connection *not_applicable* (W-0228, −36 %);
* a period x time map whose unnamed outer keys were all mistyped gave the LP of no value;
* ``storage_state_start`` 1.5 ended in a solver error;
* the time checks and the checks after the process method each stopped the run alone;
* a built-in storage's range errors named its internal node and connection, one of them "(alternative 'None')";
* a two-level (period x time) profile entered as percent got no W-0307;
* W-0004 named every constraint of the database in every run, also those without a coefficient in the scenario.

Databases: ``tests/fixtures/tests.json`` + one override alternative.  Fixture facts used: scenario chains
``coal`` = init, west, coal (coal_plant: coal_market → west; period p2020; timeline y2020, t0001..t0072);
``network_coal_wind`` adds wind and the connection ``west_east`` (west → east); ``wind_battery_invest`` = init, west,
wind, battery, battery_invest, 5weeks; ``wind_battery_round_trip`` has the built-in storage ``battery_built_in``;
the database's constraints are battery_tie_kW_kWh, bp_chp_ratio, coal_chp_fix, coal_plant_floor,
csp_solar_multiple, csp_storage_hours, ext_chp_backpressure_line, ext_chp_max_heat, steam_fleet_output_floor,
steam_fleet_two_online, water_pump_fix, wind_growth_cap.  Messages are the expected text, written by hand.
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests._support.coded_warnings import capture_coded
from tests.engine._unit_db import PLANT_CHAIN, b64, inactive, make_db, run, utf8

NETWORK_CHAIN = ["init", "west", "coal", "wind", "network"]
INVEST_CHAIN = ["init", "west", "wind", "battery", "battery_invest", "5weeks"]
STORAGE_CHAIN = ["init", "west", "wind", "battery"]
BUILT_IN_CHAIN = ["init", "west", "wind", "battery_round_trip"]
WIND_CHAIN = ["init", "west", "wind"]
RANGE = "Input values out of range:\n  "
TIMESTEPS = [f"t{i:04d}" for i in range(1, 73)]


def _map(data: list, index_name: str | None = None) -> list:
    value: dict = {"index_type": "str", "data": data}
    if index_name is not None:
        value["index_name"] = index_name
    return b64(value, "map")


def _time_map(values: dict[str, float], default: float, index_name: str | None = "time") -> dict:
    value: dict = {"type": "map", "index_type": "str", "data": [[t, values.get(t, default)] for t in TIMESTEPS]}
    if index_name is not None:
        value["index_name"] = index_name
    return value


def _derive(tmp_path_factory, url: str, scenario: str) -> None:
    """``input_derivation.run`` as a run calls it (the URL route: whole-database facts, then the scenario)."""
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.input_derivation import run as input_derivation_run

    input_derivation_run(url, FlexDataProvider(), scenario_name=scenario,
                         work_folder=tmp_path_factory.mktemp(f"{scenario}_derive"))


def _error(tmp_path_factory, alt: str, values: list, chain: list[str], entities: list | None = None) -> str:
    url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=chain, entities=entities)
    with pytest.raises(FlexToolConfigError) as err:
        _derive(tmp_path_factory, url, scen)
    return str(err.value)


# ---- constraint keys ---------------------------------------------------------------------------------------------


def test_coefficient_keyed_by_no_constraint_stops_the_run(tmp_path_factory) -> None:
    msg = _error(tmp_path_factory, "ck_typo", [
        ["storage", "battery", "constraint_energy_invested_capacity_coeff",
         _map([["battery_tie_kw_kWh", 1.0]], "constraint")],
        ["unit__outputNode", ["wind_plant", "west"], "constraint_flow_coeff",
         _map([["coal_plant_floor", 1.0], ["no_such_cap", 2.0], ["wind_growth", 1.0]], "constraint")]], INVEST_CHAIN)
    assert msg == (
        "User-constraint coefficients keyed by a name that is no constraint (the coefficient would be left out of the "
        "model):\n  storage 'battery', parameter 'constraint_energy_invested_capacity_coeff' (alternative 'ck_typo'): "
        "key 'battery_tie_kw_kWh' is no constraint. Did you mean 'battery_tie_kW_kWh'?"
        "\n  unit__outputNode 'wind_plant, west', parameter 'constraint_flow_coeff' (alternative 'ck_typo'): keys "
        "'no_such_cap', 'wind_growth' are no constraints. Did you mean 'wind_growth_cap' (for 'wind_growth')?")


def test_coefficient_of_a_constraint_the_scenario_leaves_out_is_fine(tmp_path_factory) -> None:
    """A constraint inactive in the scenario is ignored by design (``user_constraints.md``), its coefficients too."""
    url, scen = make_db(tmp_path_factory, alt="ck_inactive", base_chain=INVEST_CHAIN, values=[
        inactive("constraint", "wind_growth_cap"),
        ["unit__outputNode", ["wind_plant", "west"], "constraint_flow_coeff",
         _map([["wind_growth_cap", 1.0]], "constraint")]])
    _derive(tmp_path_factory, url, scen)


# ---- ramp speeds -------------------------------------------------------------------------------------------------


def test_ramp_speed_zero_with_a_ramp_limit_or_negative_stops_the_run(tmp_path_factory) -> None:
    arc = ["coal_plant", "west"]
    msg = _error(tmp_path_factory, "ramp_bad", [
        ["unit__outputNode", arc, "ramp_method", b64("ramp_limit", "str")],
        ["unit__outputNode", arc, "ramp_speed_up", b64(0.0)],
        ["unit__inputNode", ["coal_plant", "coal_market"], "ramp_speed_down", b64(-0.1)]], PLANT_CHAIN)
    assert msg == RANGE + (
        "unit__inputNode 'coal_plant, coal_market' ramp_speed_down = -0.1 (alternative 'ramp_bad'): ramp_speed_down "
        "must be above 0 (a share of the capacity per minute); leave it empty for no limit in that direction.\n  "
        "unit__outputNode 'coal_plant, west' ramp_speed_up = 0 (alternative 'ramp_bad'): ramp_speed_up 0 with "
        "ramp_method ramp_limit or both is not supported (the flow could not change); give a positive speed (a share "
        "of the capacity per minute), or leave it empty for no limit in that direction.")


def test_ramp_speed_zero_without_a_ramp_limit_is_unused_and_fine(tmp_path_factory) -> None:
    url, scen = make_db(tmp_path_factory, alt="ramp_unused", base_chain=PLANT_CHAIN, values=[
        ["unit__outputNode", ["coal_plant", "west"], "ramp_speed_up", b64(0.0)]])
    _derive(tmp_path_factory, url, scen)


def test_a_ramp_speed_of_zero_is_fine_where_nothing_reads_it(tmp_path_factory) -> None:
    """coal_plant's arc has the ramp limit and a speed of 0.01; wind_plant's has a speed of 0 and no ramp limit, so the 0
    is not read: the up-ramp rows are coal_plant's only."""
    url, scen = make_db(tmp_path_factory, alt="ramp_zero_unused", base_chain=[*PLANT_CHAIN, "wind"], values=[
        ["unit__outputNode", ["coal_plant", "west"], "ramp_method", b64("ramp_limit", "str")],
        ["unit__outputNode", ["coal_plant", "west"], "ramp_speed_up", b64(0.01)],
        ["unit__outputNode", ["wind_plant", "west"], "ramp_speed_up", b64(0.0)]])
    (step,) = run(tmp_path_factory, url, scen).values()
    limited = utf8(step.flex_data.process_source_sink_ramp_limit_sink_up)
    assert limited.select("p", "sink").rows() == [("coal_plant", "west")]


# ---- names and node pairs ----------------------------------------------------------------------------------------


def test_unit_and_connection_of_one_name_stop_the_run(tmp_path_factory) -> None:
    msg = _error(tmp_path_factory, "same_name", [["unit", "west_east", "existing", b64(50.0)]], NETWORK_CHAIN,
                 entities=[["unit", "west_east", None], ["unit__inputNode", ["west_east", "coal_market"], None],
                           ["unit__outputNode", ["west_east", "west"], None]])
    assert msg == (
        "Names the model cannot use: unit and connection 'west_east' have the same name (units and connections are "
        "both processes of the model, so their names must differ).  Rename them in the input database (where two entities "
        "share a name, one of the two).")


@pytest.mark.parametrize(("process", "name", "chain"), [
    ("unit", "coal_plant", PLANT_CHAIN), ("connection", "west_east", NETWORK_CHAIN)])
def test_process_and_node_of_one_name_stop_the_run(tmp_path_factory, process: str, name: str, chain: list) -> None:
    """The model keeps the existing, invested and retired capacities of units, connections and nodes under the name alone.
    Only the input step runs here, and nothing in the case invests or retires: where one of the two can invest and the
    other retire, a run without this check takes all the memory of the machine."""
    msg = _error(tmp_path_factory, "node_name", [], chain, entities=[["node", name, None]])
    assert msg == (
        f"Names the model cannot use: {process} '{name}' and node '{name}' have the same name and are both active in the "
        "scenario (the model keeps the capacities of both under that name, so their names must differ).  Rename them in "
        "the input database (where two entities share a name, one of the two).")


def _storage_on_west(name: str, method: str, **sizes: float) -> dict:
    return {"entities": [["storage", name, None], ["storage__node", [name, "west"], None]],
            "values": [["storage", name, "storage_method", b64(method, "str")],
                       ["storage", name, "number_of_existing_storages", b64(1.0)],
                       *(["storage", name, parameter, b64(size)] for parameter, size in sizes.items())]}


@pytest.mark.parametrize(("case", "other_name"), [
    ("inactive_unit", "spare_node"), ("inactive_node", "spare_unit"),
    ("storage_on_another_node", "store"), ("built_in_storage", "store")])
def test_names_shared_without_a_clash_run_as_under_other_names(tmp_path_factory, case: str, other_name: str) -> None:
    """The name of a node or process that is not active in the scenario (``battery`` is a node of another alternative)
    is free, and so is a storage's: the solution is that of the same model where the added entity has a name of its own."""
    def objective(name: str) -> float:
        model = {
            "inactive_unit": lambda: {"entities": [["node", name, None]], "values": [inactive("unit", "coal_plant")]},
            "inactive_node": lambda: {
                "entities": [["unit", name, None], ["unit__inputNode", [name, "coal_market"], None],
                             ["unit__outputNode", [name, "west"], None]],
                "values": [["unit", name, "existing", b64(50.0)], ["unit", name, "efficiency", b64(0.8)]]},
            "storage_on_another_node": lambda: _storage_on_west(name, "node_is_the_storage", unit_size_energy=50.0),
            "built_in_storage": lambda: _storage_on_west(name, "round_trip_combined_limit", unit_size_energy=50.0,
                                                         unit_size_flow=10.0),
        }[case]()
        url, scen = make_db(tmp_path_factory, alt=f"{case}_{name}", base_chain=PLANT_CHAIN, **model)
        (step,) = run(tmp_path_factory, url, scen).values()
        return step.solution.obj

    shared = "battery" if case == "inactive_node" else "coal_plant"
    assert objective(shared) == pytest.approx(objective(other_name), rel=1e-9)


def test_connection_with_two_node_pairs_stops_the_run(tmp_path_factory) -> None:
    msg = _error(tmp_path_factory, "two_pairs", [], NETWORK_CHAIN,
                 entities=[["connection__node__node", ["west_east", "west", "north"], None]])
    assert msg == (
        "Connections with more than one pair of nodes (connection__node__node); a connection transfers between two "
        "nodes: keep one pair and model each other path as a connection of its own:\n  connection 'west_east': "
        "(west, east), (west, north)")


def test_connection_flow_link_at_a_node_the_connection_does_not_connect_stops_the_run(tmp_path_factory) -> None:
    """``connection__node (west_east, north)``: west_east connects west and east, so it has no flow at north and the
    coefficient would be dropped (before: W-0004 at most, or nothing beside another term)."""
    msg = _error(tmp_path_factory, "stray_link", [
        ["connection__node", ["west_east", "north"], "constraint_flow_coeff",
         _map([["coal_plant_floor", 1.0]], "constraint")]], NETWORK_CHAIN,
        entities=[["connection__node", ["west_east", "north"], None]])
    assert msg == (
        "Connection flow links at a node the connection does not connect (their constraint_flow_coeff would be left "
        "out of the model):\n  connection__node (west_east, north): 'north' is not a node of connection 'west_east' "
        "(its nodes: east, west)")


# ---- the outer level of a period x time map ----------------------------------------------------------------------


def test_period_time_map_with_every_outer_key_mistyped_stops_the_run(tmp_path_factory) -> None:
    msg = _error(tmp_path_factory, "outer_typo", [
        ["unit", "coal_plant", "availability", _map([["y2020", _time_map({}, 0.5)]])]], PLANT_CHAIN)
    assert msg == (
        "Map keys that are not periods of any solve in the database:\n  unit 'coal_plant', parameter 'availability' "
        "(alternative 'outer_typo'): map key 'y2020' is not a period. Did you mean 'p2020'?\nIf a key is a period of "
        "data you keep for other models, add it to model.periods_available.")


def test_time_series_off_every_timeline_gets_its_error_without_a_period_key_warning(tmp_path_factory) -> None:
    """``T0001..`` (another case than the timeline's t0001..) on an unnamed availability map: the time-series check
    stops the run; the period-key check, in the same stage, does not also warn that the value is not used (W-0311)."""
    with capture_coded() as got:
        msg = _error(tmp_path_factory, "ts_case", [
            ["unit", "coal_plant", "availability", _map([[t.upper(), 0.5] for t in TIMESTEPS])]], PLANT_CHAIN)
    assert "unit 'coal_plant'" in msg and "availability" in msg and "'T0001'" in msg, msg
    assert "W-0311" not in got.codes(), got.calls


# ---- storages ----------------------------------------------------------------------------------------------------


def test_storage_state_shares_outside_zero_one_stop_the_run(tmp_path_factory) -> None:
    msg = _error(tmp_path_factory, "st_share", [
        ["storage", "battery", "storage_state_start", b64(1.5)],
        ["storage", "battery", "storage_state_end", b64(-0.1)]], STORAGE_CHAIN)
    assert msg == RANGE + (
        "storage 'battery' storage_state_start = 1.5 (alternative 'st_share'): storage_state_start is a share of the "
        "storage's energy capacity and must lie in [0, 1] (e.g. 0.5 for half full).\n  storage 'battery' "
        "storage_state_end = -0.1 (alternative 'st_share'): storage_state_end is a share of the storage's energy "
        "capacity and must lie in [0, 1] (e.g. 0.5 for half full).")


def test_built_in_storage_errors_name_the_storage_once(tmp_path_factory) -> None:
    """The storage view puts a built-in storage's availability on its state node and its internal connection; the
    check names the storage as the user entered it, once."""
    with capture_coded() as got:
        msg = _error(tmp_path_factory, "bi_avail", [
            ["storage", "battery_built_in", "availability", b64(-0.5)],
            ["storage", "battery_built_in", "number_of_existing_storages", b64(-1.0)]], BUILT_IN_CHAIN)
    assert msg == RANGE + (
        "storage 'battery_built_in' availability = -0.5 (alternative 'bi_avail'): availability must be 0 or above.")
    assert got.names("W-0223", cls="storage") == ["battery_built_in"]
    assert got.names("W-0223", cls="node") == [] and got.names("W-0223", cls="connection") == []


# ---- reporting together ------------------------------------------------------------------------------------------


def test_time_name_and_period_key_errors_come_in_one_message(tmp_path_factory) -> None:
    """A time step of 0 h (a time check), a node name with a comma and a mistyped period key: one error."""
    durations = [[t, 0.0 if t == "t0002" else 1.0] for t in TIMESTEPS]
    msg = _error(tmp_path_factory, "together", [
        ["timeline", "y2020", "timestep_duration", _map(durations)],
        ["unit", "coal_plant", "startup_cost", _map([["y2020", 10.0]])]], PLANT_CHAIN,
        entities=[["node", "we,st2", None]])
    assert msg == (
        "timeline 'y2020' (timeset '2day' of solve 'y2020_2day_dispatch') timestep_duration = 0 "
        "(alternative 'together', at t0002): a time step must last more than 0 hours (a step of 0 h or less weighs "
        "its flows, costs and balances by 0 or less)."
        "\n\nNames the model cannot use: node 'we,st2' holds a comma.  Rename them in the input database."
        "\n\nMap keys that are not periods of any solve in the database:\n  unit 'coal_plant', parameter "
        "'startup_cost' (alternative 'together'): map key 'y2020' is not a period. Did you mean 'p2020'?\nIf a key "
        "is a period of data you keep for other models, add it to model.periods_available.")


def test_checks_after_the_process_method_come_in_one_message(tmp_path_factory) -> None:
    """``min_share_of_min_load`` outside [0, 1] and a ladder price method without its ladder: one error."""
    msg = _error(tmp_path_factory, "together_after", [
        ["unit__outputNode", ["coal_plant", "west"], "min_share_of_min_load", b64(1.5)],
        ["commodity", "coal", "price_method", b64("price_ladder_cumulative", "str")]], PLANT_CHAIN)
    assert msg == (
        "min_share_of_min_load must lie in [0, 1]:\n  unit 'coal_plant' output 'west': 1.5"
        "\n\ncommodity 'coal' has price_method='price_ladder_cumulative' but no 'price_ladder_cumulative' value is "
        "set.  Add either a 2d Map(tier -> {price, quantity}) or a 3d Map(period -> Map(tier -> {price, quantity})).")


# ---- warnings ----------------------------------------------------------------------------------------------------


def test_period_time_profile_entered_as_percent_warns(tmp_path_factory) -> None:
    url, scen = make_db(tmp_path_factory, alt="pct_2d", base_chain=WIND_CHAIN, values=[
        ["profile", "wind_profile", "profile", _map([["p2020", _time_map({"t0002": 35.0}, 0.3, None)]])]])
    with capture_coded() as got:
        _derive(tmp_path_factory, url, scen)
    assert got.names("W-0307") == ["wind_profile"]
    assert got.detail("W-0307", "wind_profile") == "35 (alternative 'pct_2d', at p2020, t0002)"


def test_constraints_without_a_coefficient_in_the_scenario_are_not_named(tmp_path_factory) -> None:
    """``coal`` has none of the database's constraint coefficients: their rows read 0 >= 0 and so on, which hold,
    and W-0004 named all twelve before."""
    url, scen = make_db(tmp_path_factory, alt="w4_quiet", base_chain=PLANT_CHAIN, values=[])
    with capture_coded() as got:
        run(tmp_path_factory, url, scen)
    assert "W-0004" not in got.codes(), got.calls
