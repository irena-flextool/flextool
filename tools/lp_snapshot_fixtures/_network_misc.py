"""``lp_snapshot`` fixture patches: connections (online, exact, reserves, group overrides), non-synchronous limits,
online units, silent-label inputs, piecewise units and reduced unit detail.
"""
from __future__ import annotations

from ._common import _overlay, _pmap
from ._invest_reserve import _reserve

_UNI = ["init", "west", "coal", "wind", "network", "unidirectional"]
_NET = ["init", "west", "coal", "wind", "network"]
_LL = ["Base", "lossless_2way"]


def _conn_startup(conn: str, method: str, cost: float = 3.0) -> list:
    return [["connection", conn, "startup_method", method], ["connection", conn, "startup_cost", cost]]


def _patch_conn_online_uni(data: dict) -> dict:
    """One-way west_east with linear online variables next to an online unit (coal_plant linear)."""
    return _overlay(data, name="conn_online_uni", base=_UNI + ["coal_min_load"],
                    values=_conn_startup("west_east", "linear"))


def _patch_conn_online_regular(data: dict) -> dict:
    """Two-way (regular, two variables) west_east with linear online variables."""
    return _overlay(data, name="conn_online_regular", base=_NET, values=_conn_startup("west_east", "linear"))


def _patch_conn_online_regular_mip(data: dict) -> dict:
    """Two-way (regular) west_east with binary online variables."""
    return _overlay(data, name="conn_online_regular_mip", base=_NET,
                    values=_conn_startup("west_east", "integer"))


def _patch_conn_online_1var(data: dict) -> dict:
    """One-variable (no_losses_no_variable_cost) west_east, linear online, holding up and down reserve at
    west."""
    eu, vu = _reserve("ru", "up", "electricity", [("connection", "west_east", "west")], reservation=100.0)
    ed, vd = _reserve("rd", "down", "electricity", [("connection", "west_east", "west")], reservation=100.0)
    return _overlay(data, name="conn_online_1var", base=_NET, entities=eu + ed,
                    values=vu + vd + _conn_startup("west_east", "linear") + [
                        ["connection", "west_east", "transfer_method", "no_losses_no_variable_cost"]])


def _patch_conn_exact(data: dict) -> dict:
    """exact ll (efficiency 0.9) with a 50 MW surplus at lw and costly spill: it must not dissipate the
    surplus by flowing both ways at once."""
    return _overlay(data, name="conn_exact", base=_LL, values=[
        ["connection", "ll", "transfer_method", "exclusive_mip"], ["connection", "ll", "efficiency", 0.9],
        ["node", "lw", "inflow", 50.0], ["node", "le", "inflow", 0.0]])


def _patch_conn_exact_flow(data: dict) -> dict:
    """exact west_east in the plain network: the normal case."""
    return _overlay(data, name="conn_exact_flow", base=_NET,
                    values=[["connection", "west_east", "transfer_method", "exclusive_mip"]])


def _patch_conn_exact_invest(data: dict) -> dict:
    """exact ll without existing capacity, investment allowed: the invested capacity flows both ways (one
    direction per step)."""
    return _overlay(data, name="conn_exact_invest", base=_LL, values=[
        ["connection", "ll", "transfer_method", "exclusive_mip"], ["connection", "ll", "efficiency", 0.95],
        ["connection", "ll", "existing", 0.0], ["connection", "ll", "invest_method", "invest_no_limit"],
        ["connection", "ll", "invest_cost", 1.0], ["connection", "ll", "lifetime_technical", 20.0],
        ["connection", "ll", "lifetime_method", "reinvest_automatic"],  # the default before data version 86
        ["connection", "ll", "discount_rate", 0.05],
        ["node", "lw", "penalty_up", 1000.0], ["node", "lw", "penalty_down", 1000.0],
        ["node", "le", "penalty_up", 1000.0], ["node", "le", "penalty_down", 1000.0],
        ["solve", "lossless_2way_solve", "invest_periods",
         {"type": "array", "value_type": "str", "data": ["p2020"]}],
        ["solve", "lossless_2way_solve", "realized_invest_periods",
         {"type": "array", "value_type": "str", "data": ["p2020"]}]])


_GW = [["group", "gw"], ["group__node", ["gw", "lw"]]]


def _ll_reserve(r: str, ud: str, method: str, extra: list, reservation: float = 0.0) -> tuple[list, list]:
    ents, vals = _reserve(r, ud, "gw", [("connection", "ll", "lw")], method=method, reservation=reservation,
                          penalty=1000.0)
    rel = [r, ud, "ll", "lw"]
    vals += [["reserve__upDown__connection__node", rel, k, v] for k, v in extra]
    return ents, vals


def _patch_conn_reserve_1var(data: dict) -> dict:
    """One-variable ll (lossless_2way) at lw: dynamic up (ratio 0.5), n-1 up (ll fails), timeseries up and
    down 150 MW; ll exports 100 MW from lw at t0001 and imports 100 MW at t0002 (v_flow_back)."""
    e1, v1 = _ll_reserve("dyu", "up", "dynamic_only", [("increase_reserve_ratio", 0.5)])
    e2, v2 = _ll_reserve("n1u", "up", "large_failure_only", [("large_failure_ratio", 1.0)])
    e3, v3 = _ll_reserve("tsu", "up", "timeseries_only", [], reservation=150.0)
    e4, v4 = _ll_reserve("tsd", "down", "timeseries_only", [], reservation=150.0)
    return _overlay(data, name="conn_reserve_1var", base=_LL, values=v1 + v2 + v3 + v4,
                    entities=_GW + e1 + e2 + e3 + e4)


def _non_sync_group(g: str, nodes: list[str], limit: float, penalty: float = 4000.0) -> tuple[list, list]:
    """Entities + values of node group ``g`` with a non-synchronous limit."""
    ents = [["group", g]] + [["group__node", [g, n]] for n in nodes]
    vals = [["group", g, "has_non_synchronous", "yes"], ["group", g, "non_synchronous_limit", limit],
            ["group", g, "penalty_non_synchronous", penalty]]
    return ents, vals


def _patch_nonsync_internal_dc(data: dict) -> dict:
    """Non-synchronous limit 0.3 on {west, east} (wind flagged): west_east runs inside the group and
    west_north (is_DC) crosses its boundary."""
    ents, vals = _non_sync_group("gwe", ["west", "east"], 0.3)
    return _overlay(data, name="nonsync_internal_dc", base=_NET, entities=ents, values=vals + [
        ["unit__outputNode", ["wind_plant", "west"], "is_non_synchronous", "yes"],
        ["connection", "west_north", "is_DC", "yes"]])


def _patch_nonsync_1var_dc(data: dict) -> dict:
    """Non-synchronous limit 0.5 on {le}; ll (one variable, is_DC) imports to le through v_flow and exports
    through v_flow_back."""
    ents, vals = _non_sync_group("gle", ["le"], 0.5)
    return _overlay(data, name="nonsync_1var_dc", base=_LL, entities=ents,
                    values=vals + [["connection", "ll", "is_DC", "yes"]])


def _patch_nonsync_energy_margin(data: dict) -> dict:
    """Invest solve with an energy margin (inflow multiplier 1.1 on west) and a group {west} with a
    non-synchronous limit and a absolute capacity margin."""
    ents = [["group", "gm"], ["group__node", ["gm", "west"]]]
    return _overlay(data, name="nonsync_energy_margin",
                    base=["init", "west", "wind", "battery", "battery_invest", "5weeks", "coal"],
                    entities=ents, values=[
                        ["group", "gm", "has_non_synchronous", "yes"], ["group", "gm", "non_synchronous_limit", 0.5],
                        ["group", "gm", "capacity_margin_method", "absolute"], ["group", "gm", "capacity_margin_absolute", 0.0],
                        ["unit__outputNode", ["wind_plant", "west"], "is_non_synchronous", "yes"],
                        ["node", "west", "energy_margin_method", "inflow_multiplier"],
                        ["node", "west", "energy_margin_multiplier", 1.1]])


def _patch_capacity_margin_relative(data: dict) -> dict:
    """The capacity_margin scenario with its group's margin given as 10 % of the group's peak demand
    (capacity_margin_method relative_of_peak_demand) instead of MW."""
    return _overlay(data, name="capacity_margin_relative", base="capacity_margin", values=[
        ["group", "capacity_margin", "capacity_margin_method", "relative_of_peak_demand"],
        ["group", "capacity_margin", "capacity_margin_relative", 0.1]])


def _patch_conn_reserve_uni(data: dict) -> dict:
    """One-way west_east (west -> east) holding down reserve (send more) and up reserve (send less) at
    west."""
    ed, vd = _reserve("rdw", "down", "gww", [("connection", "west_east", "west")], reservation=300.0)
    eu, vu = _reserve("ruw", "up", "gww", [("connection", "west_east", "west")], reservation=300.0)
    return _overlay(data, name="conn_reserve_uni", base=_UNI, values=vd + vu,
                    entities=[["group", "gww"], ["group__node", ["gww", "west"]]] + ed + eu)


def _patch_conn_reserve_dc(data: dict) -> dict:
    """Upward and downward reserve at bus_10 from the two DC power-flow lines there (one-variable arcs with
    v_flow_back)."""
    provs = [("connection", "line_10_11", "bus_10"), ("connection", "line_9_10", "bus_10")]
    eu, vu = _reserve("ru", "up", "g10", provs, reservation=20.0)
    ed, vd = _reserve("rd", "down", "g10", provs, reservation=20.0)
    return _overlay(data, name="conn_reserve_dc", base=["base"], values=vu + vd,
                    entities=[["group", "g10"], ["group__node", ["g10", "bus_10"]]] + eu + ed)


def _patch_dc_n_1(data: dict) -> dict:
    """IEEE 14 bus with N-1 security: every line outage, line_1_2 as two circuits that can also fail together, and a rating of
    1.1 times the capacity after an outage on line_1_5."""
    return _overlay(data, name="dc_n_1", base=["base"], values=[
        ["group", "ac_network", "transfer_method", "dc_power_flow_n_1"],
        ["connection", "line_1_2", "existing", 2.0], ["connection", "line_1_2", "virtual_unitsize", 80.0],
        ["connection", "line_1_2", "circuits_fail_together", "yes"],
        ["connection", "line_1_5", "post_outage_rating_ratio", 1.1]])


def _patch_dc_lines_in_service(data: dict) -> dict:
    """IEEE 14 bus, an investment solve with AC lines in whole units: two new ones (one the only way to a node of its own) and a line of two
    circuits that can be retired; beside them a new linear line."""
    def new(name: str, ends: list[str], method: str) -> tuple[list, list]:
        return ([["connection", name], ["connection__node__node", [name, *ends]]],
                [["connection", name, key, value] for key, value in dict(
                    reactance=0.1, virtual_unitsize=50.0, invest_method="invest_total", invest_max_total=100.0, invest_cost=100.0,
                    lifetime_technical=40.0, capacity_integrality_method=method).items()])

    ents, vals = [["node", "far"], ["group__node", ["ac_network", "far"]]], []
    for more in (new("new_1_4", ["bus_1", "bus_4"], "integer"), new("new_far", ["bus_4", "far"], "integer"),
                 new("linear_3_5", ["bus_3", "bus_5"], "linear")):
        ents, vals = ents + more[0], vals + more[1]
    return _overlay(data, name="dc_lines_in_service", base=["base"], entities=ents, values=vals + [
        ["node", "far", "node_type", "balance"], ["node", "far", "inflow", -20.0],
        ["node", "far", "penalty_up", 5000.0], ["node", "far", "penalty_down", 5000.0],
        ["solve", "dispatch", "invest_periods", {"type": "array", "value_type": "str", "data": ["p1"]}], ["solve", "dispatch", "realized_invest_periods", {"type": "array", "value_type": "str", "data": ["p1"]}],
        ["connection", "line_1_5", "existing", 2.0], ["connection", "line_1_5", "virtual_unitsize", 60.0],
        ["connection", "line_1_5", "invest_method", "retire_no_limit"], ["connection", "line_1_5", "fixed_cost", 10.0],
        ["connection", "line_1_5", "lifetime_technical", 40.0], ["connection", "line_1_5", "capacity_integrality_method", "integer"]])


def _patch_conn_online_roll(data: dict) -> dict:
    """One-way west_east with linear online variables in the rolling fullYear dispatch (horizon 36, jump
    24): every continuation roll carries the connection's online state."""
    return _overlay(data, name="conn_online_roll",
                    base=["init", "west", "battery", "wind", "coal", "network", "unidirectional", "fullYear",
                          "dispatch_fullYear_roll"],
                    values=_conn_startup("west_east", "linear") + [
                        ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", 36.0],
                        ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", 24.0]])


def _patch_conn_online_stoch(data: dict) -> dict:
    """Stochastic 2-day dispatch with node north fed from demand_node by a one-way connection (linear
    online) and a regular one (binary online): online ties across the forecast branches."""
    ents = [["node", "north"], ["connection", "dn_north"], ["connection", "dn_north2"],
            ["connection__node__node", ["dn_north", "demand_node", "north"]],
            ["connection__node__node", ["dn_north2", "demand_node", "north"]]]
    vals = [["node", "north", "node_type", "balance"], ["node", "north", "inflow", -150.0],
            ["node", "north", "penalty_up", 5000.0], ["node", "north", "penalty_down", 5000.0],
            ["connection", "dn_north", "transfer_method", "unidirectional"],
            ["connection", "dn_north", "existing", 100.0], ["connection", "dn_north", "efficiency", 0.95],
            ["connection", "dn_north2", "transfer_method", "regular"],
            ["connection", "dn_north2", "existing", 100.0], ["connection", "dn_north2", "efficiency", 0.9]]
    vals += _conn_startup("dn_north", "linear") + _conn_startup("dn_north2", "integer", 5.0)
    return _overlay(data, name="conn_online_stoch", base="2_day_stochastic_dispatch", entities=ents,
                    values=vals)


def _patch_conn_reserve_exact(data: dict) -> dict:
    """exact ll (forward lw -> le) with up and down reserve at lw: the direction-switch reserve rows."""
    e1, v1 = _ll_reserve("ru", "up", "timeseries_only", [], reservation=50.0)
    e2, v2 = _ll_reserve("rd", "down", "timeseries_only", [], reservation=50.0)
    return _overlay(data, name="conn_reserve_exact", base=_LL, values=v1 + v2 + [
        ["connection", "ll", "transfer_method", "exclusive_mip"]], entities=_GW + e1 + e2)


def _patch_conn_online_1var_mip(data: dict) -> dict:
    """One-variable west_east with binary online variables and up / down reserve at west."""
    eu, vu = _reserve("ru", "up", "electricity", [("connection", "west_east", "west")], reservation=100.0)
    ed, vd = _reserve("rd", "down", "electricity", [("connection", "west_east", "west")], reservation=100.0)
    return _overlay(data, name="conn_online_1var_mip", base=_NET, entities=eu + ed,
                    values=vu + vd + _conn_startup("west_east", "integer") + [
                        ["connection", "west_east", "transfer_method", "no_losses_no_variable_cost"]])


def _group_override(data: dict, name: str, method: str) -> dict:
    return _overlay(data, name=name, base=_NET, values=[["group", "gwe", "transfer_method", method]],
                    entities=[["group", "gwe"], ["group__node", ["gwe", "west"]],
                              ["group__node", ["gwe", "east"]]])


def _patch_conn_group_override_uni(data: dict) -> dict:
    """group transfer_method = unidirectional over west, east (west_east regular): one arc."""
    return _group_override(data, "conn_group_override_uni", "unidirectional")


def _patch_conn_group_override_exact(data: dict) -> dict:
    """group transfer_method = exact over west, east: west_east gets the direction switch."""
    return _group_override(data, "conn_group_override_exact", "exclusive_mip")


def _patch_online_bin_lin(data: dict) -> dict:
    """coal_plant binary online next to coal_chp linear online, with an inertia limit: both units online,
    one inertia term each."""
    return _overlay(data, name="online_bin_lin",
                    base=["init", "west", "coal", "heat", "coal_chp", "coal_min_load", "coal_min_load_MIP",
                          "inertia"],
                    values=[["unit", "coal_chp", "startup_method", "linear"]])


def _patch_online_mintime_lin(data: dict) -> dict:
    """coal_plant online only through minimum_time_method next to coal_chp linear online: coal_plant keeps
    its online variables and min up / down rows."""
    return _overlay(data, name="online_mintime_lin",
                    base=["init", "west", "coal", "heat", "coal_chp", "coal_min_updowntime"],
                    values=[["unit", "coal_chp", "startup_method", "linear"]])


def _patch_min_time_both(data: dict) -> dict:
    """coal_plant with ``minimum_time_method`` *both* and min up / down times 5 h but no ``startup_method``: online only
    through the method's promotion, with its min up / down rows (C rev 3 §5.3)."""
    return _overlay(data, name="min_time_both", base=["init", "west", "coal"], values=[
        ["unit", "coal_plant", "minimum_time_method", "both"],
        ["unit", "coal_plant", "min_uptime", 5.0], ["unit", "coal_plant", "min_downtime", 5.0]])


# Silent-label inputs: a Map with Toolbox's default index name ``x`` whose keys are periods of other solves only
# (p2030 on a p2020 solve).  Each fixture has an unambiguous twin in tests/engine/test_silent_label_params.py
# (items 167-169 of specs/github_issues.md).

def _patch_pen_silent(data: dict) -> dict:
    """west penalty_up / penalty_down = {p2030: 5000} with index ``x``: no key in the solve, so the default 10000
    applies (item 167)."""
    m = _pmap({"p2030": 5000.0}, index_name="x")
    return _overlay(data, name="pen_silent", base="base",
                    values=[["node", "west", "penalty_up", m], ["node", "west", "penalty_down", m]])


def _patch_avail_silent(data: dict) -> dict:
    """coal_plant availability = {p2030: 0.5} with index ``x`` next to wind_plant availability 0.5: coal keeps the
    default and wind its scalar (item 168)."""
    return _overlay(data, name="avail_silent", base="coal_wind_ev", values=[
        ["unit", "coal_plant", "availability", _pmap({"p2030": 0.5}, index_name="x")],
        ["unit", "wind_plant", "availability", 0.5]])


def _patch_varcost_silent(data: dict) -> dict:
    """(coal_plant, west) other_operational_cost = {p2030: 7} with index ``x`` next to (wind_plant, west) 3.0: coal
    keeps no cost and wind its scalar (item 168)."""
    return _overlay(data, name="varcost_silent", base="coal_wind_ev", values=[
        ["unit__outputNode", ["wind_plant", "west"], "other_operational_cost", 3.0],
        ["unit__outputNode", ["coal_plant", "west"], "other_operational_cost",
         _pmap({"p2030": 7.0}, index_name="x")]])


def _patch_ladder_ann_depth2(data: dict) -> dict:
    """coal price_ladder_annual in the depth-2 form tier -> {price, quantity} (the same ladder in every period) in
    place of coal_ladder_annual's depth-3 period -> tier -> facet value with the same tiers (item 169)."""
    def tier(price: float, quantity: float) -> dict:
        return {"type": "map", "index_type": "str", "rank": 1, "index_name": "x",
                "data": [["price", price], ["quantity", quantity]]}

    ladder = {"index_type": "str", "rank": 2, "index_name": "tier",
              "data": [["1", tier(20.0, 100000.0)], ["2", tier(25.0, 100000.0)],
                       ["3", tier(30.0, 1e30)]]}
    data["parameter_values"] = [
        v for v in data["parameter_values"]
        if not (v[0] == "commodity" and v[1] == "coal" and v[2] == "price_ladder_annual" and v[4] == "ladder_ann_on")]
    return _overlay(data, name="ladder_ann_depth2", base="coal_ladder_annual",
                    values=[["commodity", "coal", "price_ladder_annual", ladder]])


def _patch_timeline_default(data: dict) -> dict:
    """base with the 2day timeset's timeset_duration (alternative ``init``) removed: the scenario then has one
    timeline (y2020) and no ``timeset_duration`` anywhere, so the single-timeline default (item 171) must apply
    for the DB-side timeline readers to give the same ``dt`` as today's CSV-seeded path."""
    data = dict(data)
    data["parameter_values"] = [
        v for v in data["parameter_values"]
        if not (v[0] == "timeset" and v[2] == "timeset_duration" and v[4] == "init")]
    return _overlay(data, name="timeline_default", base="base", values=[])


def _patch_lossless_market(data: dict) -> dict:
    """Two lossless lines between lw and commodity nodes, one written each way: the reverse flow in the commodity price, the CO2
    price and both CO2 caps (no other emitter) and a price ladder, and a *lower_limit* profile on it."""
    tier = {"type": "map", "index_type": "str", "rank": 1, "index_name": "field"}
    ladder = {"index_type": "str", "rank": 2, "index_name": "tier",
              "data": [["1", {**tier, "data": [["price", 10.0], ["quantity", 100000.0]]}],
                       ["2", {**tier, "data": [["price", 40.0], ["quantity", 1e30]]}]]}
    lines = {"to_market": ["lw", "mkt"], "from_fuel": ["fuel", "lw"]}
    return _overlay(
        data, name="lossless_market", base=_LL,
        entities=[["node", "mkt"], ["node", "fuel"], ["commodity", "power"], ["commodity", "gas_l"],
                  ["commodity__node", ["power", "mkt"]], ["commodity__node", ["gas_l", "fuel"]], ["group", "co2g"],
                  ["group__node", ["co2g", "mkt"]], ["profile", "floor"], ["connection__profile", ["from_fuel", "floor"]],
                  *(["connection", line] for line in lines),
                  *(["connection__node__node", [line, *nodes]] for line, nodes in lines.items())],
        values=[["node", "mkt", "node_type", "commodity"], ["node", "fuel", "node_type", "commodity"],
                ["commodity", "power", "price", 20.0], ["commodity", "power", "co2_content", 0.5],
                ["commodity", "gas_l", "price_method", "price_ladder_annual"],
                ["commodity", "gas_l", "price_ladder_annual", ladder],
                ["group", "co2g", "co2_method", "price_annual_cumulative"], ["group", "co2g", "co2_price", 30.0],
                ["group", "co2g", "co2_max_annual", 50000.0], ["group", "co2g", "co2_max_cumulative", 40000.0],
                ["profile", "floor", "profile", -0.1], ["connection__profile", ["from_fuel", "floor"], "profile_method", "lower_limit"],
                *(["connection", line, "transfer_method", "no_losses_no_variable_cost"] for line in lines),
                *(["connection", line, "existing", 50.0] for line in lines)])


def _patch_ladder_cum_silent(data: dict) -> dict:
    """coal price_ladder_cumulative with index_name ``x`` on both levels in place of coal_ladder_cumulative's
    labelled ``tier`` level (item 169)."""
    def tier(price: float, quantity: float) -> dict:
        return {"type": "map", "index_type": "str", "rank": 1, "index_name": "x",
                "data": [["price", price], ["quantity", quantity]]}

    ladder = {"index_type": "str", "rank": 2, "index_name": "x",
              "data": [["1", tier(20.0, 1000000.0)], ["2", tier(25.0, 1000000.0)],
                       ["3", tier(30.0, 1e30)]]}
    data["parameter_values"] = [
        v for v in data["parameter_values"]
        if not (v[0] == "commodity" and v[1] == "coal" and v[2] == "price_ladder_cumulative"
                and v[4] == "ladder_cum_on")]
    return _overlay(data, name="ladder_cum_silent", base="coal_ladder_cumulative",
                    values=[["commodity", "coal", "price_ladder_cumulative", ladder]])


def _patch_piecewise_single_line(data: dict) -> dict:
    """piecewise_linear units with one line (handled as min_load_efficiency units, params/_piecewise.py): the
    two-output coal_chp (outputs weighted 1 and 2) with a rising two-point curve and its automatic linear
    start-ups, and the direct coal_plant with a flat three-point curve (one line, constant efficiency), in a
    rolling solve (the rolls' slope and p_flow_upper are overwritten at the load boundary)."""
    def curve(points: list[tuple[float, float]]) -> dict:
        return {"index_type": "float", "data": [[k, v] for k, v in points]}

    return _overlay(
        data, name="piecewise_single_line", base=["init", "west", "coal", "coal_chp", "heat"],
        values=[["unit", "coal_chp", "conversion_method", "piecewise_linear"],
                ["unit", "coal_chp", "piecewise_linear_efficiency", curve([(0.3, 0.6), (1.0, 0.9)])],
                ["unit", "coal_chp", "min_load", 0.3],
                ["unit__outputNode", ["coal_chp", "west"], "conversion_flow_coeff", 1.0],
                ["unit__outputNode", ["coal_chp", "heat"], "conversion_flow_coeff", 2.0],
                ["unit", "coal_plant", "conversion_method", "piecewise_linear"],
                ["unit", "coal_plant", "piecewise_linear_efficiency",
                 curve([(0.2, 0.4), (0.6, 0.4), (1.0, 0.4)])],
                ["solve", "y2020_2day_dispatch", "solve_mode", "rolling_window"],
                ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", 24.0],
                ["solve", "y2020_2day_dispatch", "rolling_solve_jump", 12.0]])


def _patch_piecewise_multi_line(data: dict) -> dict:
    """piecewise_linear units with two or more lines (conversion_piecewise, model/core/): the direct coal_plant
    with a rising three-point curve (online form, linear start-ups; one input, one output: remapped, with a ramp
    limit and a ramp cost on its input acting on the output) and the two-output coal_chp with a falling
    three-point curve (capacity form: no online variables), in a rolling solve."""
    def curve(points: list[tuple[float, float]]) -> dict:
        return {"index_type": "float", "data": [[k, v] for k, v in points]}

    inp = ["coal_plant", "coal_market"]
    return _overlay(
        data, name="piecewise_multi_line", base=["init", "west", "coal", "coal_chp", "heat", "coal_min_load"],
        values=[["unit", "coal_plant", "conversion_method", "piecewise_linear"],
                ["unit", "coal_plant", "piecewise_linear_efficiency",
                 curve([(0.4, 0.30), (0.7, 0.40), (1.0, 0.42)])],
                ["unit__inputNode", inp, "ramp_method", "both"],
                ["unit__inputNode", inp, "ramp_speed_up", 0.01],
                ["unit__inputNode", inp, "ramp_speed_down", 0.01],
                ["unit__inputNode", inp, "ramp_cost", 2.0],
                ["unit", "coal_chp", "conversion_method", "piecewise_linear"],
                ["unit", "coal_chp", "piecewise_linear_efficiency",
                 curve([(0.2, 0.92), (0.6, 0.9), (1.0, 0.85)])],
                ["unit__outputNode", ["coal_chp", "west"], "conversion_flow_coeff", 1.0],
                ["unit__outputNode", ["coal_chp", "heat"], "conversion_flow_coeff", 2.0],
                ["solve", "y2020_2day_dispatch", "solve_mode", "rolling_window"],
                ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", 24.0],
                ["solve", "y2020_2day_dispatch", "rolling_solve_jump", 12.0]])


def _reduce_online(data: dict, name: str, heat_coeff: float) -> dict:
    """``reduce_unit_detail_method`` *online* on the 2-day dispatch: the direct min_load_efficiency coal_plant
    (coal_min_load; max_share_of_capacity 1, so M = 1) and the two-output coal_chp made a min_load_efficiency unit
    (efficiency 0.9, efficiency_at_min_load 0.6, min_load 0.3, linear start-ups) whose heat output has
    conversion_flow_coeff ``heat_coeff``: the weighted output per unit online W = max(1, heat_coeff) (the outputs
    filled in descending coefficient order up to the sum cap 1).  The fold (``_reduce_detail``) adds
    section / W to the slope."""
    return _overlay(
        data, name=name, base=["init", "west", "coal", "coal_chp", "heat", "coal_min_load"],
        values=[["unit", "coal_chp", "conversion_method", "min_load_efficiency"],
                ["unit", "coal_chp", "efficiency_at_min_load", 0.6],
                ["unit", "coal_chp", "min_load", 0.3],
                ["unit", "coal_chp", "startup_method", "linear"],
                ["unit__outputNode", ["coal_chp", "heat"], "conversion_flow_coeff", heat_coeff],
                ["solve", "y2020_2day_dispatch", "reduce_unit_detail_method", "online"]])


def _patch_reduce_online_w1(data: dict) -> dict:
    """:func:`_reduce_online` with W = 1 (both outputs weighted 1): the same LP as the fold slope + section."""
    return _reduce_online(data, "reduce_online_w1", 1.0)


def _patch_reduce_online_w2(data: dict) -> dict:
    """:func:`_reduce_online` with W = 2 (heat weighted 2): slope + section / 2 on coal_chp."""
    return _reduce_online(data, "reduce_online_w2", 2.0)
