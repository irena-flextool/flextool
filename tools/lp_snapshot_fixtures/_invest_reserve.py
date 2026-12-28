"""``lp_snapshot`` fixture patches: investment and retirement limits, multi-year chains, reserves and CHP floors.
"""
from __future__ import annotations

from ._common import _overlay, _pmap, _storage

_P4 = ("p2020", "p2025", "p2030", "p2035")


def _per(v: float) -> dict:
    return _pmap({d: v for d in _P4})


def _invest_retire_values(cls: str, ent: str, scale: float) -> list:
    """invest_retire_period_total limits (min AND max, period AND total)."""
    return [
        [cls, ent, "invest_method", "invest_retire_period_total"],
        [cls, ent, "invest_max_period", _per(400 * scale)],
        [cls, ent, "invest_min_period", _per(1 * scale)],
        [cls, ent, "invest_max_total", 900 * scale],
        [cls, ent, "invest_min_total", 2 * scale],
        [cls, ent, "retire_max_period", _per(20 * scale)],
        [cls, ent, "retire_min_period", _per(0.5 * scale)],
        [cls, ent, "retire_max_total", 40 * scale],
        [cls, ent, "retire_min_total", 1 * scale],
        # without a salvage value the entity gets no divest variable
        [cls, ent, "net_salvage_value", 100.0],
    ]


# ``group`` has no retire_* parameters in the schema, yet the engine reads group
# retire_{max,min}_{period,total} (p_group_retire_*, g_divest_total).  Registering them as extra
# parameter definitions in the patched JSON is the only way to reach those constraint families.
# c16b #5: group cumulative_{max,min}_capacity dropped from this list — they ARE schema parameters
# (the engine used to read an off-schema invest_{max,min}_cumulative instead; fixed).
_OFF_SCHEMA_GROUP_PARAMS = [
    ["group", name, "off-schema: read by the engine, absent from the schema"]
    for name in ("retire_max_period", "retire_min_period",
                 "retire_max_total", "retire_min_total")
]


def _group_limit_values(g: str) -> list:
    return [
        ["group", g, "invest_method", "invest_retire_period_total"],
        ["group", g, "invest_max_period", _per(5000.0)],
        ["group", g, "invest_min_period", _per(1.0)],
        ["group", g, "retire_max_period", _per(5000.0)],
        ["group", g, "retire_min_period", _per(0.1)],
        ["group", g, "invest_max_total", 9000.0],
        ["group", g, "invest_min_total", 2.0],
        ["group", g, "retire_max_total", 9000.0],
        ["group", g, "retire_min_total", 0.2],
    ]


def _patch_invest_limits(data: dict) -> dict:
    """Entity + group invest/retire limits (min and max, period and total),
    group cumulative capacity limits (schema parameters, c16b #5),
    flowGroup cumulative/instant flow limits — multi-period single-solve
    invest model."""
    return _overlay(
        data, name="invest_limits",
        base="network_coal_wind_battery_invest_cumulative",
        entities=[["group", "inv_g"], ["group__unit", ["inv_g", "coal_plant"]],
                  ["group__node", ["inv_g", "battery"]],
                  ["group", "cum_g"], ["group__unit", ["cum_g", "coal_plant"]],
                  ["group__node", ["cum_g", "battery"]]],
        param_defs=_OFF_SCHEMA_GROUP_PARAMS,
        values=(_invest_retire_values("unit", "coal_plant", 1.0)
                + _invest_retire_values("storage", "battery", 1.0)
                + _group_limit_values("inv_g")
                + [["group", "cum_g", "invest_method", "cumulative_limits"],
                   ["group", "cum_g", "cumulative_max_capacity", 50000.0],
                   ["group", "cum_g", "cumulative_min_capacity", 1.0],
                   ["flowGroup", "to_west_node", "max_cumulative_flow", 5000.0],
                   ["flowGroup", "to_west_node", "min_cumulative_flow", 1.0],
                   ["flowGroup", "to_west_node", "max_instant_flow", 5000.0],
                   ["flowGroup", "to_west_node", "min_instant_flow", 0.5]]))


def _patch_cumulative_capacity(data: dict) -> dict:
    """cumulative_min_capacity on a unit and a storage node (on top of the
    fixture's cumulative_max_capacity); flowGroup cumulative flow per
    period (map)."""
    return _overlay(
        data, name="cumulative_capacity",
        base="network_coal_wind_battery_invest_cumulative",
        values=[["unit", "coal_plant", "cumulative_min_capacity",
                 _per(510.0)],
                ["storage", "battery", "cumulative_min_capacity", _per(55.0)],
                ["flowGroup", "to_west_node", "max_cumulative_flow",
                 _per(5000.0)],
                ["flowGroup", "to_west_node", "min_cumulative_flow",
                 _per(1.0)]])


def _patch_stoch_invest_storage(data: dict) -> dict:
    """Recourse + non-anticipative invest window with an invest/divest
    storage node and a group with invest/retire limits."""
    store = _storage("store", unit_size_energy=1.0, number_of_existing_storages=20.0)
    return _overlay(
        data, name="stoch_invest_storage", base="hedge_na_divest",
        param_defs=_OFF_SCHEMA_GROUP_PARAMS,
        entities=[["node", "store"], ["connection", "store_conn"],
                  ["connection__node__node", ["store_conn", "elec", "store"]],
                  ["group", "inv_g"], ["group__unit", ["inv_g", "base"]],
                  ["group__node", ["inv_g", "store"]], *store[0]],
        values=[*store[1],
                ["storage", "store", "invest_method", "invest_retire_total"],
                # kept scalar: fixture stability
                ["storage", "store", "invest_cost_energy", 1.0],
                ["storage", "store", "invest_max_total", 50.0],
                ["storage", "store", "retire_max_total", 10.0],
                # c16a FA-12 (Q1): "base" is invest_retire_total too but never set its own
                # retire_max_total; once "store" sets the column, a missing value here would
                # read as 0 and raise.  Give it the same value explicitly (0 forbids divest,
                # which is what the fixture already got implicitly before this fix -- keeps
                # maxDivest_entity_total_path[base,*] byte-identical).
                ["unit", "base", "retire_max_total", 0.0],
                ["storage", "store", "net_salvage_value", 0.5],
                ["storage", "store", "discount_rate", 0.05],
                ["storage", "store", "lifetime_technical", 1.0],
                # The default before data version 86, which the patch relied on (the v86 upgrade writes it).
                ["storage", "store", "lifetime_method", "reinvest_automatic"],
                ["node", "store", "penalty_up", 10000.0],
                ["node", "store", "penalty_down", 10000.0],
                ["connection", "store_conn", "existing", 50.0],
                ["connection", "store_conn", "efficiency", 0.9],
                ["group", "inv_g", "invest_method",
                 "invest_retire_period_total"],
                ["group", "inv_g", "invest_max_period",
                 _pmap({"p2035": 500.0, "p2040": 500.0})],
                ["group", "inv_g", "invest_min_period",
                 _pmap({"p2035": 0.1, "p2040": 0.1})],
                ["group", "inv_g", "retire_max_period",
                 _pmap({"p2035": 500.0, "p2040": 500.0})],
                ["group", "inv_g", "invest_max_total", 900.0],
                ["group", "inv_g", "invest_min_total", 0.2],
                ["group", "inv_g", "retire_max_total", 900.0],
                # no group retire minimum: infeasible on this fixture; the
                # >= divest-group families are covered by invest_limits
                # (a >= divest-group total never takes the per-path form)
                ])


def _patch_multi_year_reinvest_choice(data: dict) -> dict:
    """c16a #2 probe: ``multi_year``'s coal_plant with a short lifetime (5y,
    down from 30) and ``lifetime_method reinvest_choice`` (down from the
    default ``reinvest_automatic``), so later solves of the chain reinvest
    in the same entity instead of just carrying the original build forward.
    ``invest_max_total`` stays the chain's existing 700 (``coal_invest``
    alternative).  Exercises ``maxInvest_entity_total``'s chain-prior
    subtraction: by solve 4, ``p_entity_invested[coal_plant]`` (every
    solve's reinvestment, Q10) grows past 700 — the pre-fix RHS ignored it
    and stayed 700 in every solve."""
    return _overlay(
        data, name="multi_year_reinvest_choice", base="multi_year",
        values=[["unit", "coal_plant", "lifetime_technical", 5.0],
                ["unit", "coal_plant", "lifetime_method", "reinvest_choice"]])


def _patch_model_discount_settings(data: dict) -> dict:
    """The model's discount settings away from their defaults on ``multi_year_reinvest_choice`` (a chain that
    invests and reinvests): ``social_discount_rate`` 0.03, ``discount_offset_investment`` 1 and
    ``discount_offset_operations`` 0.25, so the discount factors of investments and of operations both move (at a
    rate equal to the investors' discount_rate 0.05 the offset of the investment payments would cancel out)."""
    data = _patch_multi_year_reinvest_choice(data)
    return _overlay(
        data, name="model_discount_settings", base="multi_year_reinvest_choice",
        values=[["model", "flexTool", "social_discount_rate", 0.03],
                ["model", "flexTool", "discount_offset_investment", 1.0],
                ["model", "flexTool", "discount_offset_operations", 0.25]])


def _patch_life_extension_chain(data: dict) -> dict:
    """Life extension on ``multi_year_reinvest_choice``: coal_plant (existing 500 MW and the chain's investments,
    lifetime 5, ``reinvest_choice``) may extend a cohort reaching its end of life (``life_extension_cost`` 200,
    ``life_extension_years`` 10), so the chain prices, takes and carries extensions between its solves."""
    data = _patch_multi_year_reinvest_choice(data)
    return _overlay(
        data, name="life_extension_chain", base="multi_year_reinvest_choice",
        values=[["unit", "coal_plant", "life_extension_cost", 200.0],
                ["unit", "coal_plant", "life_extension_years", 10.0]])


def _patch_retire_built_chain(data: dict) -> dict:
    """Retirement of model-built capacity on ``multi_year_reinvest_choice``: coal_plant's ``invest_method``
    ``invest_retire_period_total`` (its invest limits kept; ``retire_max_period`` 200 MW, ``retire_max_total``
    500 MW) with a ``net_salvage_value`` of 100 and ``lifetime_technical`` 10, so the chain's built cohorts
    (``reinvest_choice``) get retirement columns and a settlement and the existing capacity a salvage.
    ``retire_min_period`` 50 MW in p2035, when only built capacity is in service, retires a built cohort early,
    and the retirement is carried to the last solve."""
    data = _patch_multi_year_reinvest_choice(data)
    return _overlay(
        data, name="retire_built_chain", base="multi_year_reinvest_choice",
        values=[["unit", "coal_plant", "invest_method", "invest_retire_period_total"],
                ["unit", "coal_plant", "lifetime_technical", 10.0],
                ["unit", "coal_plant", "retire_max_period", _per(200.0)],
                ["unit", "coal_plant", "retire_max_total", 500.0],
                ["unit", "coal_plant", "retire_min_period",
                 _pmap({"p2020": 0.0, "p2025": 0.0, "p2030": 0.0, "p2035": 50.0})],
                ["unit", "coal_plant", "net_salvage_value", 100.0]])


def _patch_invest_total_no_var(data: dict) -> dict:
    """c16a #28/#43 probe (review's ``i28_skip2``): ``wind_plant`` and
    ``battery_inverter`` switched to ``invest_no_limit`` (no entity-total
    row of their own), leaving ``x_unit`` (new, ``invest_total``, a
    ``construction_lead_time`` of 20 years: its capacity would start after
    the model horizon 2030, so no decision is offered -> no ``v_invest`` ->
    no ``maxInvest_entity_total`` row under #43; before #218 the missing
    ``invest_cost`` did this) and the storage node ``battery`` (``invest_total`` +
    ``invest_min_total`` 5 -> the #28 ``minInvest_entity_total_path_n`` row
    that used to need the process-side ``edd_invest_set`` to avoid a
    ``break`` skipping the node side entirely)."""
    return _overlay(
        data, name="invest_total_no_var", base="wind_battery_invest",
        entities=[["unit", "x_unit"], ["unit__outputNode", ["x_unit", "west"]]],
        values=[["unit", "wind_plant", "invest_method", "invest_no_limit"],
                ["unit", "wind_plant", "invest_cost", 1000.0],
                ["unit", "wind_plant", "lifetime_technical", 20.0],
                ["unit", "wind_plant", "lifetime_method", "reinvest_automatic"],  # the default before v86
                ["connection", "battery_inverter", "invest_method", "invest_no_limit"],
                ["unit", "x_unit", "invest_method", "invest_total"],
                ["unit", "x_unit", "invest_max_total", 10.0],
                ["unit", "x_unit", "existing", 1.0],
                ["unit", "x_unit", "construction_lead_time", 20.0],
                ["storage", "battery", "invest_min_total", 5.0]])


_CHP_CHAIN = ["init", "west", "coal_chp", "heat"]
_GAS_ENTITIES = [["commodity", "gas"], ["node", "gas_market"],
                 ["commodity__node", ["gas", "gas_market"]],
                 ["unit__inputNode", ["coal_chp", "gas_market"]]]


def _reserve(r: str, ud: str, group: str, providers: list,
             method: str = "timeseries_only", reservation: float = 50.0,
             penalty: float = 1000.0) -> tuple[list, list]:
    """Entities + values of reserve ``r``/``ud`` on ``group`` offered by
    ``providers`` = [(class, unit_or_connection, node), ...]."""
    grp = [r, ud, group]
    ents = [["upDown", ud], ["reserve", r], ["reserve__upDown__group", grp]]
    vals = [["reserve__upDown__group", grp, "reserve_method", method],
            ["reserve__upDown__group", grp, "penalty_reserve", penalty]]
    if reservation:
        vals.append(["reserve__upDown__group", grp, "reservation",
                     reservation])
    for cls, p, n in providers:
        rel = f"reserve__upDown__{cls}__node"
        ents.append([rel, [r, ud, p, n]])
        vals += [[rel, [r, ud, p, n], "max_share", 1.0],
                 [rel, [r, ud, p, n], "reliability", 1.0]]
    return ents, vals


#: The ratio-fixing user constraint of coal_chp, switched off in a fixture's override alternative.
_NO_CHP_FIX = [["constraint", ["coal_chp_fix"]]]


def _patch_reserve_floors(data: dict) -> dict:
    """Downward reserve on a direct and a two-output unit without online
    variables: minFlow_reserve / minFlow_reserve_arc."""
    ents, vals = _reserve("rx", "down", "electricity",
                          [("unit", "coal_plant", "west"),
                           ("unit", "coal_chp", "west")])
    return _overlay(
        data, name="reserve_floors",
        base=["init", "west", "coal", "coal_chp", "heat"], entities=ents,
        inactive=_NO_CHP_FIX,
        values=vals + [["node", "west", "inflow", -300.0]])


def _patch_reserve_up_online(data: dict) -> dict:
    """Upward reserve from a direct and a two-output unit with linear
    online variables: the reserve terms of maxFlow_online /
    maxOutputSum_online."""
    ents, vals = _reserve("ru", "up", "electricity",
                          [("unit", "coal_plant", "west"),
                           ("unit", "coal_chp", "west")])
    return _overlay(
        data, name="reserve_up_online",
        base=["init", "west", "coal", "coal_chp", "heat"], entities=ents,
        inactive=_NO_CHP_FIX,
        values=vals + [["node", "west", "inflow", -300.0],
                       ["node", "heat", "inflow", -500.0],
                       ["unit", "coal_plant", "startup_method", "linear"],
                       ["unit", "coal_plant", "min_load", 0.5],
                       ["unit", "coal_chp", "startup_method", "linear"],
                       ["unit", "coal_chp", "min_load", 0.4]])


def _chp_floor(data: dict, name: str, startup: str) -> dict:
    ents, vals = _reserve("rx", "down", "electricity",
                          [("unit", "coal_chp", "west")])
    return _overlay(
        data, name=name, base=_CHP_CHAIN, entities=_GAS_ENTITIES + ents,
        inactive=_NO_CHP_FIX,
        values=vals + [
            ["node", "gas_market", "node_type", "commodity"],
            ["commodity", "gas", "price", 100.0],
            ["node", "west", "inflow", -300.0],
            ["node", "heat", "inflow", -500.0],
            ["unit__outputNode", ["coal_chp", "west"], "min_share_of_min_load",
             0.5],
            ["unit__inputNode", ["coal_chp", "gas_market"],
             "input_share_min", 0.3],
            ["unit", "coal_chp", "startup_method", startup],
            ["unit", "coal_chp", "min_load", 0.4]])


def _patch_chp_floor_linear(data: dict) -> dict:
    """Online (linear) two-output unit with a per-output floor, downward
    reserve and an input mixing minimum."""
    return _chp_floor(data, "chp_floor_linear", "linear")


def _patch_chp_floor_integer(data: dict) -> dict:
    """As chp_floor_linear with integer (binary) online variables."""
    return _chp_floor(data, "chp_floor_integer", "integer")


def _patch_reserve_dynamic_n1_down(data: dict) -> dict:
    """Dynamic reserve (increase_reserve_ratio) and an n-1 DOWN reserve.  wind_plant and dr_increase_demand only make the
    requirement: max_share 0, which the upgrade to data version 90 writes on a link without one."""
    dyn = ["dyn", "up", "electricity"]
    n1d = ["n1d", "down", "electricity"]
    rel = "reserve__upDown__unit__node"
    ents = [["reserve", "dyn"], ["reserve__upDown__group", dyn],
            [rel, ["dyn", "up", "wind_plant", "west"]],
            [rel, ["dyn", "up", "coal_plant", "west"]],
            ["reserve", "n1d"], ["reserve__upDown__group", n1d],
            [rel, ["n1d", "down", "dr_increase_demand", "west"]],
            [rel, ["n1d", "down", "coal_plant", "west"]]]
    vals = [
        ["reserve__upDown__group", dyn, "reserve_method", "dynamic_only"],
        ["reserve__upDown__group", dyn, "penalty_reserve", 1.0],
        [rel, ["dyn", "up", "wind_plant", "west"], "increase_reserve_ratio",
         0.5],
        [rel, ["dyn", "up", "wind_plant", "west"], "max_share", 0.0],
        [rel, ["dyn", "up", "coal_plant", "west"], "max_share", 0.01],
        [rel, ["dyn", "up", "coal_plant", "west"], "reliability", 1.0],
        ["reserve__upDown__group", n1d, "reserve_method",
         "large_failure_only"],
        ["reserve__upDown__group", n1d, "penalty_reserve", 20000.0],
        [rel, ["n1d", "down", "dr_increase_demand", "west"],
         "large_failure_ratio", 1.0],
        [rel, ["n1d", "down", "dr_increase_demand", "west"], "max_share", 0.0],
        [rel, ["n1d", "down", "coal_plant", "west"], "max_share", 1.0],
        [rel, ["n1d", "down", "coal_plant", "west"], "reliability", 1.0],
        ["unit", "dr_increase_demand", "min_load", 0.8],
        ["unit", "dr_increase_demand", "startup_method", "linear"],
    ]
    # timeseries "activator" requirements on west_north: dynamic and n-1
    # reserves no longer need them to be active (demanded_reserves); kept
    # so the fixture's LP stays the same
    for r, ud in (("dyn", "up"), ("n1d", "down")):
        grp = [r, ud, "west_north"]
        ents.append(["reserve__upDown__group", grp])
        vals += [["reserve__upDown__group", grp, "reserve_method",
                  "timeseries_only"],
                 ["reserve__upDown__group", grp, "reservation", 1.0],
                 ["reserve__upDown__group", grp, "penalty_reserve", 20000.0]]
    return _overlay(
        data, name="reserve_dynamic_n1_down",
        base=["init", "west", "coal", "wind", "dr_increase_demand"],
        entities=ents, values=vals)


_REL_UNIT = "reserve__upDown__unit__node"
# e_boiler: a direct unit west -> heat (efficiency 0.5, 100 MW)
_E_BOILER = [["unit", "e_boiler"],
             ["unit__inputNode", ["e_boiler", "west"]],
             ["unit__outputNode", ["e_boiler", "heat"]]]
_E_BOILER_VALUES = [["unit", "e_boiler", "efficiency", 0.5],
                    ["unit", "e_boiler", "existing", 100.0],
                    ["node", "heat", "penalty_up", 1000.0]]


def _with_max_share(vals: list, rel: list, share: float) -> list:
    return [v for v in vals if not (v[1] == rel and v[2] == "max_share")] + [
        [_REL_UNIT, rel, "max_share", share]]


def _patch_reserve_input_side(data: dict) -> dict:
    """Downward reserve at the input node of a direct unit (e_boiler, linear
    online) and of an indirect unit (coal_chp fuel at coal_market, linear
    online): the source-side reserve in the arc capacity rows and
    max_share of the input capacity."""
    e1, v1 = _reserve("rd", "down", "electricity",
                      [("unit", "e_boiler", "west")], penalty=20000.0)
    e2, v2 = _reserve("rf", "down", "fuel",
                      [("unit", "coal_chp", "coal_market")],
                      reservation=300.0, penalty=20000.0)
    v1 = _with_max_share(v1, ["rd", "down", "e_boiler", "west"], 0.2)
    v2 = _with_max_share(v2, ["rf", "down", "coal_chp", "coal_market"], 0.5)
    return _overlay(
        data, name="reserve_input_side",
        base=["init", "west", "coal", "coal_chp", "heat"],
        entities=_E_BOILER + e1 + e2, inactive=_NO_CHP_FIX,
        values=_E_BOILER_VALUES + v1 + v2 + [
            ["unit", "e_boiler", "conversion_method", "constant_efficiency"],
            ["node", "west", "inflow", -250.0],
            ["unit", "e_boiler", "startup_method", "linear"],
            ["unit", "e_boiler", "min_load", 0.2],
            ["unit", "coal_chp", "startup_method", "linear"],
            ["unit", "coal_chp", "min_load", 0.4]])


def _patch_reserve_dynamic_demand(data: dict) -> dict:
    """Dynamic and n-1 requirements without any reservation: dz (up,
    dynamic_only, group increase_reserve_ratio 0.1 and e_boiler's
    consumption ratio 1 at west) and nz (down, large_failure_only,
    e_boiler's consumption fails); e_boiler is a min_load_efficiency unit
    with linear online variables."""
    grp_z = ["dz", "up", "electricity"]
    grp_n = ["nz", "down", "electricity"]
    ents = [["upDown", "up"], ["upDown", "down"], ["reserve", "dz"],
            ["reserve", "nz"], ["reserve__upDown__group", grp_z],
            ["reserve__upDown__group", grp_n]]
    vals = [["reserve__upDown__group", grp_z, "reserve_method", "dynamic_only"],
            ["reserve__upDown__group", grp_z, "penalty_reserve", 1000.0],
            ["reserve__upDown__group", grp_z, "increase_reserve_ratio", 0.1],
            ["reserve__upDown__group", grp_n, "reserve_method",
             "large_failure_only"],
            ["reserve__upDown__group", grp_n, "penalty_reserve", 1000.0]]
    for rel, extra in (
            (["dz", "up", "coal_plant", "west"], [("max_share", 0.1)]),
            (["dz", "up", "e_boiler", "west"],
             [("max_share", 0.0), ("increase_reserve_ratio", 1.0)]),
            (["nz", "down", "coal_plant", "west"], [("max_share", 1.0)]),
            (["nz", "down", "e_boiler", "west"],
             [("max_share", 0.0), ("large_failure_ratio", 1.0)])):
        ents.append([_REL_UNIT, rel])
        vals += [[_REL_UNIT, rel, "reliability", 1.0]]
        vals += [[_REL_UNIT, rel, k, v] for k, v in extra]
    return _overlay(
        data, name="reserve_dynamic_demand",
        base=["init", "west", "coal", "heat"], entities=_E_BOILER + ents,
        values=_E_BOILER_VALUES + vals + [
            ["unit", "e_boiler", "conversion_method", "min_load_efficiency"],
            ["unit", "e_boiler", "efficiency_at_min_load", 0.4],
            ["unit", "e_boiler", "min_load", 0.3],
            ["unit", "e_boiler", "startup_method", "linear"],
            ["node", "west", "inflow", -250.0]])


def _patch_reserve_storage_duration(data: dict) -> dict:
    """Up/down reserve from a storage-connected provider with a
    reserve_duration (energy-sustain constraints)."""
    e_up, v_up = _reserve("rs", "up", "electricity",
                          [("connection", "battery_inverter", "west")])
    e_dn, v_dn = _reserve("rs", "down", "electricity",
                          [("connection", "battery_inverter", "west")])
    vals = v_up + v_dn + [
        ["reserve__upDown__group", ["rs", "up", "electricity"],
         "reserve_duration", 2.0],
        ["reserve__upDown__group", ["rs", "down", "electricity"],
         "reserve_duration", 2.0]]
    return _overlay(data, name="reserve_storage_duration",
                    base="wind_battery", entities=e_up + e_dn, values=vals)


def _patch_stoch_na_reserve(data: dict) -> dict:
    """Reserve in the stochastic 2-day dispatch (non-anticipativity window
    over the realized part): non_anticipativity_reserve."""
    ents, vals = _reserve("r1", "up", "res_g",
                          [("unit", "coal_plant", "demand_node"),
                           ("unit", "gas_plant", "demand_node")],
                          reservation=100.0)
    return _overlay(data, name="stoch_na_reserve",
                    base="2_day_stochastic_dispatch",
                    entities=[["group", "res_g"],
                              ["group__node", ["res_g", "demand_node"]]]
                    + ents, values=vals)
