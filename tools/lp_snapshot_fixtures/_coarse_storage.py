"""``lp_snapshot`` fixture patches: coarse node groups, representative-period and stochastic storage, storage
start / end and sequences, existing-capacity maps and the built-in storages.
"""
from __future__ import annotations

from ._common import _chain, _overlay, _pmap, _storage, _tmap
from ._invest_reserve import _reserve
from ._ramp_aggregation import _RAMP_COAL, _nested, _patch_nested_fix_quantity

# ---- coarse new_stepduration groups (c15b: Q1 #11, #12, #33, #36, #8) ----

_ELZ_U = [["unit", "elz_u"], ["unit__inputNode", ["elz_u", "elec_A"]], ["unit__outputNode", ["elz_u", "h2_A"]],
          ["group__unit", ["daily_group", "elz_u"]]]


def _patch_coarse_explicit_unit(data: dict) -> dict:
    """lh2: unit elz_u (elec_A hourly -> h2_A daily) listed in daily_group: it still enters elec_A's hourly
    balance at every step (#36)."""
    return _overlay(data, name="coarse_explicit_unit", base="lh2_three_region", entities=_ELZ_U,
                    values=[["unit", "elz_u", "efficiency", 0.7], ["unit", "elz_u", "existing", 300.0],
                            ["unit", "elz_u", "conversion_method", "constant_efficiency"]])


def _patch_coarse_two_sink(data: dict) -> dict:
    """lh2: liquefier_A gets a second output lh2_B; both outputs are daily storage nodes and each node's coarse
    row holds only its own arcs (#8)."""
    return _overlay(data, name="coarse_two_sink", base="lh2_three_region",
                    entities=[["unit__outputNode", ["liquefier_A", "lh2_B"]]],
                    values=[["unit__outputNode", ["liquefier_A", "lh2_B"], "max_share_of_capacity", 0.5],
                            ["unit__outputNode", ["liquefier_A", "lh2_A"], "max_share_of_capacity", 0.5]])


def _coarse_dc_values(storage: bool) -> tuple[list, list]:
    four = _pmap({f"t000{i}": 1.0 for i in range(1, 5)}, "time")
    ents = [["timeline", "tl_dispatch"], ["group", "blk"], ["group__node", ["blk", "bus_14"]]]
    vals = [["timeline", "tl_dispatch", "timestep_duration", four],
            ["timeset", "ts_dispatch", "timeset_duration", _pmap({"t0001": 4.0}, "time")],
            ["node", "bus_14", "inflow", _tmap([-14.9, -40.0, -14.9, -40.0])],
            ["group", "blk", "new_stepduration", 2.0]]
    if storage:
        s_ents, s_vals = _storage("bus_14", unit_size_energy=100.0, number_of_existing_storages=1.0,
                                  storage_state_start=0.5, storage_start_end_method="fix_start")
        ents += s_ents
        vals += s_vals
    return ents, vals


def _patch_coarse_dc_storage(data: dict) -> dict:
    """case14 DC power flow on 4 hourly steps, bus_14 a storage node in a 2-h group: its coarse rows hold
    v_flow and v_flow_back of both lines at every hour (#33)."""
    ents, vals = _coarse_dc_values(True)
    return _overlay(data, name="coarse_dc_storage", base="dc_opf_test", entities=ents, values=vals)


def _patch_coarse_dc_nostorage(data: dict) -> dict:
    """as coarse_dc_storage with bus_14 a balance node: a coarse group works without a storage node."""
    ents, vals = _coarse_dc_values(False)
    return _overlay(data, name="coarse_dc_nostorage", base="dc_opf_test", entities=ents, values=vals)


def _patch_coarse_uc(data: dict) -> dict:
    """lh2: liquefier_A (h2_A daily -> lh2_A daily) with linear online: online variables on every hour (#12).
    Its 200 MW are 4 units of 50 MW."""
    return _overlay(data, name="coarse_uc", base="lh2_three_region",
                    values=[["unit", "liquefier_A", "startup_method", "linear"],
                            ["unit", "liquefier_A", "min_load", 0.3],
                            ["unit", "liquefier_A", "existing", 4.0],
                            ["unit", "liquefier_A", "virtual_unitsize", 50.0]])


_DAILY_BATTERY = [["group", "daily"], ["group__node", ["daily", "battery"]]]
_COARSE_BASE = ["init", "west", "wind", "coal", "battery"]


def _coarse_roll_values(jump: float) -> list:
    return [["group", "daily", "new_stepduration", 24.0],
            ["solve", "dispatch_fullYear_roll", "period_timeset", _pmap({"p2020": "fullYear"})],
            ["solve", "dispatch_fullYear_roll", "realized_periods",
             {"type": "array", "value_type": "str", "data": ["p2020"]}],
            ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", 48.0],
            ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", jump]]


def _patch_coarse_roll(data: dict) -> dict:
    """battery in a 24-h group, rolling dispatch over fullYear (horizon 48 h, jump 24 h): every roll has
    coarse rows and carries the battery state."""
    return _overlay(data, name="coarse_roll", base=_COARSE_BASE + ["fullYear", "dispatch_fullYear_roll"],
                    entities=_DAILY_BATTERY, values=_coarse_roll_values(24.0))


def _patch_coarse_roll_jump12(data: dict) -> dict:
    """as coarse_roll with jump 12 h: a coarse step ends at each roll's last realized step."""
    return _overlay(data, name="coarse_roll_jump12", base=_COARSE_BASE + ["fullYear", "dispatch_fullYear_roll"],
                    entities=_DAILY_BATTERY, values=_coarse_roll_values(12.0))


def _patch_coarse_two_groups(data: dict) -> dict:
    """battery in a 24-h group and ev_battery in a 48-h group on the 2-day dispatch: each node has its own
    coarse steps."""
    return _overlay(data, name="coarse_two_groups", base=_COARSE_BASE + ["ev"],
                    entities=_DAILY_BATTERY + [["group", "twoday"], ["group__node", ["twoday", "ev_battery"]]],
                    values=[["group", "daily", "new_stepduration", 24.0],
                            ["group", "twoday", "new_stepduration", 48.0]])


def _patch_coarse_solve_step(data: dict) -> dict:
    """battery in a 24-h group with the solve's new_stepduration = 2: only the battery is coarse (coarse is
    relative to the solve's step)."""
    return _overlay(data, name="coarse_solve_step", base=_COARSE_BASE, entities=_DAILY_BATTERY,
                    values=[["group", "daily", "new_stepduration", 24.0],
                            ["solve", "y2020_2day_dispatch", "new_stepduration", 2.0]])


def _patch_coarse_not_coarse(data: dict) -> dict:
    """battery in a group whose step equals the solve's step (1 h): not coarse, LP as without the group."""
    return _overlay(data, name="coarse_not_coarse", base=_COARSE_BASE, entities=_DAILY_BATTERY,
                    values=[["group", "daily", "new_stepduration", 1.0]])


def _patch_coarse_nested_fix_price(data: dict) -> dict:
    """nested invest (24 h) -> storage (6 h) -> rolling dispatch with battery fix_price and the battery in a
    12-h group: not coarse in the 24-h invest solve, coarse in the storage and dispatch solves; the dispatch
    reads the storage solve's coarse price."""
    data = _nested(data, "coarse_nested_fix_price_base", "fix_price")
    return _overlay(data, name="coarse_nested_fix_price", base="coarse_nested_fix_price_base",
                    entities=[["group", "half_day"], ["group__node", ["half_day", "battery"]]],
                    values=[["group", "half_day", "new_stepduration", 12.0]])


def _patch_bind_within_period_2p(data: dict) -> dict:
    """battery bind_within_period on two periods sharing the 5weeks timeset (five blocks per period, fix_start,
    use_reference_value): each period cycles on itself, blocks chain inside the period (item 124)."""
    return _overlay(data, name="bind_within_period_2p", base="wind_battery_invest",
                    values=[["storage", "battery", "storage_binding_method", "bind_within_period"]])


def _patch_rp_downgrade_within_solve(data: dict) -> dict:
    """lh2_three_region_rp_invest on the plain week168 timeset (no representative periods): the lh2 nodes'
    bind_within_solve_blended_weights is downgraded to bind_within_solve next to the plain bind_within_solve
    batteries; the downgraded nodes keep their state chain (item 127)."""
    sfx = "__lh2_three_region_rp_invest"
    return _overlay(data, name="rp_downgrade_within_solve", base="lh2_three_region_rp_invest", values=[
        ["solve", "lh2_rp_invest" + sfx, "period_timeset",
         {"type": "map", "index_type": "str", "index_name": "period", "rank": 1,
          "data": [["y2030", "week168"], ["y2040", "week168"]]}]]
        + [["storage", n, "storage_binding_method", "bind_within_solve_blended_weights"]
           for n in ("lh2_A", "lh2_B", "lh2_C")])


_RP_SOLVE = "lh2_rp_invest__lh2_three_region_rp_invest"
_RP_METHODS_MIX = {"lh2_A": "bind_within_solve_blended_weights", "lh2_B": "bind_forward_only_blended_weights",
                   "lh2_C": "bind_within_period_blended_weights"}


def _rp_stoch_branches(period: str, step: str, weights: dict) -> dict:
    def level(name: str, rows: list) -> dict:
        return {"type": "map", "index_type": "str", "index_name": name, "data": rows}
    return level("period", [[period, level("branch", [
        [b, level("analysis_time", [[step, level("realized", [["no", w]])]])] for b, w in weights.items()])]])


def _rp_stoch(data: dict, name: str, period: str, step: str) -> dict:
    """lh2_three_region_rp_invest with the three blended methods (lh2_A within_solve, lh2_B forward_only,
    lh2_C within_period) and two forecasts (0.3 / 0.7) opening at ``period`` / ``step``; lh2_B is in an
    include_stochastics group (its block starts are tied over the tie window) (items 125)."""
    return _overlay(data, name=name, base="lh2_three_region_rp_invest",
                    entities=[["group", "rp_stoch_g"], ["group__node", ["rp_stoch_g", "lh2_B"]]],
                    values=[["solve", _RP_SOLVE, "stochastic_branches",
                             _rp_stoch_branches(period, step, {"a": 0.3, "b": 0.7})],
                            # The forecasts are solved: deterministic, the default since 4.7.0, would ignore them.
                            ["solve", _RP_SOLVE, "dispatch_realization_method", "within_solve"],
                            ["group", "rp_stoch_g", "include_stochastics", "yes"]]
                    + [["storage", n, "storage_binding_method", m] for n, m in _RP_METHODS_MIX.items()])


def _patch_rp_stoch_midhorizon(data: dict) -> dict:
    """Forecasts open at y2040: each branch period's base-period chain continues from the trunk period y2030."""
    return _rp_stoch(data, "rp_stoch_midhorizon", "y2040", "t0049")


def _patch_rp_stoch_first_period(data: dict) -> dict:
    """Forecasts open at y2030 (the first period).  Every forecast starts lh2_B's chain from fix_start
    (rp_inter_period_start_fix), so no chain start is tied across them (``rp_stoch_free_start`` has the fan-start
    tie); an investment solve ties no operation either."""
    return _rp_stoch(data, "rp_stoch_first_period", "y2030", "t0001")


def _patch_rp_stoch_dispatch(data: dict) -> dict:
    """rp_stoch_first_period as a dispatch solve (``lh2_rp_dispatch``: the invest solve's settings without its invest
    periods) with the lh2 chains starting free: a solve that invests ties no operation, this one ties the forecasts
    over its committed window, so lh2_B's representative block starts are tied across the forecasts
    (non_anticipativity_rp_block_start)."""
    new = "lh2_rp_dispatch"
    data = _rp_stoch(data, "rp_stoch_dispatch_fan", "y2030", "t0001")
    copied = [r for r in data["parameter_values"] if r[0] == "solve" and r[1] == _RP_SOLVE
              and r[2] not in ("invest_periods", "realized_invest_periods")]
    data = _overlay(data, name="rp_stoch_dispatch", base="rp_stoch_dispatch_fan", entities=[["solve", new]],
                    values=[["model", "flexTool", "solves", {"type": "array", "value_type": "str", "data": [new]}]]
                    + [["storage", n, "storage_start_end_method", "fix_nothing"] for n in _RP_METHODS_MIX])
    # The packed values of the invest solve, under the new solve and in the override alternative.
    data["parameter_values"] += [["solve", new, r[2], r[3], "rp_stoch_dispatch"] for r in copied]
    return data


def _patch_rsd_storage_reserve(data: dict) -> dict:
    """The two-stage market design of ``rolling_separate_dispatch`` with a storage node in the stochastic group
    (``hydro_reservoir`` made a storage), an upward reserve on ``demand_node`` offered by the hydro, coal and gas
    units, and a linear-online unit (``gas_plant``, out of the group ``fix_in_uc`` whose units online the stochastic
    stage fixes): the ties of each roll of the stochastic stage and the realization rolls after them."""
    ents, vals = _reserve("rr", "up", "res_g",
                          [("unit", "hydro_plant", "demand_node"),
                           ("unit", "coal_plant", "demand_node"),
                           ("unit", "gas_plant", "demand_node")],
                          reservation=200.0)
    # The fixture's hydro_reservoir is a commodity node; its storage values (5000 MWh, start 0.5 fixed, reference
    # value 0.5) become a storage in the override alternative.
    hydro = _storage("hydro_reservoir", unit_size_energy=5000.0, number_of_existing_storages=1.0,
                     storage_solve_horizon_method="use_reference_value", storage_start_end_method="fix_start",
                     storage_state_reference_value=0.5, storage_state_start=0.5)
    return _overlay(
        data, name="rsd_storage_reserve", base="rolling_separate_dispatch",
        entities=[["group", "res_g"], ["group__node", ["res_g", "demand_node"]], *hydro[0]] + ents,
        values=vals + hydro[1] + [["node", "hydro_reservoir", "node_type", "balance"],
                                  ["unit", "gas_plant", "startup_method", "linear"]],
        inactive=[["group__unit", ["fix_in_uc", "gas_plant"]]])


def _patch_nested_rolling_storage_uc(data: dict) -> dict:
    """Nested invest -> rolling storage (48 h / 24 h, 6-h steps) -> rolling dispatch (24 h / 12 h) with the battery
    bind_forward_only + fix_start (no nested fix) and coal unit commitment (linear, min_load 0.4, min_uptime 8 h, ramp
    limit 0.002): the first dispatch roll under each later storage roll continues the storage level, the commitment,
    the ramp and the min up time history from the dispatch realised before it (carry routing)."""
    return _overlay(data, name="nested_rolling_storage_uc",
                    base="multi_fullYear_battery_nested_24h_invest_one_solve",
                    values=_RAMP_COAL + [
                        ["solve", "storage_fullYear_6h", "solve_mode", "rolling_window"],
                        ["solve", "storage_fullYear_6h", "rolling_solve_horizon", 48.0],
                        ["solve", "storage_fullYear_6h", "rolling_solve_jump", 24.0],
                        ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", 24.0],
                        ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", 12.0],
                        ["storage", "battery", "storage_nested_method", "fix_nothing"],
                        ["unit", "coal_plant", "startup_method", "linear"],
                        ["unit", "coal_plant", "min_load", 0.4],
                        ["unit", "coal_plant", "min_uptime", 8.0],
                        # the min up time applies only with its minimum_time_method
                        ["unit", "coal_plant", "minimum_time_method", "min_uptime"]])


def _patch_storage_sequence_start_end(data: dict) -> dict:
    """The 4-solve investment sequence (y2020 -> y2035) with the battery bind_forward_only + fix_start_end (start 0.1,
    end 0.3): y2020 starts from fix_start, y2025-y2035 continue from the realised state, and the solves whose horizon
    holds the model's last step (y2030: p2030 + p2035, and y2035) have storage_state_end_binding at p2035's end."""
    return _overlay(data, name="storage_sequence_start_end", base="wind_battery_invest_lifetime_renew_4solve",
                    values=[["storage", "battery", "storage_binding_method", "bind_forward_only"],
                            ["storage", "battery", "storage_start_end_method", "fix_start_end"],
                            ["storage", "battery", "storage_state_end", 0.3]])


def _patch_nested_fix_quantity_reference(data: dict) -> dict:
    """nested_fix_quantity with the battery use_reference_value 0.4: the dispatch rolls' ends are fixed by the
    storage solve, so the reference value yields there; the invest and storage solves keep it."""
    data = _nested(data, "nested_fix_quantity_reference_base", "fix_quantity")
    return _overlay(data, name="nested_fix_quantity_reference", base="nested_fix_quantity_reference_base",
                    values=[["storage", "battery", "storage_solve_horizon_method", "use_reference_value"]])


def _nested_unhanded(data: dict, name: str, values: list) -> dict:
    """nested_fix_quantity with the battery bind_within_solve + fix_start (start 0.1 of 50 MWh) and horizon method
    free, plus ``values``: the dispatch rolls start from fix_start, not from the storage solve's targets."""
    data = _patch_nested_fix_quantity(data)
    return _overlay(data, name=name, base="nested_fix_quantity", values=[
        ["storage", "battery", "storage_binding_method", "bind_within_solve"],
        ["storage", "battery", "storage_solve_horizon_method", "free"], *values])


def _periods(*periods: str) -> dict:
    return {"type": "array", "value_type": "str", "data": list(periods)}


def _patch_nested_close_share(data: dict) -> dict:
    """The storage solve realises p2030 + p2035 and hands only p2020 + p2025 to the dispatch, which realises p2020 +
    p2025 in one roll of 288 h (the four 72-h periods): the roll is the instance's first and closing one, its
    horizon ends at p2035 t0072 where no upper target lies, so the end is pinned at the fix_start share of the
    capacity in service (storage_state_roll_close_share, = 0.1 x 50 MWh)."""
    return _nested_unhanded(data, "nested_close_share", [
        ["solve", "storage_fullYear_6h", "plans_to_lower_solve_periods", _periods("p2020", "p2025")],
        ["solve", "storage_fullYear_6h", "realized_periods", _periods("p2030", "p2035")],
        ["solve", "dispatch_fullYear_roll", "realized_periods", _periods("p2020", "p2025")],
        ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", 288.0],
        ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", 288.0]])


def _patch_nested_anchor_share(data: dict) -> dict:
    """The storage solve hands p2025-p2035 but not p2020 (horizon 36 h, jump 24 h): the first dispatch roll's
    horizon ends at p2020 t0036, inside a period without an upper target, so it is anchored at least at the
    fix_start share of the capacity in service (storage_state_roll_anchor_share, >= 0.1 x 50 MWh)."""
    return _nested_unhanded(data, "nested_anchor_share", [
        ["solve", "storage_fullYear_6h", "plans_to_lower_solve_periods", _periods("p2025", "p2030", "p2035")],
        ["solve", "storage_fullYear_6h", "realized_periods", _periods("p2020", "p2025", "p2030", "p2035")]])


def _patch_storage_fix_start_end_blocks(data: dict) -> dict:
    """5weeks_battery_intraperiod_blocks with the battery fix_start_end (start 0.1, end 0.3): the binding method's loop
    is ignored, so the blocks chain forward from p2020 into p2025, the start is in the first block's balance and the
    end pin is on the last block of each period_last period."""
    return _overlay(data, name="storage_fix_start_end_blocks", base="5weeks_battery_intraperiod_blocks",
                    values=[["storage", "battery", "storage_start_end_method", "fix_start_end"],
                            ["storage", "battery", "storage_state_end", 0.3]])


def _patch_storage_fix_start_end_blocks_invest(data: dict) -> dict:
    """wind_battery_invest with the battery bind_intraperiod_blocks + fix_start_end, its end share (0.25) below its start
    share (0.5): the capacity built in the start period must return its start energy (storage_state_end_match_share, as for
    bind_forward_only)."""
    return _overlay(data, name="storage_fix_start_end_blocks_invest", base="wind_battery_invest",
                    values=[["storage", "battery", "storage_binding_method", "bind_intraperiod_blocks"],
                            ["storage", "battery", "storage_start_end_method", "fix_start_end"],
                            ["storage", "battery", "storage_state_start", 0.5],
                            ["storage", "battery", "storage_state_end", 0.25]])


def _patch_storage_fix_start_end_within_solve(data: dict) -> dict:
    """wind_battery_invest_lifetime_renew_4solve with the battery bind_within_solve + fix_start_end (start 0.1, end
    0.3): the solve ignores the cyclic method (bind_forward_only), so y2020 starts from fix_start, the later solves
    continue from the realised state and y2030 / y2035 (whose horizons hold the model's last step) have the end pin."""
    return _overlay(data, name="storage_fix_start_end_within_solve", base="wind_battery_invest_lifetime_renew_4solve",
                    values=[["storage", "battery", "storage_binding_method", "bind_within_solve"],
                            ["storage", "battery", "storage_start_end_method", "fix_start_end"],
                            ["storage", "battery", "storage_state_end", 0.3]])


def _battery_no_invest_chain(data: dict) -> list[str]:
    """``multi_year_one_solve_battery``'s alternatives without ``battery_invest`` (the battery has only its
    existing capacity, ``existing`` 50 in alternative ``battery``)."""
    return [a for a in _chain(data, "multi_year_one_solve_battery") if a != "battery_invest"]


def _patch_lp_mapex(data: dict) -> dict:
    """The four-period investment solve with the battery's existing capacity a period Map (60, 50, 35, 20 MWh):
    unit size 60 MWh and counts 1, 5/6, 7/12 and 1/3 (each the float whose product with 60 is the capacity)."""
    return _overlay(data, name="lp_mapex", base=_battery_no_invest_chain(data),
                    values=[["storage", "battery", "unit_size_energy", 60.0],
                            ["storage", "battery", "number_of_existing_storages",
                             _pmap({"p2020": 1.0, "p2025": 50.0 / 60.0, "p2030": 35.0 / 60.0,
                                    "p2035": 20.0 / 60.0})]])


def _patch_lp_vu_alt(data: dict) -> dict:
    """The battery's 50 existing units (alternative ``battery``) of a unit size 10 MWh set in a later alternative
    (capacity 500 MWh), with investment in units of 10 MWh."""
    return _overlay(data, name="lp_vu_alt", base=_battery_no_invest_chain(data),
                    values=[["storage", "battery", "unit_size_energy", 10.0],
                            ["storage", "battery", "number_of_existing_storages", 50.0],
                            ["storage", "battery", "invest_method", "invest_total"],
                            ["storage", "battery", "invest_max_total", 200.0],
                            ["storage", "battery", "invest_cost_energy", 200.0],
                            ["storage", "battery", "lifetime_technical", 10.0],
                            ["storage", "battery", "lifetime_method", "reinvest_automatic"],  # default before v86
                            ["storage", "battery", "discount_rate", 0.05]])


def _patch_rolling_intraperiod_blocks(data: dict) -> dict:
    """battery bind_intraperiod_blocks in the rolling fullYear dispatch over p2020 + p2025 (72 h each, horizon 96 h,
    jump 48 h): roll 0 holds p2020 whole (loops, cut at its realized end t0048) and chains into p2025; roll 1 starts
    from the carried level inside p2020 and holds p2025 whole (loops); roll 2 chains p2025 from the carry."""
    return _overlay(data, name="rolling_intraperiod_blocks",
                    base=["init", "west", "wind", "coal", "battery", "fullYear", "dispatch_fullYear_roll",
                          "bind_battery_intraperiod_blocks"],
                    values=[["solve", "dispatch_fullYear_roll", "period_timeset",
                             _pmap({"p2020": "fullYear", "p2025": "fullYear"})],
                            ["solve", "dispatch_fullYear_roll", "realized_periods",
                             {"type": "array", "value_type": "str", "data": ["p2020", "p2025"]}],
                            ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", 96.0],
                            ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", 48.0]])


def _patch_rolling_blocks_fix_start(data: dict) -> dict:
    """rolling_intraperiod_blocks with horizon 48 h, jump 24 h and the battery's horizon method free: roll 0 begins
    p2020 at its first step and holds it in part, so its blocks chain forward from fix_start and its horizon end is
    anchored at the fix_start share of the capacity (storage_state_roll_anchor_share); the later rolls continue from
    the carry."""
    data = _patch_rolling_intraperiod_blocks(data)
    return _overlay(data, name="rolling_blocks_fix_start", base="rolling_intraperiod_blocks", values=[
        ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", 48.0],
        ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", 24.0],
        ["storage", "battery", "storage_solve_horizon_method", "free"]])


def _patch_coarse_stoch(data: dict) -> dict:
    """stochastic 2-day dispatch with hydro_reservoir in a 24-h group: coarse rows in every period incl.
    the forecast branches."""
    return _overlay(data, name="coarse_stoch", base="2_day_stochastic_dispatch",
                    entities=[["group", "daily"], ["group__node", ["daily", "hydro_reservoir"]]],
                    values=[["group", "daily", "new_stepduration", 24.0]])


# Built-in storages (data version 85) on a small model of their own: tests.json alternative ``init`` (period p2020,
# solve y2020_2day_dispatch) with the timeset cut to ``steps`` 1-h steps, balance node ``elec`` (penalties 10 000),
# unit ``cheap`` (1000 MW, 10 CUR/MWh, available where ``cheap_avail`` says) and, unless ``peak`` is off, unit
# ``peak`` (200 MW, 100 CUR/MWh).  The storage ``S`` (or the battery node ``bat``) starts empty.  The hand-derived
# values of each are in tests/model/test_lp_snapshot_storage_fixtures.py.

def _storage_base(steps: int, inflow: list[float], cheap_avail: list[float], *, peak: bool = True,
                  invest: bool = False) -> tuple[list, list]:
    entities = [("node", "elec"), ("unit", "cheap"), ("unit__outputNode", ["cheap", "elec"])]
    values = [["timeset", "2day", "timeset_duration", _pmap({"t0001": float(steps)}, "time")],
              ["node", "elec", "node_type", "balance"],
              ["node", "elec", "inflow", _tmap(inflow)],
              ["unit", "cheap", "existing", 1000.0],
              ["unit", "cheap", "availability", _tmap(cheap_avail)],
              ["unit__outputNode", ["cheap", "elec"], "other_operational_cost", 10.0]]
    if peak:
        entities += [("unit", "peak"), ("unit__outputNode", ["peak", "elec"])]
        values += [["unit", "peak", "existing", 200.0],
                   ["unit__outputNode", ["peak", "elec"], "other_operational_cost", 100.0]]
    if invest:
        values.append(["solve", "y2020_2day_dispatch", "invest_periods", {"type": "array", "value_type": "str",
                                                                         "data": ["p2020"]}])
    return entities, values


def _builtin_storage(data: dict, name: str, base: tuple[list, list], **parameters) -> dict:
    """Storage ``S`` on ``elec`` with *parameters* (its state fixed empty at the start) over *base*."""
    entities, values = base
    raw = {"storage_start_end_method": "fix_start", "storage_state_start": 0.0, **parameters}
    return _overlay(data, name=name, base=["init"],
                    entities=[*entities, ("storage", "S"), ("storage__node", ["S", "elec"])],
                    values=[*values, *(["storage", "S", k, v] for k, v in raw.items())])


_INVEST_LOAD = dict(steps=8, inflow=[0.0] * 4 + [-10.0] * 4, cheap_avail=[1.0] * 4 + [0.0] * 4, peak=False,
                    invest=True)


def _patch_st_round_trip_invest(data: dict) -> dict:
    """round_trip invested from nothing with invest costs on the energy and the flow (each part on its own)."""
    return _builtin_storage(data, "st_round_trip_invest", _storage_base(**_INVEST_LOAD),
                            storage_method="round_trip_combined_limit", efficiency=0.81, unit_size_energy=100.0,
                            unit_size_flow=100.0, invest_method="invest_no_limit", lifetime_technical=20.0,
                            lifetime_method="reinvest_automatic",  # the default before data version 86
                            invest_cost_energy=1.0, invest_cost_flow=1.0)


def _patch_st_round_trip_exclusive_tv(data: dict) -> dict:
    """round_trip_exclusive_mip invested per part, time-varying efficiency (solver_mip_gap 1e-9: F is a small cost)."""
    ents, vals = _storage_base(**_INVEST_LOAD)
    gap = ["solve", "y2020_2day_dispatch", "solver_mip_gap", 1e-9]
    return _builtin_storage(data, "st_round_trip_exclusive_tv", (ents, [*vals, gap]), storage_method="round_trip_exclusive_mip",
                            efficiency=_tmap([0.64] * 4 + [0.25, 0.25, 0.64, 0.64]), unit_size_energy=100.0,
                            unit_size_flow=100.0, invest_method="invest_no_limit", lifetime_technical=20.0,
                            lifetime_method="reinvest_automatic",  # the default before data version 86
                            invest_cost_energy=1.0, invest_cost_flow=1.0)


def _patch_st_round_trip_kg_avail(data: dict) -> dict:
    """round_trip hydrogen tank in kg on the MWh node (unit_conversion 1/30 MWh/kg), existing, availability 0.5."""
    return _builtin_storage(data, "st_round_trip_kg_avail", _storage_base(2, [0.0, -1.0], [1.0, 0.0]),
                            storage_method="round_trip_combined_limit", unit_of_measure="kg", unit_conversion=1.0 / 30.0,
                            unit_size_energy=10.0, unit_size_flow=1.0, number_of_existing_storages=1.0,
                            efficiency=0.81, availability=0.5)


def _patch_st_flatten_battery(data: dict) -> dict:
    """node_is_the_storage battery: node ``bat`` (no slack) and a regular connection ``link`` elec - bat that
    ``flextool-flatten-storages`` converts into a built-in storage on elec (``snapshot --flatten``)."""
    entities, values = _storage_base(2, [0.0, -80.0], [1.0, 0.0])
    ents, vals = _storage("bat", unit_size_energy=100.0, number_of_existing_storages=1.0,
                          storage_start_end_method="fix_start", storage_state_start=0.0)
    return _overlay(data, name="st_flatten_battery", base=["init"],
                    entities=[*entities, ("node", "bat"), *ents, ("connection", "link"),
                              ("connection__node__node", ["link", "elec", "bat"])],
                    values=[*values, ["node", "bat", "node_type", "balance"], ["node", "bat", "penalty_method", "off"],
                            *vals, ["connection", "link", "efficiency", 0.9],
                            ["connection", "link", "virtual_unitsize", 22.5], ["connection", "link", "existing", 1.0],
                            ["connection", "link", "transfer_method", "regular"]])
