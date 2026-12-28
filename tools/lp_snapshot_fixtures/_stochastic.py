"""``lp_snapshot`` fixture patches: stochastic branches and realization rolls, CO2 limits, price ladders, flow-group
limits and the other commodity and profile families.
"""
from __future__ import annotations

import base64
import json

from ._common import _overlay, _pmap
from ._invest_reserve import _patch_stoch_na_reserve

def _stoch_rank3(values: dict) -> dict:
    """3-level ``branch -> analysis_time -> time`` map, constant per branch over the fixture's
    48 hourly timesteps (``t0001``..``t0048``), analysis time ``t0001`` -- the stochastic-time
    (rank-3) shape ``docs/how_to/stochastics.md`` "Single solve stochastics" describes.  Every nested level
    needs its own explicit ``"type": "map"`` (unlike :func:`_pmap`'s single, unnested level)."""
    def level(name: str, data: list) -> dict:
        return {"type": "map", "index_type": "str", "index_name": name, "data": data}
    return level("branch", [
        [b, level("analysis_time", [
            ["t0001", level("time", [[f"t{i:04d}", v] for i in range(1, 49)])]])]
        for b, v in values.items()])


def _realized_branch_override() -> dict:
    """``2day_dispatch``'s ``stochastic_branches`` with branch ``realized`` flagged ``realized: yes``.

    The designation feeds the realization solve the engine adds after the stochastic solve: it
    dispatches ``period1`` with the realized branch's data (:func:`_patch_stoch_rank3_anchor`)."""
    branches = ("realized", "upper", "lower", "mid")
    return {"index_type": "str", "data": [
        ["period1", {"type": "map", "index_type": "str", "data": [
            [b, {"type": "map", "index_type": "str", "data": [
                ["t0001", {"type": "map", "index_type": "str",
                          "data": [["yes" if b == "realized" else "no", 1.0]]}]]}]
            for b in branches]}]]}


def _patch_stoch_rank3_anchor(data: dict) -> dict:
    """Stochastic-time availability on the stochastic 2-day dispatch: branch ``realized`` of this
    cohort is flagged ``realized: yes`` (:func:`_realized_branch_override`), so the realization
    solve dispatches ``period1`` with ITS value (0.9) on every maxFlow RHS row, not the unit
    ``param_def1`` default (availability 1.0) and not any other branch's value.  The stochastic
    solve's forecast branch periods (``period1_{upper,lower,mid}``) take their own values; the
    period label ``period1`` has no dispatch there."""
    return _overlay(
        data, name="stoch_rank3_anchor", base="2_day_stochastic_dispatch",
        entities=[["group__unit", ["add_stochastics", "coal_plant"]]],
        values=[["unit", "coal_plant", "availability",
                 _stoch_rank3({"realized": 0.9, "upper": 0.8, "lower": 0.7, "mid": 0.6})],
                ["solve", "2day_dispatch", "stochastic_branches", _realized_branch_override()]])


def _patch_stoch_rank3_profile_anchor(data: dict) -> dict:
    """Stochastic-time ``profile.profile`` on the stochastic 2-day dispatch: branch ``realized`` of
    this cohort is flagged ``realized: yes`` (:func:`_realized_branch_override`), so the realization
    solve dispatches ``period1`` with ITS ``wind`` profile value (0.9) wherever the profile cascade
    resolves it, not the scalar / time-series fallback and not any other branch's value
    (``profile.profile`` goes through its own cascade, ``flextool/engine/preprocess/params/_profiles.py``,
    not the generic ``pbt_*`` path :func:`_patch_stoch_rank3_anchor` proves).  ``wind_plant`` /
    ``demand_node`` / ``wind`` and its ``add_stochastics`` group membership are already wired in the
    base fixture."""
    return _overlay(
        data, name="stoch_rank3_profile_anchor", base="2_day_stochastic_dispatch",
        values=[["profile", "wind", "profile",
                 _stoch_rank3({"realized": 0.9, "upper": 0.8, "lower": 0.7, "mid": 0.6})],
                ["solve", "2day_dispatch", "stochastic_branches", _realized_branch_override()]])


def _patch_stoch_na_reserve_designated(data: dict) -> dict:
    """:func:`_patch_stoch_na_reserve` with branch ``realized`` flagged ``realized: yes``
    (:func:`_realized_branch_override`) and ``coal_plant`` online (linear startups): the realization
    solve the engine adds after the stochastic solve pins its units online (``online_fix_eq``) to the
    stochastic solve's reference forecast on the tied steps; it pins no reserve (no ``v_reserve`` pin row)."""
    data = _patch_stoch_na_reserve(data)
    return _overlay(
        data, name="stoch_na_reserve_designated", base="stoch_na_reserve",
        values=[["unit", "coal_plant", "startup_method", "linear"],
                ["solve", "2day_dispatch", "stochastic_branches", _realized_branch_override()]])


def _patch_chp_misc(data: dict) -> dict:
    """greater_than user constraint, balance_within_period node and ramp
    limits on both the input and the output side of a unit."""
    return _overlay(
        data, name="chp_misc",
        base=["init", "west", "coal", "coal_chp", "heat"],
        values=[
            ["constraint", "coal_chp_fix", "sense", "greater_than"],
            ["node", "heat", "node_type", "balance_within_period"],
            ["unit__outputNode", ["coal_plant", "west"], "ramp_method",
             "ramp_limit"],
            ["unit__outputNode", ["coal_plant", "west"], "ramp_speed_up",
             0.2],
            ["unit__outputNode", ["coal_plant", "west"], "ramp_speed_down",
             0.2],
            ["unit__inputNode", ["coal_plant", "coal_market"], "ramp_method",
             "ramp_limit"],
            ["unit__inputNode", ["coal_plant", "coal_market"],
             "ramp_speed_up", 0.3],
            ["unit__inputNode", ["coal_plant", "coal_market"],
             "ramp_speed_down", 0.3]])


def _patch_profiles(data: dict) -> dict:
    """fixed / lower_limit flow profiles and a fixed storage-state
    profile (the EV fixture keeps its upper/lower state profiles)."""
    return _overlay(
        data, name="profiles",
        base="coal_wind_ev",
        entities=[["profile", "coal_floor"], ["profile", "ev_fix"],
                  ["unit__node__profile", ["coal_plant", "west",
                                           "coal_floor"]],
                  ["storage__profile", ["ev_battery", "ev_fix"]]],
        values=[["profile", "coal_floor", "profile", 0.1],
                ["unit__node__profile", ["coal_plant", "west", "coal_floor"],
                 "profile_method", "lower_limit"],
                ["unit__node__profile", ["wind_plant", "west",
                                         "wind_profile"],
                 "profile_method", "fixed"],
                # between the EV state lower (<= 0.5) and upper (>= 0.6)
                ["profile", "ev_fix", "profile", 0.55],
                ["storage__profile", ["ev_battery", "ev_fix"],
                 "profile_method", "fixed"]])


def _patch_co2_period_total(data: dict) -> dict:
    """co2_method annual_cumulative: co2_max_annual AND co2_max_cumulative."""
    return _overlay(
        data, name="co2_period_total", base="multi_year_one_solve_co2_limit",
        values=[["group", "co2_limit", "co2_method", "annual_cumulative"],
                ["group", "co2_limit", "co2_max_cumulative", 2.0e7]])


def _patch_co2_cap_minload(data: dict) -> dict:
    """CO2 price, annual cap and cumulative cap on a min_load_efficiency unit
    (linear online): the section fuel of the units online in
    co2_price_eff, co2_max_annual and co2_max_cumulative."""
    return _overlay(
        data, name="co2_cap_minload",
        base=["init", "west", "coal", "co2_limit", "coal_min_load"],
        values=[["group", "co2_limit", "co2_method", "price_annual_cumulative"],
                ["group", "co2_limit", "co2_price", 10.0],
                ["group", "co2_limit", "co2_max_cumulative", 2.5e6]])


def _patch_co2_stoch_total(data: dict) -> dict:
    """co2_max_cumulative (group__node = coal_market) on the stochastic 2-day dispatch -- Q16 (#52)
    per-path proof: before the fix the whole-horizon cap summed every forecast branch's
    emissions into one shared row (over-tightens by about the branch count)."""
    return _overlay(
        data, name="co2_stoch_total", base="2_day_stochastic_dispatch",
        entities=[["group", "co2_limit"],
                  ["group__node", ["co2_limit", "coal_market"]]],
        values=[["commodity", "coal", "co2_content", 0.34],
                ["group", "co2_limit", "co2_method", "cumulative"],
                ["group", "co2_limit", "co2_max_cumulative", 1.0e6]])


def _patch_co2_period_stoch_rolling(data: dict) -> dict:
    """co2_max_annual (group__node = gas_market) on the rolling stochastic week (horizon 96 h, jump 24 h, a
    fan in every roll plus the realization rolls): each forecast's cap counts its period's realized hours
    (f_d_k) and continues from the realized emissions of the earlier realization rolls (#59)."""
    return _overlay(
        data, name="co2_period_stoch_rolling", base="1_week_rolling_wind",
        entities=[["group", "co2_limit"],
                  ["group__node", ["co2_limit", "gas_market"]]],
        values=[["commodity", "gas", "co2_content", 0.2],
                ["group", "co2_limit", "co2_method", "annual"],
                ["group", "co2_limit", "co2_max_annual", _pmap({"period1": 2.0e6})]])


def _patch_scale_in_proportion_stoch_rolling(data: dict) -> dict:
    """scale_in_proportion on the rolling stochastic week: demand_node has a constant -3000 MW on a timeline of a whole
    year (8760 h), so ``annual_flow`` 13,140,000 MWh halves it to -1500 MW in every step of every roll, of its forecast
    periods and of the realization rolls."""
    return _overlay(
        data, name="scale_in_proportion_stoch_rolling", base="1_week_rolling_wind",
        values=[["node", "demand_node", "inflow_method", "scale_in_proportion"],
                ["node", "demand_node", "annual_flow", 13_140_000.0]])


def _patch_ladder_cum_stoch_rolling(data: dict) -> dict:
    """price_ladder_cumulative on gas (tier 1 at 5 up to 5e7 per year, tier 2 at 7 unlimited) on the rolling
    stochastic week: each stochastic roll keeps one cumulative tier cap per forecast path, RHS
    q·(24k + min(96, 168 - 24k))/8760 minus the realized purchases (#58)."""
    ladder = {"index_type": "str", "rank": 2, "index_name": "tier",
              "data": [["1", {"type": "map", "index_type": "str", "rank": 1,
                               "data": [["price", 5.0], ["quantity", 5.0e7]]}],
                       ["2", {"type": "map", "index_type": "str", "rank": 1,
                              "data": [["price", 7.0], ["quantity", float("inf")]]}]]}
    return _overlay(
        data, name="ladder_cum_stoch_rolling", base="1_week_rolling_wind",
        values=[["commodity", "gas", "price_method", "price_ladder_cumulative"],
                ["commodity", "gas", "price_ladder_cumulative", ladder]])


def _patch_co2_total_stoch_rolling(data: dict) -> dict:
    """co2_max_cumulative (group__node = gas_market, 1e7 t) on the rolling stochastic week: each stochastic roll keeps
    one row per forecast path, every path with the whole remaining budget (#52)."""
    return _overlay(
        data, name="co2_total_stoch_rolling", base="1_week_rolling_wind",
        entities=[["group", "co2_limit"],
                  ["group__node", ["co2_limit", "gas_market"]]],
        values=[["commodity", "gas", "co2_content", 0.2],
                ["group", "co2_limit", "co2_method", "cumulative"],
                ["group", "co2_limit", "co2_max_cumulative", 1.0e7]])


def _patch_flowgroup_cum_stoch_rolling(data: dict) -> dict:
    """flowGroup max_cumulative_flow on gas_plant's fuel arc on the rolling stochastic week: each stochastic roll
    keeps one maxCumulative_flow_solve row per forecast path."""
    return _overlay(
        data, name="flowgroup_cum_stoch_rolling", base="1_week_rolling_wind",
        entities=[["flowGroup", "gas_fuel"],
                  ["flowGroup__unit__node", ["gas_fuel", "gas_plant", "gas_market"]]],
        values=[["flowGroup", "gas_fuel", "max_cumulative_flow", 1.0e6]])


def _patch_rk_period_node(data: dict) -> dict:
    """The period-level families a split realization roll sums over a path, on the rolling stochastic week (horizon
    96 h, jump 24 h): co2_max_annual on gas_market (2e6 t), the annual price ladder on coal (tier 1 at 14 up to 1e7
    MWh/a, tier 2 at 18), max_cumulative_flow of period1 on coal_plant's output (1500 MW), a balance_within_period
    node ``water`` (inflow 200 MW) feeding ``water_plant`` (300 MW) into demand_node.  The baseline of the realization
    rolls."""
    ladder = {"index_type": "str", "rank": 2, "index_name": "tier",
              "data": [["1", {"type": "map", "index_type": "str", "rank": 1,
                               "data": [["price", 14.0], ["quantity", 1.0e7]]}],
                       ["2", {"type": "map", "index_type": "str", "rank": 1,
                              "data": [["price", 18.0], ["quantity", float("inf")]]}]]}
    return _overlay(
        data, name="rk_period_node", base="1_week_rolling_wind",
        entities=[["group", "co2_limit"], ["group__node", ["co2_limit", "gas_market"]],
                  ["flowGroup", "coal_out"],
                  ["flowGroup__unit__node", ["coal_out", "coal_plant", "demand_node"]],
                  ["node", "water"], ["unit", "water_plant"],
                  ["unit__inputNode", ["water_plant", "water"]],
                  ["unit__outputNode", ["water_plant", "demand_node"]]],
        values=[["commodity", "gas", "co2_content", 0.2],
                ["group", "co2_limit", "co2_method", "annual"],
                ["group", "co2_limit", "co2_max_annual", _pmap({"period1": 2.0e6})],
                ["commodity", "coal", "price_method", "price_ladder_annual"],
                ["commodity", "coal", "price_ladder_annual", ladder],
                ["flowGroup", "coal_out", "max_cumulative_flow", _pmap({"period1": 1500.0})],
                ["node", "water", "node_type", "balance_within_period"],
                ["node", "water", "inflow", 200.0],
                ["node", "water", "penalty_up", 5000.0],
                ["node", "water", "penalty_down", 5000.0],
                ["unit", "water_plant", "efficiency", 1.0],
                ["unit", "water_plant", "existing", 300.0]])


def _rk_seam(data: dict, name: str, values: list) -> dict:
    """The rolling stochastic week (``1_week_rolling_wind``) with *values* on top: the realization-roll seam patches."""
    return _overlay(data, name=name, base="1_week_rolling_wind", values=values)


_RK_WEEK = "1week_rolling"


def _patch_rk_storage_cycle(data: dict) -> dict:
    """hydro_reservoir bind_within_period on the rolling stochastic week (horizon 96 h, jump 24 h): every roll holds
    period1 in part, so its part in the roll cycles and closes per scope.  Today's LPs; the baseline of the
    realization rolls (each path closes its period part)."""
    return _rk_seam(data, "rk_storage_cycle",
                    [["storage", "hydro_reservoir", "storage_binding_method", "bind_within_period"]])


def _patch_rk_blocks(data: dict) -> dict:
    """hydro_reservoir bind_intraperiod_blocks with period1 cut to 96 h (one timeset block t0001-t0096): roll 0
    (horizon 96 h) holds the period whole, so its blocks loop; rolls 1-3 hold it in part and chain forward.  Today's
    LPs; the baseline of the realization rolls (the loop closes per path)."""
    return _rk_seam(data, "rk_blocks",
                    [["storage", "hydro_reservoir", "storage_binding_method", "bind_intraperiod_blocks"],
                     ["timeset", "1week", "timeset_duration", _pmap({"t0001": 96.0}, "time")]])


def _patch_rk_delay(data: dict) -> dict:
    """gas_plant with a 2 h delay on the rolling stochastic week: realization rolls whose first steps take the delayed
    flows realized before them and whose tails take the jump's (no wrap)."""
    return _rk_seam(data, "rk_delay", [["unit", "gas_plant", "delay", 2.0]])


def _authored(data: dict, cls: str, ent, param: str, alt: str):
    """The decoded value of *param* of *ent* in alternative *alt* of the fixture JSON."""
    row = next(r for r in data["parameter_values"] if r[:3] == [cls, ent, param] and r[4] == alt)
    return json.loads(base64.b64decode(row[3][0]))


def _patch_rk_jump1(data: dict) -> dict:
    """Jump 1 h, horizon 2 h on period1 cut to 4 h (t0001-t0004), hydro_reservoir bind_intraperiod_blocks: four
    rolls, the last holding one step of the period in part (a chain start without a block lag, item 310).  Every
    branch is made at each roll start t0001-t0004 (weights and realized flags as at t0001), each series made at
    t000k covering t000k-t0004 with the values of the series made at t0001.  Today's LPs; the baseline of one-step
    realization rolls."""
    steps = [f"t{i:04d}" for i in range(1, 5)]
    fan = _authored(data, "solve", _RK_WEEK, "stochastic_branches", _RK_WEEK)
    for branch in fan["data"][0][1]["data"]:
        first = branch[1]["data"][0][1]
        branch[1]["data"] = [[at, first] for at in steps]
    profile = _authored(data, "profile", "wind", "profile", _RK_WEEK)
    for branch in profile["data"]:
        series = dict(branch[1]["data"][0][1]["data"])
        branch[1]["data"] = [[at, {"type": "map", **_pmap({t: series[t] for t in steps[k:]}, "time")}]
                             for k, at in enumerate(steps)]
    return _rk_seam(data, "rk_jump1",
                    [["storage", "hydro_reservoir", "storage_binding_method", "bind_intraperiod_blocks"],
                     ["timeset", "1week", "timeset_duration", _pmap({"t0001": 4.0}, "time")],
                     ["solve", _RK_WEEK, "rolling_solve_horizon", 2.0],
                     ["solve", _RK_WEEK, "rolling_solve_jump", 1.0],
                     ["solve", _RK_WEEK, "stochastic_branches", fan],
                     ["profile", "wind", "profile", profile]])


def _patch_capacity_margin_stoch(data: dict) -> dict:
    """Manual capacity margin (group cm_g = elec, margin 1e5 MW, penalty 1) on the recourse-invest fan (branch
    weights high 1 : low 3): each forecast branch period keeps its own slack, priced with its branch weight
    (#83)."""
    return _overlay(
        data, name="capacity_margin_stoch", base="recourse",
        entities=[["group", "cm_g"],
                  ["group__node", ["cm_g", "elec"]]],
        values=[["group", "cm_g", "capacity_margin_absolute", 1.0e5],
                ["group", "cm_g", "capacity_margin_method", "absolute"],
                ["group", "cm_g", "penalty_capacity_margin", 1.0]])


def _patch_ladder_stoch_cumulative(data: dict) -> dict:
    """price_ladder_cumulative on the coal commodity of the stochastic 2-day dispatch -- Q16
    (#58) per-path proof: before the fix the tier's cumulative cap summed every forecast
    branch's f_d_k into one shared row (RHS = Q times the branch count, not Q once)."""
    ladder = {"index_type": "str", "rank": 2, "index_name": "tier",
              "data": [["1", {"type": "map", "index_type": "str", "rank": 1,
                               "data": [["price", 20.0], ["quantity", 1000000.0]]}],
                       ["2", {"type": "map", "index_type": "str", "rank": 1,
                              "data": [["price", 30.0], ["quantity", float("inf")]]}]]}
    return _overlay(
        data, name="ladder_stoch_cumulative", base="2_day_stochastic_dispatch",
        values=[["commodity", "coal", "price_method", "price_ladder_cumulative"],
                ["commodity", "coal", "price_ladder_cumulative", ladder]])


def _patch_flowgroup_minload_weighted(data: dict) -> dict:
    """flowGroup cumulative flow limits on a min_load_efficiency unit under non-uniform
    timestep weights: both the per-period and per-solve rows gain the step's timestep_weight
    (and, for the solve row, the period's years-represented ratio), and the flow group's net
    flow counts the min-load section fuel, same as nodeBalance_eq."""
    return _overlay(
        data, name="flowgroup_minload_weighted",
        base=["init", "west", "coal", "coal_min_load", "weighted_2day"],
        entities=[["flowGroup", "coal_fuel"],
                  ["flowGroup__unit__node", ["coal_fuel", "coal_plant", "coal_market"]]],
        values=[["unit", "coal_plant", "startup_method", "linear"],
                ["unit", "coal_plant", "min_load", 0.5],
                ["flowGroup", "coal_fuel", "min_cumulative_flow", _pmap({"p2020": -50.0})],
                ["flowGroup", "coal_fuel", "max_cumulative_flow", 1000.0]])


def _patch_flowgroup_stochastic_path(data: dict) -> dict:
    """flowGroup max_cumulative_flow on the recourse fan-at-p2035 topology (base/stoch/ws/
    na_window/divest): {max,min}Cumulative_flow_solve gains a per-leaf _path row instead of
    one row pooling every scenario's flow against a shared cap."""
    return _overlay(
        data, name="flowgroup_stochastic_path",
        base=["init", "base", "stoch", "ws", "na_window", "divest"],
        entities=[["flowGroup", "base_flow"],
                  ["flowGroup__unit__node", ["base_flow", "base", "elec"]]],
        values=[["flowGroup", "base_flow", "max_cumulative_flow", 100000.0]])


def _patch_co2_period_rolling(data: dict) -> dict:
    """co2_max_annual in a rolling solve over two periods (p2020 and
    p2025, 2 days each, horizon 30 h / jump 6 h): rolls inside one
    period, rolls across the period boundary and the truncated tail."""
    s = "y2020_2day_dispatch"
    return _overlay(
        data, name="co2_period_rolling", base="coal_co2_limit",
        values=[["group", "co2_limit", "co2_max_annual",
                 _pmap({"p2020": 1.0e6, "p2025": 0.5e6})],
                ["solve", s, "period_timeset",
                 _pmap({"p2020": "2day", "p2025": "2day"})],
                ["solve", s, "realized_periods",
                 {"type": "array", "value_type": "str",
                  "index_name": "period", "data": ["p2020", "p2025"]}],
                ["solve", s, "solve_mode", "rolling_window"],
                ["solve", s, "rolling_solve_horizon", 30.0],
                ["solve", s, "rolling_solve_jump", 6.0]])


def _patch_negcap_indirect(data: dict) -> dict:
    """Negative-capacity unit made indirect (second output):
    maxOutputSum_negCap."""
    return _overlay(
        data, name="negcap_indirect",
        base=["init", "west", "heat", "anti_energy_plant"],
        entities=[["unit__outputNode", ["anti_energy_plant", "heat"]]],
        # each output arc is pinned to coeff x capacity (maxFlow AND
        # maxFlow_negCap); the coefficients must sum to 1 for the
        # conversion (efficiency 0.5, input pinned to 2 units) to hold
        values=[["unit__outputNode", ["anti_energy_plant", node],
                 "max_share_of_capacity", 0.5]
                for node in ("anti_energy_market", "heat")])


def _patch_flowgroup_min_stochastic_path(data: dict) -> dict:
    """flowgroup_stochastic_path with a floor too (min_cumulative_flow 1 MWh): the per-leaf minimum rows."""
    data = _patch_flowgroup_stochastic_path(data)
    return _overlay(data, name="flowgroup_min_stochastic_path", base="flowgroup_stochastic_path",
                    values=[["flowGroup", "base_flow", "min_cumulative_flow", 1.0]])


def _patch_extension_stochastic(data: dict) -> dict:
    """stoch_two_period_hedge (fan in p2040, investments_after_reveal_period): unit ``base`` (50 MW existing,
    lifetime 1, reinvest_choice) and a built-in storage ``S`` on elec (one existing unit, lifetime 1) may extend
    their existing cohort by a year; each branch's copy of p2040 shares the decision
    (tests/engine/test_life_extension_chain.py, the shared window)."""
    extension = {"lifetime_method": "reinvest_choice", "lifetime_technical": 1.0, "discount_rate": 0.05,
                 "life_extension_cost": 0.5, "life_extension_years": 1.0}
    storage = {"storage_method": "round_trip_combined_limit", "efficiency": 0.81, "unit_size_energy": 10.0,
               "unit_size_flow": 5.0, "number_of_existing_storages": 1.0, **extension}
    return _overlay(data, name="extension_stochastic", base=["init", "base", "stoch", "rp"],
                    entities=[["storage", "S"], ["storage__node", ["S", "elec"]]],
                    values=[["model", "flextool", "social_discount_rate", 0.05],
                            ["model", "flextool", "discount_offset_investment", 1.0],
                            ["unit", "base", "invest_method", "not_allowed"], ["unit", "base", "existing", 50.0],
                            *(["unit", "base", k, v] for k, v in extension.items()),
                            *(["storage", "S", k, v] for k, v in storage.items()),
                            ["solve", "stoch_2p_hedge", "invest_solve_branching_method",
                             "investments_after_reveal_period"]])


def _patch_rsd_flow_fix(data: dict) -> dict:
    """rolling_separate_dispatch's stochastic unit-commitment stage fixes the flows of group fix_in_uc too: they
    are the same in every forecast over the fixing window (non_anticipativity_flow)."""
    return _overlay(data, name="rsd_flow_fix", base="rolling_separate_dispatch", values=[
        ["solve", "1week_rolling_uc", "fixes", {"index_type": "str", "index_name": "decision_type",
                                                "data": [["online", "fix_in_uc"], ["flow", "fix_in_uc"]]}]])


def _patch_stoch_within_solve_storage(data: dict) -> dict:
    """2_day_stochastic_dispatch with hydro_reservoir bound within the solve: every forecast path ends at the level
    the solve starts from (storage_within_solve_path_end)."""
    return _overlay(data, name="stoch_within_solve_storage", base="2_day_stochastic_dispatch", values=[
        ["storage", "hydro_reservoir", "storage_binding_method", "bind_within_solve"],
        ["storage", "hydro_reservoir", "storage_start_end_method", "fix_nothing"]])


def _patch_stoch_rolling_realization_solve(data: dict) -> dict:
    """1_week_rolling_wind with a forecasts-only fan (the ``realized`` branch dropped; the wind profile plain, as a
    forecasts-only fan has no series of its own) and the author-declared realization solve ``rlz`` after it (rolling,
    the same horizon and jump, realizes period1): each roll commits its 24-h jump inside the fan, so the forecasts are
    tied over the jump only and hydro_reservoir's level is tied at the first tied step
    (non_anticipativity_storage_state_first, the tied steps fewer than the horizon's)."""
    data = _overlay(data, name="stoch_rolling_realization_solve", base="1_week_rolling_wind",
                    entities=[["solve", "rlz"]],
                    values=[["model", "flextool", "solves",
                             {"type": "array", "value_type": "str", "data": ["1week_rolling", "rlz"]}],
                            ["solve", "rlz", "solve_mode", "rolling_window"],
                            ["solve", "rlz", "rolling_solve_horizon", 96.0],
                            ["solve", "rlz", "rolling_solve_jump", 24.0],
                            ["solve", "rlz", "period_timeset", _pmap({"period1": "1week"})],
                            ["solve", "rlz", "realized_periods",
                             {"type": "array", "value_type": "str", "data": ["period1"]}],
                            ["profile", "wind", "profile", 0.3]])
    for r in list(data["parameter_values"]):
        if r[:3] == ["solve", "1week_rolling", "stochastic_branches"]:
            fan = json.loads(base64.b64decode(r[3][0]).decode())
            for _period, branches in fan["data"]:
                branches["data"] = [[b, m] for b, m in branches["data"] if b != "realized"]
            data["parameter_values"].append(
                ["solve", "1week_rolling", "stochastic_branches",
                 [base64.b64encode(json.dumps(fan).encode()).decode(), r[3][1]], "stoch_rolling_realization_solve"])
    return data
