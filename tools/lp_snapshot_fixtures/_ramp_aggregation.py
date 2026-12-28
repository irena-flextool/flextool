"""``lp_snapshot`` fixture patches: nested solves, representative base periods, ramps and unit commitment, and
time-step aggregation (``new_stepduration``).
"""
from __future__ import annotations

from ._common import _chain, _overlay, _pack, _pmap, _tmap
from ._invest_reserve import (
    _E_BOILER,
    _E_BOILER_VALUES,
    _NO_CHP_FIX,
    _chp_floor,
    _patch_reserve_input_side,
    _reserve,
)

def _nested(data: dict, name: str, method: str) -> dict:
    """Nested invest -> storage -> rolling dispatch chain with fewer
    rolls (horizon 36 h, jump 24 h) and the given nested-fix method."""
    return _overlay(
        data, name=name,
        base="multi_fullYear_battery_nested_24h_invest_one_solve",
        values=[["solve", "dispatch_fullYear_roll", "rolling_solve_horizon",
                 36.0],
                ["solve", "dispatch_fullYear_roll", "rolling_solve_jump",
                 24.0],
                ["storage", "battery", "storage_nested_method", method]])


def _patch_nested_fix_quantity(data: dict) -> dict:
    return _nested(data, "nested_fix_quantity", "fix_quantity")


def _patch_nested_fix_usage(data: dict) -> dict:
    return _nested(data, "nested_fix_usage", "fix_usage")


def _patch_nested_fix_price(data: dict) -> dict:
    return _nested(data, "nested_fix_price", "fix_price")


def _patch_nested_follow_quantity(data: dict) -> dict:
    """follow_quantity: each roll's horizon ends at least at the planned level (a shortfall costs 500 per MWh),
    the end of the model at least at the plan (a hard floor)."""
    data = _nested(data, "nested_follow_quantity", "follow_quantity")
    data["parameter_values"].append(["storage", "battery", "storage_nested_shortfall_penalty", _pack(500.0),
                                     "nested_follow_quantity"])
    return data


def _rp_weights(bases: list[str], reps: tuple[str, str]) -> dict:
    data = []
    for i, b in enumerate(bases):
        w = (i + 1) / (len(bases) + 1)
        data.append([b, {"type": "map", "index_type": "str",
                         "index_name": "representative_period", "rank": 1,
                         "data": [[reps[0], w], [reps[1], 1.0 - w]]}])
    return {"type": "map", "index_type": "str", "index_name": "base_period",
            "rank": 1, "data": data}


def _rp_multi_base(data: dict, name: str, methods: dict) -> dict:
    """Representative periods with seven base periods (an inter-period
    storage chain, rp_inter_period_balance) and the given blended-weights
    storage binding method per LH2 storage node.

    The base periods are the seven days of the week the timeline
    ``y2030_168h`` is named after (t0001, t0025, ..., t0145).  The fixture
    JSON keeps only the first 96 hours (the four representative days), so
    the overlay extends the timeline to 168 hours: a base period must start
    at a step of the timeline."""
    bases = [f"t{1 + 24 * k:04d}" for k in range(7)]
    sfx = "__lh2_three_region_rp_invest"
    week = _pmap({f"t{i:04d}": 1.0 for i in range(1, 169)}, "time")
    return _overlay(
        data, name=name, base="lh2_three_region_rp_invest",
        values=[
            ["timeline", "y2030_168h", "timestep_duration", week],
            ["timeset", "rp_y2030" + sfx, "representative_period_weights",
             _rp_weights(bases, ("t0001", "t0025"))],
            ["timeset", "rp_y2040" + sfx, "representative_period_weights",
             _rp_weights(bases, ("t0049", "t0073"))],
        ] + [["storage", n, "storage_binding_method", m]
             for n, m in methods.items()])


def _patch_rp_multi_base_period(data: dict) -> dict:
    return _rp_multi_base(data, "rp_multi_base_period", {
        n: "bind_within_period_blended_weights"
        for n in ("lh2_A", "lh2_B", "lh2_C")})


def _patch_rp_multi_base_solve(data: dict) -> dict:
    # The across-solve variants: y2040's base periods continue from the last
    # base period of y2030 (rp_period_previous); lh2_A / lh2_C close the
    # two-period chain once, lh2_B (forward_only) not at all.  Any blended
    # variants may share a solve.
    return _rp_multi_base(data, "rp_multi_base_solve", {
        "lh2_A": "bind_within_solve_blended_weights",
        "lh2_B": "bind_forward_only_blended_weights",
        "lh2_C": "bind_within_solve_blended_weights"})


_RAMP_COAL = [
    ["unit__outputNode", ["coal_plant", "west"], "ramp_method", "ramp_limit"],
    ["unit__outputNode", ["coal_plant", "west"], "ramp_speed_up", 0.002],
    ["unit__outputNode", ["coal_plant", "west"], "ramp_speed_down", 0.002],
]


def _ramp_on(cls: str, rel: list, speed: float) -> list:
    return [[cls, rel, "ramp_method", "ramp_limit"],
            [cls, rel, "ramp_speed_up", speed],
            [cls, rel, "ramp_speed_down", speed]]


def _patch_ramp_step_duration(data: dict) -> dict:
    """coal ramp 0.002/min with 2-hour steps t0001-t0024 and 1-hour steps
    t0025-t0048: the ramp room scales with the step length."""
    vals = {f"t{i:04d}": (2.0 if i <= 24 else 1.0) for i in range(1, 49)}
    return _overlay(data, name="ramp_step_duration", base=["init", "west", "coal"],
                    values=_RAMP_COAL + [["timeline", "y2020", "timestep_duration", _pmap(vals, "time")]])


def _patch_ramp_blocks(data: dict) -> dict:
    """coal ramp on the 5weeks timeset (blocks with gaps in the timeline,
    two periods)."""
    return _overlay(data, name="ramp_blocks", base=["init", "west", "coal", "coal_ramp", "5weeks"],
                    values=_RAMP_COAL)


def _patch_ramp_reserve_online(data: dict) -> dict:
    """coal_plant (linear online, min_load 0.3, ramp 0.005/min) with upward
    and downward reserve at west; e_boiler (direct, linear online, min_load
    0.2) with a ramp on its input arc and downward reserve at west (consume
    more): reserve in the ramp rows and the startup / shutdown capacity
    reduction."""
    eu, vu = _reserve("ru", "up", "electricity", [("unit", "coal_plant", "west")], penalty=5000.0,
                      reservation=40.0)
    ed, vd = _reserve("rd", "down", "electricity", [("unit", "coal_plant", "west"), ("unit", "e_boiler", "west")],
                      penalty=5000.0, reservation=40.0)
    return _overlay(
        data, name="ramp_reserve_online", base=["init", "west", "coal", "coal_chp", "heat"],
        entities=_E_BOILER + eu + ed, inactive=_NO_CHP_FIX,
        values=_E_BOILER_VALUES + vu + vd
        + _ramp_on("unit__outputNode", ["coal_plant", "west"], 0.005)
        + _ramp_on("unit__inputNode", ["e_boiler", "west"], 0.002) + [
            ["unit", "e_boiler", "conversion_method", "constant_efficiency"],
            ["node", "west", "inflow", -250.0],
            ["unit", "coal_plant", "startup_method", "linear"],
            ["unit", "coal_plant", "min_load", 0.3],
            ["unit", "e_boiler", "startup_method", "linear"],
            ["unit", "e_boiler", "min_load", 0.2],
            ["unit", "coal_plant", "startup_cost", 20.0],
            ["unit", "e_boiler", "startup_cost", 5.0]])


def _two_period_values() -> list:
    return [
        ["timeset", "ta", "timeline", "y2020"],
        ["timeset", "tb", "timeline", "y2020"],
        ["timeset", "ta", "timeset_duration", _pmap({"t0001": 24.0}, "time")],
        ["timeset", "tb", "timeset_duration", _pmap({"t0025": 24.0}, "time")],
        ["solve", "y2020_2day_dispatch", "period_timeset", _pmap({"p2020": "ta", "p2025": "tb"})],
        ["solve", "y2020_2day_dispatch", "realized_periods",
         {"type": "array", "value_type": "str", "data": ["p2020", "p2025"]}],
    ]


def _patch_ramp_two_periods(data: dict) -> dict:
    """p2020 = t0001-t0024 and p2025 = t0025-t0048 of one timeline: the
    second period continues the first, so its first step ramps from
    p2020's last step."""
    return _overlay(data, name="ramp_two_periods", base=["init", "west", "coal"],
                    entities=[["timeset", "ta"], ["timeset", "tb"]],
                    values=_RAMP_COAL + _two_period_values())


def _patch_uc_two_periods(data: dict) -> dict:
    """ramp_two_periods with coal_plant online (linear, min_load 0.2, startup_cost 100): item 98 / N1 repro —
    before the online-predecessor fix, p2025's first step has no online predecessor across the continuing
    period boundary and is charged a full startup even though the unit stays online across it."""
    data = _patch_ramp_two_periods(data)
    return _overlay(data, name="uc_two_periods", base="ramp_two_periods",
                    values=[["unit", "coal_plant", "startup_method", "linear"],
                            ["unit", "coal_plant", "min_load", 0.2],
                            ["unit", "coal_plant", "startup_cost", 100.0]])


def _patch_ramp_rolling(data: dict) -> dict:
    """coal ramp in the rolling fullYear dispatch with horizon 36 and jump
    24: every continuation roll ramps from the previous roll's flow."""
    return _overlay(data, name="ramp_rolling",
                    base=["init", "west", "battery", "wind", "coal", "fullYear", "dispatch_fullYear_roll"],
                    values=_RAMP_COAL + [
                        ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", 36.0],
                        ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", 24.0]])


def _patch_ramp_chp_integer(data: dict) -> dict:
    """chp_floor_integer with ramp limits on coal_chp's fuel input and its
    electricity output: integer startup / shutdown capacity reduction on an
    output arc and on an indirect unit's input arc."""
    data = _chp_floor(data, "ramp_chp_integer", "integer")
    vals = (_ramp_on("unit__inputNode", ["coal_chp", "coal_market"], 0.002)
            + _ramp_on("unit__outputNode", ["coal_chp", "west"], 0.002))
    for cls, ent, param, val in vals:
        data["parameter_values"].append([cls, ent, param, _pack(val), "ramp_chp_integer"])
    return data


def _patch_ramp_chp_linear(data: dict) -> dict:
    """As ramp_chp_integer with startup_method linear: ramp rows split on a linear multi-output unit's floored
    output (min_share_of_min_load 0.5) and its unfloored fuel input arc."""
    data = _chp_floor(data, "ramp_chp_linear", "linear")
    vals = (_ramp_on("unit__inputNode", ["coal_chp", "coal_market"], 0.002)
            + _ramp_on("unit__outputNode", ["coal_chp", "west"], 0.002))
    for cls, ent, param, val in vals:
        data["parameter_values"].append([cls, ent, param, _pack(val), "ramp_chp_linear"])
    return data


_RAMP_COAL_FREE_START = [
    ["unit__outputNode", ["coal_plant", "west"], "ramp_method", "ramp_limit"],
    ["unit__outputNode", ["coal_plant", "west"], "ramp_speed_up", 0.005],
    ["unit__outputNode", ["coal_plant", "west"], "ramp_speed_down", 0.005],
]


def _patch_uc_ramp_free_start(data: dict) -> dict:
    """coal_plant alone at west (linear online, min_load 0.1, ramp 0.005/min, startup_cost 0), demand stepping
    100 -> 400 MW at t0025: item 99 repro — a fake start/stop pair buys free ramp room on this single-output
    arc today (C1)."""
    return _overlay(data, name="uc_ramp_free_start", base=["init", "west", "coal"],
                    values=_RAMP_COAL_FREE_START + [
                        ["unit", "coal_plant", "startup_method", "linear"],
                        ["unit", "coal_plant", "min_load", 0.1],
                        ["unit", "coal_plant", "startup_cost", 0.0],
                        ["node", "west", "inflow", _tmap([-100.0] * 24 + [-400.0] * 24)]])


def _patch_ramp_rp(data: dict) -> dict:
    """coal ramp on a representative-period timeset whose two 24-step blocks
    (t0001, t0025) are adjacent on the timeline: no ramp row links them."""
    rpw = {"type": "map", "index_type": "str", "index_name": "base_period", "rank": 1,
           "data": [["t0001", {"type": "map", "index_type": "str", "index_name": "representative_period",
                               "rank": 1, "data": [["t0001", 0.5], ["t0025", 0.5]]}]]}
    return _overlay(data, name="ramp_rp", base=["init", "west", "coal"],
                    entities=[["timeset", "rp2"]],
                    values=_RAMP_COAL + [
                        ["timeset", "rp2", "timeline", "y2020"],
                        ["timeset", "rp2", "timeset_duration", _pmap({"t0001": 24.0, "t0025": 24.0}, "time")],
                        ["timeset", "rp2", "representative_period_weights", rpw],
                        ["solve", "y2020_2day_dispatch", "period_timeset", _pmap({"p2020": "rp2"})]])


def _patch_ramp_midhorizon(data: dict) -> dict:
    """Ramp on the invested unit of the mid-horizon stochastic fixture: the
    p2040 branches continue from p2035's last step."""
    return _overlay(data, name="ramp_midhorizon", base="midhorizon",
                    values=_ramp_on("unit__outputNode", ["base", "elec"], 0.002))


def _patch_uc_midhorizon(data: dict) -> dict:
    """ramp_midhorizon with unit ``base`` online (linear, min_load 0.2, startup_cost 50): several p2040
    branches continue from the same p2035 trunk step, so that step's online predecessor (the trunk's online)
    and ramp pre-shutdown successor fan out to several branches."""
    data = _patch_ramp_midhorizon(data)
    return _overlay(data, name="uc_midhorizon", base="ramp_midhorizon",
                    values=[["unit", "base", "startup_method", "linear"],
                            ["unit", "base", "min_load", 0.2],
                            ["unit", "base", "startup_cost", 50.0]])


def _patch_uc_midhorizon_input(data: dict) -> dict:
    """uc_midhorizon with unit ``peak`` (50 MW, integer online, min_load 0.2): fuel (node ``fuel``, supply 500 MW)
    to elec and node ``steam`` (two outputs: an indirect unit), ramped on its elec output and its fuel input; and
    ``base`` (linear online) the same way, ramped on its fuel input: the branch shut-down rows of the output and the
    input arcs, linear and integer."""
    data = _patch_uc_midhorizon(data)
    return _overlay(data, name="uc_midhorizon_input", base="uc_midhorizon",
                    entities=[["node", "fuel"], ["node", "steam"], ["unit__inputNode", ["base", "fuel"]],
                              ["unit__outputNode", ["base", "steam"]],
                              ["unit", "peak"], ["unit__inputNode", ["peak", "fuel"]],
                              ["unit__outputNode", ["peak", "elec"]], ["unit__outputNode", ["peak", "steam"]]],
                    values=[["node", "fuel", "node_type", "balance"], ["node", "fuel", "inflow", 500.0],
                            ["node", "fuel", "penalty_up", 10000.0], ["node", "fuel", "penalty_down", 1.0],
                            ["node", "steam", "node_type", "balance"], ["node", "steam", "inflow", -5.0],
                            ["node", "steam", "penalty_up", 100.0], ["node", "steam", "penalty_down", 1.0],
                            *_ramp_on("unit__inputNode", ["base", "fuel"], 0.002),
                            ["unit", "peak", "existing", 50.0], ["unit", "peak", "efficiency", 1.0],
                            ["unit", "peak", "startup_method", "integer"], ["unit", "peak", "min_load", 0.2],
                            ["unit", "peak", "startup_cost", 20.0],
                            ["unit__outputNode", ["peak", "elec"], "other_operational_cost", 30.0],
                            *_ramp_on("unit__outputNode", ["peak", "elec"], 0.002),
                            *_ramp_on("unit__inputNode", ["peak", "fuel"], 0.002)])


def _patch_ramp_stoch_rolling(data: dict) -> dict:
    """Ramp on coal_plant in the rolling stochastic 1-week fixture: every
    forecast branch of a continuation roll ramps from the realized flow."""
    return _overlay(data, name="ramp_stoch_rolling", base="1_week_rolling_wind",
                    values=_ramp_on("unit__outputNode", ["coal_plant", "demand_node"], 0.002))


def _patch_ramp_6h(data: dict) -> dict:
    """coal ramp with the solve's new_stepduration = 6 h (aggregated steps, adjacent in the solve's own
    step space)."""
    return _overlay(data, name="ramp_6h", base=["init", "west", "coal", "fullYear"],
                    values=_RAMP_COAL + [["solve", "y2020_fullYear_dispatch", "new_stepduration", 6.0]])


def _patch_ramp_blocks_2h(data: dict) -> dict:
    """coal ramp on the 5weeks timeset aggregated to 2-hour steps: gaps between blocks stay gaps."""
    return _overlay(data, name="ramp_blocks_2h", base=["init", "west", "coal", "coal_ramp", "5weeks"],
                    values=_RAMP_COAL + [["solve", "y2020_5week", "new_stepduration", 2.0]])


_BATTERY = ["init", "west", "wind", "battery"]


def _patch_agg_blocks_storage(data: dict) -> dict:
    """battery (bind_within_timeblock) on the 5weeks timeset aggregated to 2-hour steps: each block keeps its
    own state cycle and the gaps between blocks stay gaps."""
    return _overlay(data, name="agg_blocks_storage", base=_BATTERY + ["5weeks"],
                    values=[["solve", "y2020_5week", "new_stepduration", 2.0]])


def _patch_agg_intraperiod(data: dict) -> dict:
    """battery bind_intraperiod_blocks on the 5weeks timeset aggregated to 2-hour steps: four blocks per
    period (t0009 and t0013 touch)."""
    return _overlay(data, name="agg_intraperiod", base=_BATTERY + ["5weeks", "bind_battery_intraperiod_blocks"],
                    values=[["solve", "y2020_5week", "new_stepduration", 2.0]])


def _patch_agg_two_timesets(data: dict) -> dict:
    """Two periods on two timesets of one timeline (ta t0001-24, tb t0025-48) with the solve's
    new_stepduration = 2: both periods keep their steps."""
    return _overlay(data, name="agg_two_timesets", base=["init", "west", "coal"],
                    entities=[["timeset", "ta"], ["timeset", "tb"]],
                    values=_two_period_values() + [["solve", "y2020_2day_dispatch", "new_stepduration", 2.0]])


def _patch_agg_stoch_trunk(data: dict) -> dict:
    """Mid-horizon stochastic fixture (p2035 trunk, p2040 branches) with the solve's new_stepduration = 2:
    the trunk period keeps its steps."""
    return _overlay(data, name="agg_stoch_trunk", base="midhorizon",
                    values=[["solve", "stoch_2p_mid", "new_stepduration", 2.0]])


def _agg_rp_values() -> list:
    """Representative-period timeset rpg on y2020: rep blocks t0001 and t0049 (24 h each, gap t0025-t0048),
    base periods t0001, t0025, t0049 blended from them."""
    def rep(w: float) -> dict:
        return {"type": "map", "index_type": "str", "index_name": "representative_period", "rank": 1,
                "data": [["t0001", w], ["t0049", 1.0 - w]]}
    rpw = {"type": "map", "index_type": "str", "index_name": "base_period", "rank": 1,
           "data": [["t0001", rep(1.0)], ["t0025", rep(0.5)], ["t0049", rep(0.0)]]}
    return [["timeset", "rpg", "timeline", "y2020"],
            ["timeset", "rpg", "timeset_duration", _pmap({"t0001": 24.0, "t0049": 24.0}, "time")],
            ["timeset", "rpg", "representative_period_weights", rpw],
            ["solve", "y2020_2day_dispatch", "period_timeset", _pmap({"p2020": "rpg"})],
            ["storage", "battery", "storage_binding_method", "bind_within_period_blended_weights"]]


def _patch_agg_rp(data: dict) -> dict:
    """battery bind_within_period_blended_weights on a gapped representative-period timeset with the solve's
    new_stepduration = 2: the rep blocks keep their first / last steps and the base periods their order."""
    return _overlay(data, name="agg_rp", base=_BATTERY + ["coal"], entities=[["timeset", "rpg"]],
                    values=_agg_rp_values() + [["solve", "y2020_2day_dispatch", "new_stepduration", 2.0]])


def _patch_rp_fix_start_end_blocks(data: dict) -> dict:
    """agg_rp without the solve's new_stepduration and with the battery bind_intraperiod_blocks + fix_start_end (start
    0.1, end 0.3): the binding method is ignored in a solve on representative periods, so the battery chains forward
    on the base-period chain (bind_forward_only_blended_weights) and has no block rows."""
    values = [v for v in _agg_rp_values() if v[2] != "storage_binding_method"]
    return _overlay(data, name="rp_fix_start_end_blocks", base=_BATTERY + ["coal"], entities=[["timeset", "rpg"]],
                    values=values + [["storage", "battery", "storage_binding_method", "bind_intraperiod_blocks"],
                                     ["storage", "battery", "storage_start_end_method", "fix_start_end"],
                                     ["storage", "battery", "storage_state_end", 0.3]])


_MLE_CHP = [["unit", "coal_chp", "startup_method", "linear"],
            ["unit", "coal_chp", "min_load", 0.3],
            ["unit", "coal_chp", "conversion_method", "min_load_efficiency"],
            ["unit", "coal_chp", "efficiency_at_min_load", 0.6],
            ["unit", "coal_chp", "availability", 0.8]]


def _patch_ramp_avail_section(data: dict) -> dict:
    """coal_chp (linear online, min_load_efficiency, availability 0.8, demand above capacity) with a ramp on
    its fuel input: the input-arc capacity rows must not cap the derated full output."""
    return _overlay(data, name="ramp_avail_section", base=["init", "west", "coal_chp", "heat"],
                    inactive=_NO_CHP_FIX,
                    values=_MLE_CHP + _ramp_on("unit__inputNode", ["coal_chp", "coal_market"], 0.005) + [
                        ["node", "heat", "inflow", 0.0],
                        ["node", "west", "inflow", _tmap([-3000.0] * 48)]])


def _patch_reserve_input_avail(data: dict) -> dict:
    """reserve_input_side with coal_chp min_load_efficiency and availability 0.8: the "consume more" row of
    the fuel arc (maxInputFlow_online) at derated full output."""
    data = _patch_reserve_input_side(data)
    for cls, ent, param, val in _MLE_CHP[2:5]:
        data["parameter_values"].append([cls, ent, param, _pack(val), "reserve_input_side"])
    data["scenarios"].append(["reserve_input_avail", False, ""])
    full = _chain(data, "reserve_input_side")
    for a, before in zip(full, full[1:] + [None]):
        data["scenario_alternatives"].append(["reserve_input_avail", a, before])
    return data


def _patch_ramp_roll_span(data: dict) -> dict:
    """Two continuing periods p2020 (t0001-24) and a2025 (t0025-48, a name that sorts before p2020), coal
    linear online with a ramp, rolling horizon 16 / jump 10: one roll realizes steps of both periods; the
    carriers must take the last realized step in time."""
    vals = [v for v in _two_period_values() if v[2] not in ("period_timeset", "realized_periods")] + [
        ["solve", "y2020_2day_dispatch", "period_timeset", _pmap({"p2020": "ta", "a2025": "tb"})],
        ["solve", "y2020_2day_dispatch", "realized_periods",
         {"type": "array", "value_type": "str", "data": ["p2020", "a2025"]}],
        ["unit", "coal_plant", "startup_method", "linear"],
        ["unit", "coal_plant", "min_load", 0.2],
        ["solve", "y2020_2day_dispatch", "solve_mode", "rolling_window"],
        ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", 16.0],
        ["solve", "y2020_2day_dispatch", "rolling_solve_jump", 10.0]]
    return _overlay(data, name="ramp_roll_span", base=["init", "west", "coal"],
                    entities=[["timeset", "ta"], ["timeset", "tb"]], values=_RAMP_COAL + vals)
