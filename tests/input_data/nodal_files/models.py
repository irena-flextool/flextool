"""The two whole models in ``case.duckdb.xz``, each a scenario that runs in a second, in the form of ``case.rows``.

``forecasts``: a rolling solve (12 hours in rolls of 4, looking 8 ahead) with two wind forecasts.  Its time steps are
date-times.  The heat of a boiler arrives half an hour and two hours later (a map with decimal keys).

``plan``: two investment periods on two representative blocks of 4 hours that stand for the four of the day, two of them
in blends, a part-load curve (decimal keys too), a battery, and a cost that a null in the higher alternative takes away.

With the extensions stochastics, complex solves and complex investments."""

from __future__ import annotations

from spinedb_api import Array, DateTime, Map

FORECASTS, PLAN = "forecasts", "plan"
HOURS = [DateTime(f"2030-01-01T{hour:02d}:00:00") for hour in range(12)]
STEPS = [f"s{step:02d}" for step in range(1, 17)]
#: The blocks of ``plan``: how much of each representative block a block of the day is.
WEIGHTS = {"s01": {"s01": 1.0}, "s05": {"s01": 0.75, "s09": 0.25}, "s09": {"s09": 1.0}, "s13": {"s01": 0.375, "s09": 0.625}}


def _map(level: str, values: dict) -> Map:
    return Map(list(values), list(values.values()), index_name=level)


def _wind(shift: float) -> Map:
    """One forecast: made at the start and then every four hours, for the eight hours after it."""
    return _map("analysis_time", {HOURS[made]: _map("t", {HOURS[h]: round(0.3 + shift * (h - made) / 8 + 0.02 * h, 3)
                                                          for h in range(made, min(made + 8, 12))}) for made in (0, 4, 8)})


def _branch(realized: str, weight: float) -> Map:
    return _map("analysis_time", {HOURS[made]: _map("realized", {realized: weight}) for made in (0, 4, 8)})


def _forecasts() -> tuple[list, list, list]:
    solve = {"solve_mode": "rolling_window", "rolling_solve_jump": 4.0, "rolling_solve_horizon": 8.0, "rolling_duration": 12.0,
             "period_timeset": _map("period", {"y2030": "half_day"}), "years_represented": _map("period", {"y2030": 1.0}),
             "realized_periods": Array(["y2030"]), "dispatch_realization_method": "within_solve",
             "stochastic_branches": _map("period", {"y2030": _map("branch", {
                 "seen": _branch("yes", 1.0), "windy": _branch("no", 0.25), "calm": _branch("no", 0.75)})})}
    entities = [("timeline", "stamps"), ("timeset", "half_day"), ("solve", "rolls"), ("commodity", "gas"), ("node", "gas_market"),
                ("node", "town"), ("node", "heat"), ("unit", "turbine"), ("unit", "turbines"), ("unit", "boiler"), ("profile", "gusts"),
                ("group", "uncertain"), ("storage", "reservoir"),
                ("commodity__node", ("gas", "gas_market")), ("unit__inputNode", ("turbine", "gas_market")),
                ("unit__inputNode", ("boiler", "gas_market")), ("unit__outputNode", ("turbine", "town")),
                ("unit__outputNode", ("boiler", "heat")), ("unit__outputNode", ("turbines", "town")),
                ("unit__node__profile", ("turbines", "town", "gusts")), ("group__unit", ("uncertain", "turbines")),
                ("storage__node", ("reservoir", "town"))]
    values = [
        ("timeline", "stamps", "timestep_duration", _map("t", dict.fromkeys(HOURS, 1.0))),
        ("timeset", "half_day", "timeline", "stamps"), ("timeset", "half_day", "timeset_duration", _map("t", {HOURS[0]: 12.0})),
        *(("solve", "rolls", name, value) for name, value in solve.items()),
        ("model", "flextool", "solves", Array(["rolls"])),
        ("commodity", "gas", "price", 30.0), ("node", "gas_market", "node_type", "commodity"),
        ("node", "town", "node_type", "balance"), ("node", "heat", "node_type", "balance"),
        ("node", "town", "inflow", _map("t", {stamp: -(40.0 + 3 * hour) for hour, stamp in enumerate(HOURS)})),
        ("node", "town", "penalty_up", 900.0), ("node", "heat", "inflow", -6.0), ("node", "heat", "penalty_up", 700.0),
        ("unit", "turbine", "existing", 60.0), ("unit", "turbine", "efficiency", 0.5),
        ("unit", "boiler", "existing", 9.0), ("unit", "boiler", "efficiency", 0.9),
        ("unit", "boiler", "delay", Map([0.5, 2.0], [0.75, 0.25], index_name="delay_hours")),
        ("unit", "turbines", "existing", 50.0), ("unit", "turbines", "conversion_method", "none"),
        ("unit__node__profile", ("turbines", "town", "gusts"), "profile_method", "upper_limit"),
        ("profile", "gusts", "profile", _map("branch", {"seen": _wind(0.0), "windy": _wind(0.4), "calm": _wind(-0.3)})),
        ("group", "uncertain", "include_stochastics", "yes"),
    ]
    values += [("storage", "reservoir", name, value) for name, value in {
        "storage_method": "round_trip_simultaneous_allowed", "unit_size_energy": 30.0, "number_of_existing_storages": 1.0, "unit_size_flow": 10.0,
        "storage_state_start": 0.5, "storage_start_end_method": "fix_start"}.items()]
    return entities, values, []


def _plan() -> tuple[list, list, list]:
    periods = ["y2030", "y2040"]
    solve = {"solve_mode": "single_solve", "period_timeset": _map("period", dict.fromkeys(periods, "blocks")),
             "years_represented": _map("period", dict.fromkeys(periods, 10.0)),
             "invest_periods": Array(periods), "realized_invest_periods": Array(periods), "realized_periods": Array(periods)}
    entities = [("timeline", "day"), ("timeset", "blocks"), ("solve", "invest"), ("commodity", "coal"), ("node", "coal_market"),
                ("node", "city"), ("unit", "steam"), ("unit", "park"), ("profile", "breeze"), ("storage", "battery"),
                ("commodity__node", ("coal", "coal_market")), ("unit__inputNode", ("steam", "coal_market")),
                ("unit__outputNode", ("steam", "city")), ("unit__outputNode", ("park", "city")),
                ("unit__node__profile", ("park", "city", "breeze")), ("storage__node", ("battery", "city"))]
    invests = {"invest_method": "invest_total", "discount_rate": 0.05, "lifetime_technical": 20.0}
    values = [
        ("timeline", "day", "timestep_duration", _map("t", dict.fromkeys(STEPS, 1.0))),
        ("timeset", "blocks", "timeline", "day"), ("timeset", "blocks", "timeset_duration", _map("t", {"s01": 4.0, "s09": 4.0})),
        ("timeset", "blocks", "representative_period_weights",
         _map("base_period", {base: _map("representative_period", of) for base, of in WEIGHTS.items()})),
        *(("solve", "invest", name, value) for name, value in solve.items()),
        ("model", "flextool", "solves", Array(["invest"])),
        ("commodity", "coal", "price", _map("period", {"y2030": 20.0, "y2040": 35.0})), ("node", "coal_market", "node_type", "commodity"),
        ("node", "city", "node_type", "balance"), ("node", "city", "penalty_up", 2000.0),
        ("node", "city", "inflow", _map("t", {step: -(50.0 + 7 * (number % 5)) for number, step in enumerate(STEPS)})),
        ("unit", "steam", "existing", 90.0), ("unit", "steam", "efficiency", 0.4),
        ("unit", "steam", "conversion_method", "piecewise_linear"),
        ("unit", "steam", "piecewise_linear_efficiency", Map([0.5, 1.0], [0.44, 0.4], index_name="load")),
        ("unit__outputNode", ("steam", "city"), "other_operational_cost", 12.0),
        ("unit", "park", "conversion_method", "none"), ("unit", "park", "virtual_unitsize", 1.0),
        *(("unit", "park", name, value) for name, value in {**invests, "invest_cost": 700.0, "invest_max_total": 20.0}.items()),
        ("unit__node__profile", ("park", "city", "breeze"), "profile_method", "upper_limit"),
        ("profile", "breeze", "profile", _map("t", {step: round(0.15 + 0.05 * (number * 7 % 13), 2) for number, step in enumerate(STEPS)})),
        *(("storage", "battery", name, value) for name, value in {
            **invests, "invest_max_total": 200.0, "storage_method": "round_trip_simultaneous_allowed", "unit_size_energy": 4.0, "unit_size_flow": 1.0,
            "invest_cost_energy": 60.0, "invest_cost_flow": 30.0,
            "storage_binding_method": "bind_within_solve_blended_weights"}.items()),
    ]
    return entities, values, [("unit__outputNode", ("steam", "city"), "other_operational_cost", None)]


def rows() -> dict:
    """The sections of both; ``plan`` has a second alternative, ``no_handling_cost``."""
    sections = {"alternatives": [], "scenarios": [], "scenario_alternatives": [], "entities": [("model", "flextool")],
                "entity_alternatives": [], "parameter_values": []}
    for scenario, top, (entities, values, above) in ((FORECASTS, None, _forecasts()), (PLAN, "no_handling_cost", _plan())):
        sections["alternatives"] += [(name, "") for name in (scenario, top) if name]
        sections["scenarios"].append((scenario, False, ""))
        sections["scenario_alternatives"] += [(scenario, scenario, top), *([(scenario, top, None)] if top else [])]
        sections["entities"] += entities
        sections["entity_alternatives"] += [(cls, name, scenario, True) for cls, name in entities if cls in ("node", "unit", "storage")]
        sections["parameter_values"] += [(*value, scenario) for value in values] + [(*value, top) for value in above]
    return sections
