"""Pin test for ``PERIOD_TIME_PARAMS`` (spec fix_map_reading.md §3.1 / STEP 1).

``PERIOD_TIME_PARAMS`` is derived from ``PARAM_ALLOWED_SHAPES`` so the two
cannot drift.  This test pins the derivation RULE, the exact count, and
the membership — in the style of
``tests/engine/autoscale/test_registry_coverage.py`` — so a future
registry edit that silently changes which parameters get per-row
period/time placement fails loudly.
"""
from __future__ import annotations

from flextool.engine.input._param_shapes import (
    PARAM_ALLOWED_SHAPES,
    PERIOD_TIME_PARAMS,
    Shape,
)

# The ``storage`` parameters (data version 85) take the shapes of the node parameter the storage view writes
# (``_storage_view.NODE_PARAMETERS``, for the node keys in the registry), plus the unit size (a constant) and the
# existing count (a constant or a period map).  Split by hand from the node shapes:
# The built-in storages' own parameters (round_trip, separate) take the shapes of the connection, unit or node
# parameter they become (``_storage_view.BUILT_IN_ENGINE_PARAMETERS``), those without a registry entry none; the
# unit sizes are constants and the fixed costs constants or period maps.  Split by hand from those shapes:
# connection / unit efficiency, availability and other_operational_cost and node penalty_up / penalty_down are
# dual 2-D; connection / unit invest_cost and the fixed costs period-only; the unit sizes excluded (constants).
# charge_discharge_method (transfer_method), is_non_synchronous (is_DC) and inflow have no registry entry.
_BUILT_IN_DUAL_2D = {("storage", p) for p in (
    "round_trip_efficiency", "availability_flow", "other_operational_cost", "penalty_up", "penalty_down",
    "charge_efficiency", "discharge_efficiency")}
_BUILT_IN_PERIOD_ONLY = {("storage", p) for p in (
    "invest_cost_flow", "invest_cost_charge", "invest_cost_discharge",
    "fixed_cost_flow", "fixed_cost_charge", "fixed_cost_discharge")}
_BUILT_IN_EXCLUDED = {("storage", p) for p in ("unit_size_flow", "unit_size_charge", "unit_size_discharge",
                                                  "unit_conversion")}
_STORAGE_DUAL_2D = {("storage", p) for p in (
    "availability", "self_discharge_loss", "storage_state_reference_value")} | _BUILT_IN_DUAL_2D
_STORAGE_PERIOD_ONLY = {("storage", p) for p in (
    "cumulative_max_capacity", "cumulative_min_capacity", "discount_rate", "invest_cost_energy",
    "invest_max_period", "invest_min_period", "life_extension_cost", "life_extension_years", "lifetime_technical",
    "net_salvage_value", "payback_time", "retire_max_period", "retire_min_period", "number_of_existing_storages",
    "storage_nested_shortfall_penalty", "storage_balance_window", "storage_max_advance_time",
    "storage_max_delay_time")} | _BUILT_IN_PERIOD_ONLY
_STORAGE_EXCLUDED = {("storage", p) for p in (
    "age_at_model_start", "build_year", "end_of_life_method", "invest_method", "unit_size_energy")} | _BUILT_IN_EXCLUDED

# The three EXACT Shape members that define membership (NOT substring
# matching — e.g. MAP_PERIOD_TIER_FACET must be EXCLUDED).
_PERIOD_TIME_SHAPES = {Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME}


def test_derivation_rule_matches_registry():
    expected = {
        key for key, shapes in PARAM_ALLOWED_SHAPES.items()
        if _PERIOD_TIME_SHAPES & set(shapes)
    }
    assert set(PERIOD_TIME_PARAMS) == expected


def test_count_is_141_split_47_dual_1_time_only_89_period_only_3_period_ladder_1_period_map_only():
    assert len(PERIOD_TIME_PARAMS) == 141
    # 47 dual-axis: 46 with the full 2-D shape (36 of the other classes, incl. node.energy_margin_adder, which has no
    # time-only map, the user-constraint fee_above / fee_below and constant (time shapes on window_total), the
    # flow-group max_window_flow / min_window_flow, fee_above_max_instant_flow / fee_below_min_instant_flow and the
    # profile fees of unit__node__profile, connection__profile, storage__profile and
    # the storage view's node__profile, which also take a fee ladder, + the 3 + 7 storage ones) + commodity.price (two
    # 1-D).
    dual_2d = {k for k, v in PARAM_ALLOWED_SHAPES.items()
               if Shape.MAP_PERIOD_TIME in v}
    assert len(dual_2d) == 46
    assert {("constraint", "constant"), ("flowGroup", "max_window_flow"), ("flowGroup", "min_window_flow")} <= dual_2d
    assert {("constraint", "fee_above"), ("constraint", "fee_below"), ("flowGroup", "fee_above_max_instant_flow"),
            ("flowGroup", "fee_below_min_instant_flow")} <= dual_2d
    assert {(c, f"fee_{s}") for c in ("unit__node__profile", "connection__profile", "storage__profile",
                                     "node__profile") for s in ("above", "below")} <= dual_2d
    assert {k for k in dual_2d if k[0] == "storage"} == _STORAGE_DUAL_2D
    assert PARAM_ALLOWED_SHAPES[("node", "energy_margin_adder")] == {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_PERIOD_TIME}
    commodity_price = {k for k, v in PARAM_ALLOWED_SHAPES.items()
                       if Shape.MAP_TIME in v and Shape.MAP_PERIOD_TIME not in v
                       and Shape.MAP_PERIOD in v}
    assert commodity_price == {("commodity", "price")}
    # 1 time-only: the per-timestep weight map of a timeset.
    time_only = {k for k, v in PARAM_ALLOWED_SHAPES.items() if set(v) == {Shape.MAP_TIME}}
    assert time_only == {("timeset", "timeset_weights")}
    # 89 period-only: 65 of the other classes (incl. group cumulative_{max,min}_capacity, capacity_margin_relative,
    # unit__inputNode.startup_energy, node.storage_nested_shortfall_penalty, node / group storage_balance_window,
    # storage_max_advance_time and storage_max_delay_time, flowGroup.flow_window, constraint.constraint_window and the
    # entities' lifetime_technical / payback_time / discount_rate / life_extension_cost / life_extension_years) + the
    # 18 + 6 storage ones: exactly {SCALAR, MAP_PERIOD}.
    period_only = {k for k, v in PARAM_ALLOWED_SHAPES.items()
                   if set(v) == {Shape.SCALAR, Shape.MAP_PERIOD}}
    assert len(period_only) == 89
    assert {(c, p) for c in ("node", "group") for p in ("storage_balance_window", "storage_max_advance_time",
                                                       "storage_max_delay_time")} <= period_only
    assert {("flowGroup", "flow_window"), ("constraint", "constraint_window")} <= period_only
    assert {k for k in period_only if k[0] == "storage"} == _STORAGE_PERIOD_ONLY
    for cls in ("unit", "node", "connection", "storage"):
        assert {(cls, "lifetime_technical"), (cls, "payback_time"), (cls, "discount_rate"),
                (cls, "life_extension_cost"), (cls, "life_extension_years")} <= period_only
    assert ("group", "capacity_margin_relative") in period_only
    assert ("unit__inputNode", "startup_energy") in period_only
    # 3 period-only that also take a fee ladder: the flow-group cumulative-flow fees and the CO2 period cap's fee
    # (no time shape).
    period_ladder = {k for k, v in PARAM_ALLOWED_SHAPES.items()
                     if set(v) == {Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIER_FACET, Shape.MAP_PERIOD_TIER_FACET}}
    assert period_ladder == {("flowGroup", "fee_above_max_cumulative_flow"),
                             ("flowGroup", "fee_below_min_cumulative_flow"), ("group", "fee_above_co2_max_period")}
    # 1 period map only (no constant): the years each period of a solve represents.
    period_map_only = {k for k, v in PARAM_ALLOWED_SHAPES.items() if set(v) == {Shape.MAP_PERIOD}}
    assert period_map_only == {("solve", "years_represented")}
    assert set(PERIOD_TIME_PARAMS) == (dual_2d | commodity_price | time_only | period_only | period_ladder
                                       | period_map_only)


def test_facet_and_scalar_str_shapes_excluded():
    # Facet (price-ladder), scalar-string (invest_method) and load-share
    # (part-load curve: MAP_LOAD / MAP_PERIOD_LOAD, read whole by
    # ``piecewise_curve_frame``) keys must NOT be routed through per-row
    # period/time placement.
    excluded = set(PARAM_ALLOWED_SHAPES) - set(PERIOD_TIME_PARAMS)
    assert excluded == {
        ("commodity", "price_ladder_cumulative"),
        ("commodity", "price_ladder_annual"),
        ("node", "invest_method"),
        ("unit", "invest_method"),
        ("connection", "invest_method"),
        ("unit", "piecewise_linear_efficiency"),
        # A constant or a tier ladder, no period or time map: the CO2 total cap's fee (one row over all periods).
        ("group", "fee_above_co2_max_total"),
        # Constants (SCALAR only) and a scalar string: the age of existing capacity, its build year, the model's
        # start year and the rounding of an end of life.
        *((cls, name) for cls in ("node", "unit", "connection")
          for name in ("age_at_model_start", "build_year", "end_of_life_method")),
        ("model", "start_year"),
        # The storage counterparts of the node's constants and scalar strings, and the storage's unit sizes.
        *_STORAGE_EXCLUDED,
    }
    for key in excluded:
        assert key not in PERIOD_TIME_PARAMS


def test_known_dual_axis_members_present():
    for key in [
        ("group", "co2_price"),
        ("flowGroup", "min_instant_flow"),
        ("flowGroup", "max_instant_flow"),
        ("node", "availability"),
        ("node", "storage_state_reference_value"),
        ("node", "self_discharge_loss"),
        ("node", "penalty_up"),
        ("node", "penalty_down"),
        ("unit", "availability"),
        ("connection", "availability"),
        ("unit", "efficiency"),
        ("connection", "efficiency"),
        ("unit", "efficiency_at_min_load"),
        ("unit", "min_load"),
        ("commodity", "price"),
        ("unit__inputNode", "other_operational_cost"),
        ("unit__outputNode", "other_operational_cost"),
        ("connection", "other_operational_cost"),
        ("reserve__upDown__group", "reservation"),
    ]:
        assert key in PERIOD_TIME_PARAMS

    # Period-only members are included on purpose (so a stray Map(time)
    # raises in the §3.3 check).
    for key in [
        ("group", "co2_max_period"),
        ("unit", "startup_cost"),
        ("connection", "startup_cost"),
        ("unit", "invest_max_period"),
        ("connection", "cumulative_min_capacity"),
        ("unit", "invest_cost"),
        ("node", "invest_cost"),
        ("connection", "invest_cost"),
        ("unit", "net_salvage_value"),
        ("node", "net_salvage_value"),
        ("connection", "net_salvage_value"),
    ]:
        assert key in PERIOD_TIME_PARAMS
