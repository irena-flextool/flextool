"""Specification tables + validators for the SpineDB → Provider pipeline.

This module holds the canonical EAV → tabular materialiser
specifications (``_ENTITY_SPECS``, ``_PARAMETER_SPECS``,
``_DEFAULT_VALUES_SPECS``), the ``METHODS_MAPPING`` lookup, plus a
handful of validators that gate :func:`flextool.input_derivation.run`.

Related modules:

* :mod:`flextool.input_derivation` — the run-time entry point;
* this module — declarative specs + validators;
* :mod:`flextool.spinedb_backend` — the EAV → polars materialisers
  (``SpineDBBackend.entities`` / ``parameter_values`` /
  ``parameter_defaults``);
* :mod:`flextool.engine._emit_*` — the native polars writers
  that consume the materialised frames and emit derived ``solve_data/``
  frames.
"""
from __future__ import annotations

from typing import NamedTuple


# ---------------------------------------------------------------------------
# Spec definitions: each entry maps 1-to-1 to a former call in write_input().
# ---------------------------------------------------------------------------

class EntitySpec(NamedTuple):
    """Spec for a write_entity() call."""
    classes: list[str]
    header: str
    filename: str
    entity_dimens: list[list[int]] | None = None


_ENTITY_SPECS: list[EntitySpec] = [
    EntitySpec(["commodity"], "commodity", "input/commodity.csv"),
    EntitySpec(["commodity__node"], "commodity,node", "input/commodity__node.csv"),
    EntitySpec(["node", "unit", "connection"], "entity", "input/entity.csv"),
    EntitySpec(["group"], "group", "input/group.csv"),
    EntitySpec(["group__node"], "group,node", "input/group__node.csv"),
    # The storages' memberships in investment, retirement and cumulative limits (the storage view's
    # ``group__storage`` on the storage's node).
    EntitySpec(["group__storage_node"], "group,node", "input/group__storage_node.csv"),
    # A built-in storage's state node in the groups of its node, read only by the structural group roles
    # (stochastic branches, the coarse step, the decomposition region; the storage view's ``group__follow_node``).
    EntitySpec(["group__follow_node"], "group,node", "input/group__follow_node.csv"),
    # The node that holds each storage's state (messages name a built-in storage's internal node by its storage).
    EntitySpec(["storage__state_node"], "storage,node", "input/storage__state_node.csv"),
    # A round_trip storage's charge or discharge profile: its connection profile acts on the arcs into that node only.
    EntitySpec(["connection__profile_sink"], "process,node,profile", "input/connection__profile_sink.csv"),
    EntitySpec(["group__unit", "group__connection"], "group,process", "input/group__process.csv"),
    EntitySpec(["flowGroup__unit__node", "flowGroup__connection__node"], "flowGroup,process,node",
               "input/flowGroup__process__node.csv"),
    EntitySpec(["node"], "node", "input/node.csv"),
    EntitySpec(["unit", "connection"], "process", "input/process.csv"),
    EntitySpec(["connection"], "process_connection", "input/process_connection.csv"),
    EntitySpec(["unit"], "process_unit", "input/process_unit.csv"),
    EntitySpec(["reserve__upDown__unit__node", "reserve__upDown__connection__node"],
               "process,reserve,upDown,node", "input/process__reserve__upDown__node.csv",
               entity_dimens=[[2, 0, 1, 3], [2, 0, 1, 3]]),
    EntitySpec(["profile"], "profile", "input/profile.csv"),
    EntitySpec(["unit__inputNode", "connection__node__node"], "process,source",
               "input/process__source.csv", entity_dimens=[[0, 1], [0, 1]]),
    EntitySpec(["unit__outputNode", "connection__node__node"], "process,sink",
               "input/process__sink.csv", entity_dimens=[[0, 1], [0, 2]]),
]


# ``processParam`` values whose timestep-keyed ``pd_process`` rows ``input_derivation.run`` drops (a timestep is
# never a period): the period twins of the ``pt_process`` parameters ``efficiency``, ``efficiency_at_min_load``,
# ``min_load`` and ``availability`` and of the connection ``other_operational_cost`` (a silent-``x`` time map of
# one passes both the ``pt`` and the ``pd`` filter) and ``startup_cost``, which has no ``pt_process`` twin but
# entered ``pd_process`` with them, so an off-schema silent-``x`` time map of it cannot add timestep names to the
# period universe either.
PD_PROCESS_DROP_TIMESTEP_KEYS: frozenset[str] = frozenset(
    {"efficiency", "efficiency_at_min_load", "min_load", "availability", "startup_cost",
     "other_operational_cost"})

# ``nodeParam`` values whose timestep-keyed ``pd_node`` rows ``input_derivation.run`` drops: the period twins of
# the ``pt_node`` parameters (a silent-``x`` time map of one passes both the ``pt_node`` and the ``pd_node``
# filter, and its timestep keys would otherwise become periods of ``periodAll``).
PD_NODE_DROP_TIMESTEP_KEYS: frozenset[str] = frozenset(
    {"availability", "penalty_up", "penalty_down", "self_discharge_loss", "storage_state_reference_value"})

# ``sourceSinkPeriodParam`` values whose timestep-keyed ``pd_process_sink`` / ``pd_process_source`` rows
# ``input_derivation.run`` drops: the period twin of the ``pt_process_sink`` / ``pt_process_source``
# ``other_operational_cost``.
PD_SOURCE_SINK_DROP_TIMESTEP_KEYS: frozenset[str] = frozenset({"other_operational_cost"})


_PARAMETER_SPECS: list[dict] = [
    # --- commodity ---
    {
        "cl_pars": [("commodity", "price")],
        "header": "commodity,commodityParam,time,pt_commodity",
        "filename": "input/pdt_commodity.csv",
        "filter_in_type": ["1d_map"],
        "param_print": True,
    },
    {
        "cl_pars": [("commodity", "price")],
        "header": "commodity,commodityParam,branch,time_start,time,pbt_commodity",
        "filename": "input/pbt_commodity.csv",
        "filter_in_type": ["3d_map"],
        "param_print": True,
    },
    {
        "cl_pars": [("commodity", "price"), ("commodity", "co2_content")],
        "header": "commodity,commodityParam,p_commodity",
        "filename": "input/p_commodity.csv",
        "filter_in_type": ["float", "str"],
        "param_print": True,
    },
    {
        "cl_pars": [("commodity", "price_method")],
        "header": "commodity,p_commodity_price_method",
        "filename": "input/p_commodity_price_method.csv",
    },
    {
        "cl_pars": [("commodity", "unitsize")],
        "header": "commodity,p_commodity_unitsize",
        "filename": "input/p_commodity_unitsize.csv",
    },
    # --- constraint ---
    {
        "cl_pars": [("constraint", "sense")],
        "header": "constraint,sense",
        "filename": "input/constraint__sense.csv",
    },
    {
        "cl_pars": [("constraint", "constant")],
        "header": "constraint,p_constraint_constant",
        "filename": "input/p_constraint_constant.csv",
    },
    # --- entity invest/lifetime methods ---
    {
        "cl_pars": [("node", "invest_method"), ("unit", "invest_method"), ("connection", "invest_method")],
        "header": "entity,invest_method",
        "filename": "input/entity__invest_method.csv",
    },
    # --- group parameters ---
    {
        "cl_pars": [("group", "co2_method")],
        "header": "group,co2_method",
        "filename": "input/group__co2_method.csv",
    },
    {
        "cl_pars": [("group", "co2_max_nested_method")],
        "header": "group,co2_max_nested_method",
        "filename": "input/group__co2_max_nested_method.csv",
    },
    {
        "cl_pars": [("group", "invest_method")],
        "header": "group,invest_method",
        "filename": "input/group__invest_method.csv",
    },
    {
        "cl_pars": [("group", "loss_share_type")],
        "header": "group,loss_share_type",
        "filename": "input/group__loss_share_type.csv",
    },
    {
        "cl_pars": [("group", "capacity_margin_method")],
        "header": "groupCapacityMargin",
        "filename": "input/groupCapacityMargin.csv",
        "filter_in_value": {"absolute", "relative_of_peak_demand"},
        "no_value": True,
    },
    {
        "cl_pars": [("group", "include_stochastics")],
        "header": "group",
        "filename": "input/groupIncludeStochastics.csv",
        "filter_in_value": "yes",
        "no_value": True,
    },
    {
        "cl_pars": [("group", "has_inertia")],
        "header": "groupInertia",
        "filename": "input/groupInertia.csv",
        "filter_in_value": "yes",
        "no_value": True,
    },
    {
        "cl_pars": [("group", "print_dispatch")],
        "header": "nodeGroupDispatch",
        "filename": "input/nodeGroupDispatch.csv",
        "filter_in_value": "yes",
        "no_value": True,
    },
    {
        "cl_pars": [("flowGroup", "flow_aggregator")],
        "header": "flowAggregator",
        "filename": "input/flowAggregator.csv",
        "filter_in_value": {"dispatch_plots_only", "both"},
        "no_value": True,
    },
    # --- model parameters ---
    {
        "cl_pars": [("model", "solves")],
        "header": "model,solve",
        "filename": "input/model__solve.csv",
    },
    {
        "cl_pars": [("model", "periods_available")],
        "header": "model,period_from_model",
        "filename": "input/periods_available.csv",
    },
    # --- node parameters ---
    {
        "cl_pars": [("node", "constraint_invested_capacity_coeff")],
        "header": "node,constraint,p_node_constraint_invested_capacity_coeff",
        "filename": "input/p_node_constraint_invested_capacity_coeff.csv",
    },
    {
        "cl_pars": [("node", "constraint_cumulative_pre_built_capacity_coeff")],
        "header": "node,constraint,p_node_constraint_prebuilt_capacity_coeff",
        "filename": "input/p_node_constraint_cumulative_pre_built_capacity_coeff.csv",
    },
    {
        "cl_pars": [("node", "constraint_capacity_coeff")],
        "header": "node,constraint,p_node_constraint_capacity_coeff",
        "filename": "input/p_node_constraint_capacity_coeff.csv",
    },
    {
        "cl_pars": [("node", "constraint_retired_capacity_coeff")],
        "header": "node,constraint,p_node_constraint_retired_capacity_coeff",
        "filename": "input/p_node_constraint_retired_capacity_coeff.csv",
    },
    {
        "cl_pars": [("node", "constraint_in_construction_capacity_coeff")],
        "header": "node,constraint,p_node_constraint_in_construction_capacity_coeff",
        "filename": "input/p_node_constraint_in_construction_capacity_coeff.csv",
    },
    {
        "cl_pars": [("node", "constraint_state_coeff")],
        "header": "node,constraint,p_node_constraint_state_coeff",
        "filename": "input/p_node_constraint_state_coeff.csv",
    },
    {
        "cl_pars": [("node", "node_type")],
        "header": "node,p_node_type",
        "filename": "input/p_node_type.csv",
    },
    {
        "cl_pars": [("node", "inflow_method")],
        "header": "node,inflow_method",
        "filename": "input/node__inflow_method.csv",
    },
    {
        "cl_pars": [("node", "energy_margin_method")],
        "header": "node,energy_margin_method",
        "filename": "input/node__energy_margin_method.csv",
    },
    {
        # Scalar-float only: a period-map energy_margin_multiplier is a
        # documented FUTURE extension (route through _param_shapes) and must
        # NOT be silently mis-ingested by this scalar spec.
        "cl_pars": [("node", "energy_margin_multiplier")],
        "header": "node,energy_margin_multiplier",
        "filename": "input/energy_margin_multiplier.csv",
        "filter_in_type": ["float"],
    },
    {
        # Additive energy margin [MWh] — SCALAR (constant) only.  The
        # ``["float"]`` filter is load-bearing: without it a period /
        # period-time Map written to this param would be silently mangled
        # here (``_rows_to_frame`` truncates the flattened map row to this
        # 2-col header, dropping the time axis and value).  Map-shaped
        # adders ingest through the ``pd_``/``pdt_`` specs below; the
        # emitter (_energy_margin_adder) reads all three files and
        # broadcasts each authored shape over the invest (d, t) grid via
        # _param_shapes' promote_param_to_dt.  A node has a scalar OR a
        # map adder, never both.
        "cl_pars": [("node", "energy_margin_adder")],
        "header": "node,energy_margin_adder",
        "filename": "input/energy_margin_adder.csv",
        "filter_in_type": ["float"],
    },
    {
        # Additive energy margin [MWh] — period Map (1d).  Places a
        # per-period constant demand adder; the emitter broadcasts each
        # period's value over that period's (d, t) cells.
        "cl_pars": [("node", "energy_margin_adder")],
        "header": "node,period,energy_margin_adder",
        "filename": "input/pd_energy_margin_adder.csv",
        "filter_in_type": ["1d_map"],
    },
    {
        # Additive energy margin [MWh] — period-time Map (2d).  Places a
        # per-(period, time) demand adder — the timed-sizing shape the
        # calibrator relies on.  ``convert_map_to_table`` emits the outer
        # (period) index, then the inner (time) index, then the value, so
        # the flattened row is [node, period, time, value] — matching this
        # 4-col header exactly.
        "cl_pars": [("node", "energy_margin_adder")],
        "header": "node,period,time,energy_margin_adder",
        "filename": "input/pdt_energy_margin_adder.csv",
        "filter_in_type": ["2d_map"],
    },
    {
        "cl_pars": [("node__profile", "profile_method")],
        "header": "node,profile,profile_method",
        "filename": "input/node__profile__profile_method.csv",
    },
    {
        "cl_pars": [("node", "storage_binding_method")],
        "header": "node,storage_binding_method",
        "filename": "input/node__storage_binding_method.csv",
    },
    {
        "cl_pars": [("node", "storage_nested_method")],
        "header": "node,storage_nested_method",
        "filename": "input/node__storage_nested_method.csv",
    },
    {
        "cl_pars": [("node", "storage_solve_horizon_method")],
        "header": "node,storage_solve_horizon_method",
        "filename": "input/node__storage_solve_horizon_method.csv",
    },
    {
        "cl_pars": [("node", "storage_start_end_method")],
        "header": "node,storage_start_end_method",
        "filename": "input/node__storage_start_end_method.csv",
    },
    {
        "cl_pars": [("node", "penalty_method")],
        "header": "node,penalty_method",
        "filename": "input/node__penalty_method.csv",
    },
    {
        # A label only (the results show the node's flows in this unit per hour): read by process_outputs
        # (flextool.units_of_measure.read_node_units), never by the engine.  Explicit values only; a node
        # without one is MWh.
        "cl_pars": [("node", "unit_of_measure")],
        "header": "node,unit_of_measure",
        "filename": "input/node__unit_of_measure.csv",
        "filter_in_type": ["str"],
    },
    {
        # A built-in storage's own unit (a label; its results are in it where measured at the storage): read by
        # process_outputs (flextool.units_of_measure.read_storage_units), never by the engine.
        "cl_pars": [("storage", "unit_of_measure")],
        "header": "storage,unit_of_measure",
        "filename": "input/storage__unit_of_measure.csv",
        "filter_in_type": ["str"],
    },
    {
        "cl_pars": [("node", "penalty_down"), ("node", "penalty_up"), ("node", "self_discharge_loss"),
                    ("node", "availability"), ("node", "storage_state_reference_value")],
        "header": "node,nodeParam,time,pt_node",
        "filename": "input/pt_node.csv",
        "filter_in_type": ["1d_map", "array", "time_series"],
        "filter_out_index": "period",
        "param_print": True,
    },
    {
        "cl_pars": [("node", "penalty_down"), ("node", "penalty_up"), ("node", "self_discharge_loss"),
                    ("node", "availability"), ("node", "storage_state_reference_value")],
        "header": "node,nodeParam,branch,time_start,time,pt_node",
        "filename": "input/pbt_node.csv",
        "filter_in_type": ["3d_map"],
        "param_print": True,
    },
    {
        # Genuine 2-D maps of the same parameters: outer index "period", inner index "time". Neither ``pt_node``
        # (``filter_out_index: "period"`` drops a period-outer map) nor ``pd_node`` (``filter_in_type: ["1d_map"]``
        # rejects a 2-D map's dimension count) carries one, so without this spec the emit ``pdtNode`` frame (the
        # penalty seed and the ``--csv-dump`` ``solve_data/pdtNode.csv``) showed the class default for a period x
        # time map. ``filter_out_index: "time"`` rejects the (disallowed) time-outer shape.
        "cl_pars": [("node", "penalty_down"), ("node", "penalty_up"), ("node", "self_discharge_loss"),
                    ("node", "availability"), ("node", "storage_state_reference_value")],
        "header": "node,nodeParam,period,time,pdt_node",
        "filename": "input/pdt_node.csv",
        "filter_in_type": ["2d_map"],
        "filter_out_index": "time",
        "param_print": True,
    },
    {
        "cl_pars": [("node", "inflow")],
        "header": "node,time,pt_node_inflow",
        "filename": "input/pt_node_inflow.csv",
        "filter_in_type": ["1d_map", "array", "time_series"],
        "filter_out_index": "period",
    },
    {
        "cl_pars": [("node", "inflow")],
        "header": "node,branch,time_start,time,pbt_node_inflow",
        "filename": "input/pbt_node_inflow.csv",
        "filter_in_type": ["3d_map"],
    },
    {
        "cl_pars": [("node", "annual_flow"),
                    ("node", "peak_inflow"),
                    ("node", "invest_forced"),
                    ("node", "invest_max_period"),
                    ("node", "invest_min_period"),
                    ("node", "retire_forced"),
                    ("node", "retire_max_period"),
                    ("node", "retire_min_period"),
                    ("node", "invest_cost"),
                    ("node", "net_salvage_value"),
                    ("node", "discount_rate"),
                    ("node", "lifetime_technical"),
                    ("node", "payback_time"),
                    ("node", "life_extension_cost"),
                    ("node", "life_extension_years"),
                    ("node", "fixed_cost"),
                    ("node", "storage_state_reference_price"),
                    ("node", "storage_nested_shortfall_penalty"),
                    ("node", "availability"),
                    ("node", "penalty_up"),
                    ("node", "penalty_down"),
                    ("node", "cumulative_max_capacity"),
                    ("node", "cumulative_min_capacity"),
                    ("node", "self_discharge_loss"),
                    ("node", "existing"),
                    ("node", "storage_state_reference_value")],
        "header": "node,nodeParam,period,pd_node",
        "filename": "input/pd_node.csv",
        "filter_in_type": ["1d_map"],
        "filter_out_index": "time",
        "param_print": True,
    },
    # --- process parameters ---
    {
        "cl_pars": [("unit__outputNode", "conversion_flow_coeff")],
        "header": "process,sink,p_process_sink_conversion_flow_coeff",
        "filename": "input/p_process_sink_conversion_flow_coeff.csv",
        "filter_in_type": ["float", "str", "bool"],
    },
    {
        "cl_pars": [("unit__inputNode", "conversion_flow_coeff")],
        "header": "process,source,p_process_source_conversion_flow_coeff",
        "filename": "input/p_process_source_conversion_flow_coeff.csv",
        "filter_in_type": ["float", "str", "bool"],
    },
    {
        "cl_pars": [("unit__outputNode", "capacity_max_coeff")],
        "header": "process,sink,p_process_sink_capacity_max_coeff",
        "filename": "input/p_process_sink_capacity_max_coeff.csv",
        "filter_in_type": ["float", "str", "bool"],
    },
    {
        "cl_pars": [("unit__outputNode", "capacity_min_coeff")],
        "header": "process,sink,p_process_sink_capacity_min_coeff",
        "filename": "input/p_process_sink_capacity_min_coeff.csv",
        "filter_in_type": ["float", "str", "bool"],
    },
    {
        "cl_pars": [("unit__inputNode", "input_share_max")],
        "header": "process,source,p_process_source_input_share_max",
        "filename": "input/p_process_source_input_share_max.csv",
        "filter_in_type": ["float", "str", "bool"],
    },
    {
        "cl_pars": [("unit__inputNode", "input_share_min")],
        "header": "process,source,p_process_source_input_share_min",
        "filename": "input/p_process_source_input_share_min.csv",
        "filter_in_type": ["float", "str", "bool"],
    },
    {
        "cl_pars": [("connection", "is_DC")],
        "header": "process",
        "filename": "input/process_nonSync_connection.csv",
        "filter_in_value": "yes",
        "no_value": True,
    },
    {
        "cl_pars": [("unit__outputNode", "other_operational_cost")],
        "header": "process,sink,sourceSinkTimeParam,time,pt_process_sink",
        "filename": "input/pt_process_sink.csv",
        "filter_in_type": ["1d_map"],
        "filter_out_index": "period",
        "param_print": True,
    },
    {
        "cl_pars": [("unit__outputNode", "other_operational_cost")],
        "header": "process,sink,sourceSinkPeriodParam,period,pd_process_sink",
        "filename": "input/pd_process_sink.csv",
        "filter_in_type": ["1d_map"],
        "filter_out_index": "time",
        "param_print": True,
    },
    {
        "cl_pars": [("unit__outputNode", "other_operational_cost")],
        "header": "process,sink,sourceSinkTimeParam,branch,time_start,time,pbt_process_sink",
        "filename": "input/pbt_process_sink.csv",
        "filter_in_type": ["3d_map"],
        "param_print": True,
    },
    {
        "cl_pars": [("unit__inputNode", "other_operational_cost")],
        "header": "process,source,sourceSinkTimeParam,time,pt_process_source",
        "filename": "input/pt_process_source.csv",
        "filter_in_type": ["1d_map"],
        "filter_out_index": "period",
        "param_print": True,
    },
    {
        "cl_pars": [("unit__inputNode", "other_operational_cost")],
        "header": "process,source,sourceSinkPeriodParam,period,pd_process_source",
        "filename": "input/pd_process_source.csv",
        "filter_in_type": ["1d_map"],
        "filter_out_index": "time",
        "param_print": True,
    },
    {
        "cl_pars": [("unit__inputNode", "other_operational_cost")],
        "header": "process,source,sourceSinkTimeParam,branch,time_start,time,pbt_process_source",
        "filename": "input/pbt_process_source.csv",
        "filter_in_type": ["3d_map"],
        "param_print": True,
    },
    {
        "cl_pars": [("connection__profile", "profile_method")],
        "header": "process,profile,profile_method",
        "filename": "input/process__profile__profile_method.csv",
    },
    {
        "cl_pars": [("unit__outputNode", "ramp_method"), ("unit__inputNode", "ramp_method")],
        "header": "process,node,ramp_method",
        "filename": "input/process__node__ramp_method.csv",
    },
    {
        "cl_pars": [("unit", "startup_method"), ("connection", "startup_method")],
        "header": "process,startup_method",
        "filename": "input/process__startup_method.csv",
    },
    {
        "cl_pars": [("unit", "conversion_method"), ("connection", "transfer_method")],
        "header": "process,ct_method",
        "filename": "input/process__ct_method.csv",
    },
    # --- profile ---
    {
        "cl_pars": [("profile", "profile")],
        "header": "profile,time,pt_profile",
        "filename": "input/pt_profile.csv",
        "filter_in_type": ["1d_map"],
        "filter_out_index": "period",
    },
    {
        "cl_pars": [("profile", "profile")],
        "header": "profile,branch,time_start,time,pbt_profile",
        "filename": "input/pbt_profile.csv",
        "filter_in_type": ["3d_map"],
    },
    {
        "cl_pars": [("profile", "profile")],
        "header": "profile,period,pd_profile",
        "filename": "input/pd_profile.csv",
        "filter_in_type": ["1d_map"],
        "filter_out_index": "time",
    },
    {
        "cl_pars": [("profile", "profile")],
        "header": "profile,p_profile",
        "filename": "input/p_profile.csv",
        "filter_in_type": ["float", "str", "bool"],
    },
    # --- reserve ---
    {
        "cl_pars": [("reserve__upDown__group", "increase_reserve_ratio"),
                    ("reserve__upDown__group", "penalty_reserve"),
                    ("reserve__upDown__group", "reservation")],
        "header": "reserve,upDown,group,reserveParam,p_reserve_upDown_group",
        "filename": "input/p_reserve__upDown__group.csv",
        "filter_in_type": ["float", "str", "bool"],
        "param_print": True,
    },
    {
        "cl_pars": [("reserve__upDown__group", "reservation")],
        "header": "reserve,upDown,group,reserveParam,time,pt_reserve_upDown_group",
        "filename": "input/pt_reserve__upDown__group.csv",
        "filter_in_type": ["1d_map"],
        "filter_out_index": "period",
        "param_print": True,
    },
    {
        "cl_pars": [("reserve__upDown__group", "reservation")],
        "header": "reserve,upDown,group,reserveParam,branch,time_start,time,pbt_reserve_upDown_group",
        "filename": "input/pbt_reserve__upDown__group.csv",
        "filter_in_type": ["3d_map"],
        "param_print": True,
    },
    {
        "cl_pars": [("reserve__upDown__group", "reserve_method")],
        "header": "reserve,upDown,group,method",
        "filename": "input/reserve__upDown__group__method.csv",
    },
    # --- solve ---
    {
        "cl_pars": [("solve", "solver")],
        "header": "solve,solver",
        "filename": "input/solver.csv",
    },
    {
        "cl_pars": [("solve", "timeline_hole_multiplier")],
        "header": "solve,p_hole_multiplier",
        "filename": "input/solve_hole_multiplier.csv",
    },
    {
        "cl_pars": [("solve", "solver_precommand")],
        "header": "solve,solver_precommand",
        "filename": "input/solver_precommand.csv",
    },
    {
        "cl_pars": [("solve", "solver_arguments")],
        "header": "solve,arguments",
        "filename": "input/solver_arguments.csv",
    },
    {
        "cl_pars": [("solve", "solve_mode")],
        "header": "param,solve,value",
        "filename": "input/solve_mode.csv",
        "param_print": True,
        "param_loc": 0,
    },
    {
        "cl_pars": [("solve", "contains_solves")],
        "header": "solve,include_solve",
        "filename": "input/solve__contains_solve.csv",
    },
    {
        "cl_pars": [("solve", "realized_periods")],
        "header": "solve,roll,period",
        "filename": "input/solve__realized_period_2d_map.csv",
        "filter_in_type": ["2d_map"],
        "no_value": True,
    },
    {
        "cl_pars": [("solve", "plans_to_lower_solve_periods")],
        "header": "solve,roll,period",
        "filename": "input/solve__plans_to_lower_solve_period_2d_map.csv",
        "filter_in_type": ["2d_map"],
        "no_value": True,
    },
    {
        "cl_pars": [("solve", "invest_periods")],
        "header": "solve,roll,period",
        "filename": "input/solve__invest_period_2d_map.csv",
        "filter_in_type": ["2d_map"],
        "no_value": True,
    },
    {
        "cl_pars": [("solve", "realized_periods")],
        "header": "solve,period",
        "filename": "input/solve__realized_period.csv",
        "filter_in_type": ["array", "1d_map"],
    },
    {
        "cl_pars": [("solve", "realized_invest_periods")],
        "header": "solve,invest_realized_period",
        "filename": "input/solve__realized_invest_period.csv",
        "filter_in_type": ["array", "1d_map"],
    },
    {
        "cl_pars": [("solve", "realized_invest_periods")],
        "header": "solve,roll,period",
        "filename": "input/solve__realized_invest_period_2d_map.csv",
        "filter_in_type": ["2d_map"],
        "no_value": True,
    },
    {
        "cl_pars": [("solve", "plans_to_lower_solve_periods")],
        "header": "solve,period",
        "filename": "input/solve__plans_to_lower_solve_period.csv",
        "filter_in_type": ["array", "1d_map"],
    },
    {
        "cl_pars": [("solve", "invest_periods")],
        "header": "solve,period",
        "filename": "input/solve__invest_period.csv",
        "filter_in_type": ["array", "1d_map"],
    },
    # --- timeline ---
    {
        "cl_pars": [("timeline", "timestep_duration")],
        "header": "timeline,timestep,duration",
        "filename": "input/timeline.csv",
    },
    # --- process time-series / period / branch ---
    {
        "cl_pars": [("unit", "efficiency"),
                    ("unit", "efficiency_at_min_load"),
                    ("unit", "min_load"),
                    ("unit", "availability"),
                    ("connection", "efficiency"),
                    ("connection", "efficiency_at_min_load"),
                    ("connection", "min_load"),
                    ("connection", "other_operational_cost"),
                    ("connection", "availability")],
        "header": "process,processParam,time,pt_process",
        "filename": "input/pt_process.csv",
        "filter_in_type": ["1d_map"],
        "filter_out_index": "period",
        "param_print": True,
    },
    {
        # Genuine 2-D maps of the same parameters: outer index "period", inner index "time". Neither
        # ``pt_process`` (``filter_out_index: "period"`` drops a period-outer map) nor ``pd_process``
        # (``filter_in_type: ["1d_map"]`` rejects a 2-D map's dimension count) carries one, so without this
        # spec a period × time map of the efficiency family reached no tier of the emit ``pdtProcess``
        # cascade on rolling / nested / stochastic-rolling sub-solves (Q13). ``filter_out_index: "time"``
        # rejects the (disallowed) time-outer shape.
        "cl_pars": [("unit", "efficiency"),
                    ("unit", "efficiency_at_min_load"),
                    ("unit", "min_load"),
                    ("unit", "availability"),
                    ("connection", "efficiency"),
                    ("connection", "efficiency_at_min_load"),
                    ("connection", "min_load"),
                    ("connection", "other_operational_cost"),
                    ("connection", "availability")],
        "header": "process,processParam,period,time,pdt_process",
        "filename": "input/pdt_process.csv",
        "filter_in_type": ["2d_map"],
        "filter_out_index": "time",
        "param_print": True,
    },
    {
        "cl_pars": [("unit__outputNode", "is_non_synchronous")],
        "header": "process,sink",
        "filename": "input/process__sink_nonSync_unit.csv",
        "filter_in_value": "yes",
        "no_value": True,
    },
    {
        "cl_pars": [("unit__node__profile", "profile_method")],
        "header": "process,node,profile,profile_method",
        "filename": "input/process__node__profile__profile_method.csv",
    },
    {
        "cl_pars": [("unit__inputNode", "inertia_constant"),
                    ("unit__inputNode", "other_operational_cost"),
                    ("unit__inputNode", "ramp_cost"),
                    ("unit__inputNode", "ramp_speed_down"),
                    ("unit__inputNode", "ramp_speed_up")],
        "header": "process,source,sourceSinkParam,p_process_source",
        "filename": "input/p_process_source.csv",
        "filter_in_type": ["float"],
        "param_print": True,
    },
    {
        "cl_pars": [("unit__outputNode", "inertia_constant"),
                    ("unit__outputNode", "other_operational_cost"),
                    ("unit__outputNode", "ramp_cost"),
                    ("unit__outputNode", "ramp_speed_down"),
                    ("unit__outputNode", "ramp_speed_up")],
        "header": "process,sink,sourceSinkParam,p_process_sink",
        "filename": "input/p_process_sink.csv",
        "filter_in_type": ["float"],
        "param_print": True,
    },
    {
        "cl_pars": [("reserve__upDown__unit__node", "increase_reserve_ratio"),
                    ("reserve__upDown__unit__node", "large_failure_ratio"),
                    ("reserve__upDown__unit__node", "max_share"),
                    ("reserve__upDown__unit__node", "reliability"),
                    ("reserve__upDown__connection__node", "increase_reserve_ratio"),
                    ("reserve__upDown__connection__node", "large_failure_ratio"),
                    ("reserve__upDown__connection__node", "max_share"),
                    ("reserve__upDown__connection__node", "reliability")],
        "header": "process,reserve,upDown,node,reserveParam,p_process_reserve_upDown_node",
        "filename": "input/p_process__reserve__upDown__node.csv",
        "filter_in_type": ["float", "str", "bool"],
        "param_print": True,
        "dimens": [1, 2, 0, 3],
    },
    {
        "cl_pars": [("unit__outputNode", "constraint_flow_coeff"),
                    ("unit__inputNode", "constraint_flow_coeff"),
                    ("connection__node", "constraint_flow_coeff")],
        "header": "process,node,constraint,p_process_node_constraint_flow_coeff",
        "filename": "input/p_process_node_constraint_flow_coeff.csv",
        "filter_in_type": ["1d_map"],
    },
    {
        "cl_pars": [("unit", "constraint_invested_capacity_coeff"),
                    ("connection", "constraint_invested_capacity_coeff")],
        "header": "process,constraint,p_process_constraint_invested_capacity_coeff",
        "filename": "input/p_process_constraint_invested_capacity_coeff.csv",
        "filter_in_type": ["1d_map"],
    },
    {
        "cl_pars": [("unit", "constraint_cumulative_pre_built_capacity_coeff"),
                    ("connection", "constraint_cumulative_pre_built_capacity_coeff")],
        "header": "process,constraint,p_process_constraint_prebuilt_capacity_coeff",
        "filename": "input/p_process_constraint_cumulative_pre_built_capacity_coeff.csv",
        "filter_in_type": ["1d_map"],
    },
    {
        "cl_pars": [("unit", "constraint_capacity_coeff"),
                    ("connection", "constraint_capacity_coeff")],
        "header": "process,constraint,p_process_constraint_capacity_coeff",
        "filename": "input/p_process_constraint_capacity_coeff.csv",
        "filter_in_type": ["1d_map"],
    },
    {
        "cl_pars": [("unit", "constraint_retired_capacity_coeff"),
                    ("connection", "constraint_retired_capacity_coeff")],
        "header": "process,constraint,p_process_constraint_retired_capacity_coeff",
        "filename": "input/p_process_constraint_retired_capacity_coeff.csv",
        "filter_in_type": ["1d_map"],
    },
    {
        "cl_pars": [("unit", "constraint_in_construction_capacity_coeff"),
                    ("connection", "constraint_in_construction_capacity_coeff")],
        "header": "process,constraint,p_process_constraint_in_construction_capacity_coeff",
        "filename": "input/p_process_constraint_in_construction_capacity_coeff.csv",
        "filter_in_type": ["1d_map"],
    },
    # Units only: a connection ``delay`` is not implemented and is ignored
    # (``_validators.validate_connection_delay`` warns about it).
    {
        "cl_pars": [("unit", "delay")],
        "header": "process,delay_duration,p_process_delay_weighted",
        "filename": "input/p_process_delay_weighted.csv",
        "filter_in_type": ["1d_map"],
    },
    {
        "cl_pars": [("unit", "delay")],
        "header": "process,delay_duration",
        "filename": "input/process_delay_single.csv",
        "filter_in_type": ["str", "float"],
    },
    # --- p_process (scalars) ---
    {
        "cl_pars": [("unit", "availability"),
                    ("unit", "cumulative_max_capacity"),
                    ("unit", "cumulative_min_capacity"),
                    ("unit", "efficiency"),
                    ("unit", "efficiency_at_min_load"),
                    ("unit", "existing"),
                    ("unit", "fixed_cost"),
                    ("unit", "discount_rate"),
                    ("unit", "invest_cost"),
                    ("unit", "invest_max_total"),
                    ("unit", "invest_min_total"),
                    ("unit", "invest_max_period"),
                    ("unit", "invest_min_period"),
                    ("unit", "lifetime_technical"),
                    ("unit", "payback_time"),
                    ("unit", "life_extension_cost"),
                    ("unit", "life_extension_years"),
                    ("unit", "min_downtime"),
                    ("unit", "min_load"),
                    ("unit", "min_uptime"),
                    ("unit", "retire_max_total"),
                    ("unit", "retire_min_total"),
                    ("unit", "retire_max_period"),
                    ("unit", "retire_min_period"),
                    ("unit", "net_salvage_value"),
                    ("unit", "startup_cost"),
                    ("unit", "virtual_unitsize"),
                    ("connection", "availability"),
                    ("connection", "cumulative_max_capacity"),
                    ("connection", "cumulative_min_capacity"),
                    ("connection", "efficiency"),
                    ("connection", "existing"),
                    ("connection", "fixed_cost"),
                    ("connection", "discount_rate"),
                    ("connection", "invest_cost"),
                    ("connection", "invest_max_total"),
                    ("connection", "invest_min_total"),
                    ("connection", "invest_max_period"),
                    ("connection", "invest_min_period"),
                    ("connection", "lifetime_technical"),
                    ("connection", "payback_time"),
                    ("connection", "life_extension_cost"),
                    ("connection", "life_extension_years"),
                    ("connection", "other_operational_cost"),
                    ("connection", "retire_max_total"),
                    ("connection", "retire_min_total"),
                    ("connection", "retire_max_period"),
                    ("connection", "retire_min_period"),
                    ("connection", "net_salvage_value"),
                    ("connection", "startup_cost"),
                    ("connection", "virtual_unitsize")],
        "header": "process,processParam,p_process",
        "filename": "input/p_process.csv",
        "filter_in_type": ["float", "str", "bool"],
        "param_print": True,
    },
    # --- p_node (scalars) ---
    {
        "cl_pars": [("node", "annual_flow"),
                    ("node", "availability"),
                    ("node", "cumulative_max_capacity"),
                    ("node", "cumulative_min_capacity"),
                    ("node", "existing"),
                    ("node", "fixed_cost"),
                    ("node", "inflow"),
                    ("node", "discount_rate"),
                    ("node", "invest_cost"),
                    ("node", "invest_forced"),
                    ("node", "invest_max_total"),
                    ("node", "invest_min_total"),
                    ("node", "invest_max_period"),
                    ("node", "invest_min_period"),
                    ("node", "lifetime_technical"),
                    ("node", "payback_time"),
                    ("node", "life_extension_cost"),
                    ("node", "life_extension_years"),
                    ("node", "peak_inflow"),
                    ("node", "penalty_down"),
                    ("node", "penalty_up"),
                    ("node", "retire_max_total"),
                    ("node", "retire_min_total"),
                    ("node", "retire_max_period"),
                    ("node", "retire_min_period"),
                    ("node", "net_salvage_value"),
                    ("node", "self_discharge_loss"),
                    ("node", "storage_nested_shortfall_penalty"),
                    ("node", "storage_state_end"),
                    ("node", "storage_state_reference_price"),
                    ("node", "storage_state_reference_value"),
                    ("node", "storage_state_start"),
                    ("node", "virtual_unitsize")],
        "header": "node,nodeParam,p_node",
        "filename": "input/p_node.csv",
        "filter_in_type": ["float", "str", "bool"],
        "param_print": True,
    },
    # --- group__process ---
    {
        "cl_pars": [("group__unit", "groupParam"), ("group__connection", "groupParam")],
        "header": "group,process,groupParam,p_group_process_s",
        "filename": "input/p_group__process.csv",
        "param_print": True,
    },
    # --- p_group (scalars) ---
    {
        "cl_pars": [("group", "groupParam"),
                    ("group", "capacity_margin_absolute"),
                    ("group", "capacity_margin_relative"),
                    ("group", "co2_max_total"),
                    ("group", "co2_price"),
                    ("group", "inertia_limit"),
                    ("group", "invest_max_total"),
                    ("group", "invest_min_total"),
                    ("group", "non_synchronous_limit"),
                    ("group", "penalty_capacity_margin"),
                    ("group", "penalty_inertia"),
                    ("group", "penalty_non_synchronous"),
                    # Agent 1.9: v51 group-level new_stepduration is
                    # numeric so it flows through the normal p_group
                    # numeric channel.  The companion
                    # ``decomposition_method`` is a *string* enum and
                    # would break ``p_group``'s numeric type — it lives
                    # in its own ``input/p_group_decomposition.csv``
                    # written below (consumed only by ``blocks.py``).
                    ("group", "new_stepduration")],
        "header": "group,groupParam,p_group",
        "filename": "input/p_group.csv",
        "filter_in_type": ["float", "str", "bool"],
        "param_print": True,
    },
    # Agent 1.9: separate file for the (string) decomposition_method
    # so the numeric p_group channel stays clean.  ``blocks.py``
    # falls back to this file when the row isn't found in
    # ``p_group.csv``.
    {
        "cl_pars": [("group", "decomposition_method")],
        "header": "group,groupParam,p_group",
        "filename": "input/p_group_decomposition.csv",
        "filter_in_type": ["str"],
        "param_print": True,
    },
    # --- p_flowgroup (scalars) ---
    # v58 split: the 4 numeric flow-limit params live on the dedicated
    # ``flowGroup`` class (see specs/nodegroup_flowgroup_db_split.md §5.1).
    {
        "cl_pars": [("flowGroup", "groupParam"),
                    ("flowGroup", "max_cumulative_flow"),
                    ("flowGroup", "max_instant_flow"),
                    ("flowGroup", "min_cumulative_flow"),
                    ("flowGroup", "min_instant_flow")],
        "header": "flowGroup,groupParam,p_flowgroup",
        "filename": "input/p_flowgroup.csv",
        "filter_in_type": ["float", "str", "bool"],
        "param_print": True,
    },
    # --- pd_process (period maps) ---
    # Also carries the period twin of every ``pt_process`` parameter (and ``startup_cost``): ``pt_process`` drops
    # period-labelled maps (``filter_out_index: "period"``), so without the twin a 1-D period map of efficiency /
    # min_load / availability never reached the emit ``pdtProcess`` cascade that rolling and nested sub-solves read
    # (same pairing as ``pd_node`` / ``pt_node``).  Timestep-keyed rows of the twins (silent-``x`` time maps) are
    # dropped in ``input_derivation.run`` (``PD_PROCESS_DROP_TIMESTEP_KEYS``; ``pd_node`` likewise with
    # ``PD_NODE_DROP_TIMESTEP_KEYS``, ``pd_process_sink`` / ``pd_process_source`` with
    # ``PD_SOURCE_SINK_DROP_TIMESTEP_KEYS``).
    {
        "cl_pars": [("unit", "invest_forced"),
                    ("unit", "invest_max_period"),
                    ("unit", "invest_min_period"),
                    ("unit", "retire_forced"),
                    ("unit", "retire_max_period"),
                    ("unit", "retire_min_period"),
                    ("unit", "invest_cost"),
                    ("unit", "net_salvage_value"),
                    ("unit", "discount_rate"),
                    ("unit", "lifetime_technical"),
                    ("unit", "payback_time"),
                    ("unit", "life_extension_cost"),
                    ("unit", "life_extension_years"),
                    ("unit", "fixed_cost"),
                    ("unit", "existing"),
                    ("unit", "cumulative_max_capacity"),
                    ("unit", "cumulative_min_capacity"),
                    ("connection", "invest_forced"),
                    ("connection", "invest_max_period"),
                    ("connection", "invest_min_period"),
                    ("connection", "retire_forced"),
                    ("connection", "retire_max_period"),
                    ("connection", "retire_min_period"),
                    ("connection", "invest_cost"),
                    ("connection", "net_salvage_value"),
                    ("connection", "discount_rate"),
                    ("connection", "lifetime_technical"),
                    ("connection", "payback_time"),
                    ("connection", "life_extension_cost"),
                    ("connection", "life_extension_years"),
                    ("connection", "fixed_cost"),
                    ("connection", "other_operational_cost"),
                    ("connection", "existing"),
                    ("connection", "cumulative_max_capacity"),
                    ("connection", "cumulative_min_capacity"),
                    ("unit", "efficiency"),
                    ("unit", "efficiency_at_min_load"),
                    ("unit", "min_load"),
                    ("unit", "availability"),
                    ("unit", "startup_cost"),
                    ("connection", "efficiency"),
                    ("connection", "efficiency_at_min_load"),
                    ("connection", "min_load"),
                    ("connection", "availability"),
                    ("connection", "startup_cost")],
        "header": "process,processParam,period,pd_process",
        "filename": "input/pd_process.csv",
        "filter_in_type": ["1d_map"],
        "filter_out_index": "time",
        "param_print": True,
    },
    # --- model inflation ---
    {
        "cl_pars": [("model", "social_discount_rate")],
        "header": "model,p_social_discount_rate",
        "filename": "input/p_social_discount_rate.csv",
    },
    {
        "cl_pars": [("model", "discount_offset_operations")],
        "header": "model,p_discount_offset_operations",
        "filename": "input/p_discount_offset_operations.csv",
    },
    {
        "cl_pars": [("model", "discount_offset_investment")],
        "header": "model,p_discount_offset_investment",
        "filename": "input/p_discount_offset_investment.csv",
    },
    {
        "cl_pars": [("model", "max_flow_for_unconstrained_variables")],
        "header": "model,p_max_flow_for_unconstrained_variables",
        "filename": "input/p_max_flow_for_unconstrained_variables.csv",
    },
    {
        "cl_pars": [("model", "small_number_threshold")],
        "header": "model,p_small_number_threshold",
        "filename": "input/p_small_number_threshold.csv",
    },
    # --- pdt_group (time maps) ---
    {
        "cl_pars": [("group", "co2_max_period"),
                    ("group", "co2_price"),
                    ("group", "inertia_limit"),
                    ("group", "invest_max_period"),
                    ("group", "invest_min_period"),
                    ("group", "invest_min_total"),
                    ("group", "non_synchronous_limit"),
                    ("group", "penalty_capacity_margin"),
                    ("group", "penalty_inertia"),
                    ("group", "penalty_non_synchronous")],
        "header": "group,groupParam,time,pt_group",
        "filename": "input/pdt_group.csv",
        "filter_in_type": ["1d_map"],
        "param_print": True,
    },
    # --- pdt_flowgroup (time maps) ---
    # v58 split: time-varying flow-limit params on ``flowGroup``.
    {
        "cl_pars": [("flowGroup", "max_cumulative_flow"),
                    ("flowGroup", "max_instant_flow"),
                    ("flowGroup", "min_cumulative_flow"),
                    ("flowGroup", "min_instant_flow")],
        "header": "flowGroup,groupParam,time,pt_flowgroup",
        "filename": "input/pdt_flowgroup.csv",
        "filter_in_type": ["1d_map"],
        "param_print": True,
    },
    # --- pbt_process (branch maps) ---
    {
        "cl_pars": [("unit", "efficiency"),
                    ("unit", "efficiency_at_min_load"),
                    ("unit", "min_load"),
                    ("unit", "availability"),
                    ("connection", "efficiency"),
                    ("connection", "efficiency_at_min_load"),
                    ("connection", "min_load"),
                    ("connection", "other_operational_cost"),
                    ("connection", "availability")],
        "header": "process,processParam,branch,time_start,time,pbt_process",
        "filename": "input/pbt_process.csv",
        "filter_in_type": ["3d_map"],
        "param_print": True,
    },
    # --- optional outputs ---
    {
        "cl_pars": [("model", "output_horizon")],
        "header": "output,value",
        "filename": "input/optional_outputs.csv",
        "param_print": True,
        "no_entity": True,
    },
    {
        "cl_pars": [("group", "print_indicators")],
        "header": "nodeGroupIndicators",
        "filename": "input/nodeGroupIndicators.csv",
        "filter_in_value": "yes",
        "no_value": True,
    },
    {
        "cl_pars": [("flowGroup", "flow_aggregator")],
        "header": "flowGroupIndicators",
        "filename": "input/flowGroupIndicators.csv",
        "filter_in_value": {"standalone_aggregator_only", "both"},
        "no_value": True,
    },
    {
        "cl_pars": [("group", "has_non_synchronous")],
        "header": "groupNonSync",
        "filename": "input/groupNonSync.csv",
        "filter_in_value": "yes",
        "no_value": True,
    },
]


_DEFAULT_VALUES_SPECS: list[dict] = [
    {
        "cl_pars": [("node", "penalty_up"), ("node", "penalty_down")],
        "header": "class,paramName,default_value",
        "filename": "input/default_values.csv",
        "filter_in_type": ["float", "str", "bool"],
    },
    {
        "cl_pars": [("model", "version")],
        "header": "version",
        "filename": "input/db_version.csv",
        "filter_in_type": ["float", "str", "bool"],
        "only_value": True,
    },
]


# ---------------------------------------------------------------------------
# Methods mapping — must stay in sync with flextool_base.dat ``set methods``
# ---------------------------------------------------------------------------

# (ct_method, startup_method, fork_method) -> method
METHODS_MAPPING: dict[tuple[str, str, str], str] = {
    ("constant_efficiency", "no_startup", "fork_no"): "method_1way_1var_off",
    ("constant_efficiency", "no_startup", "fork_yes"): "method_1way_nvar_off",
    ("constant_efficiency", "linear", "fork_no"): "method_1way_1var_LP",
    ("constant_efficiency", "linear", "fork_yes"): "method_1way_nvar_LP",
    ("constant_efficiency", "binary", "fork_no"): "method_1way_1var_MIP",
    ("constant_efficiency", "binary", "fork_yes"): "method_1way_nvar_MIP",
    ("no_losses_no_variable_cost", "no_startup", "fork_no"): "method_2way_1var_off",
    ("no_losses_no_variable_cost", "no_startup", "fork_yes"): "method_2way_nvar_off",
    ("variable_cost_only", "no_startup", "fork_no"): "method_2way_2var_off",
    ("variable_cost_only", "no_startup", "fork_yes"): "method_2way_nvar_off",
    ("regular", "no_startup", "fork_no"): "method_2way_2var_exclude",
    ("regular", "no_startup", "fork_yes"): "not_applicable",
    ("exclusive_mip", "no_startup", "fork_no"): "method_2way_2var_MIP_exclude",
    ("exclusive_mip", "no_startup", "fork_yes"): "not_applicable",
    # Two-way connections with a startup method: the flow shape of the no-startup entry (the online
    # variables come from the startup method, not from the internal method).
    ("no_losses_no_variable_cost", "linear", "fork_no"): "method_2way_1var_off",
    ("no_losses_no_variable_cost", "linear", "fork_yes"): "method_2way_nvar_off",
    ("no_losses_no_variable_cost", "binary", "fork_no"): "method_2way_1var_off",
    ("no_losses_no_variable_cost", "binary", "fork_yes"): "method_2way_nvar_off",
    ("variable_cost_only", "linear", "fork_no"): "method_2way_2var_off",
    ("variable_cost_only", "linear", "fork_yes"): "method_2way_nvar_off",
    ("variable_cost_only", "binary", "fork_no"): "method_2way_2var_off",
    ("variable_cost_only", "binary", "fork_yes"): "method_2way_nvar_off",
    ("regular", "linear", "fork_no"): "method_2way_2var_exclude",
    ("regular", "linear", "fork_yes"): "not_applicable",
    ("regular", "binary", "fork_no"): "method_2way_2var_exclude",
    ("regular", "binary", "fork_yes"): "not_applicable",
    ("exclusive_mip", "linear", "fork_no"): "method_2way_2var_MIP_exclude",
    ("exclusive_mip", "linear", "fork_yes"): "not_applicable",
    ("exclusive_mip", "binary", "fork_no"): "method_2way_2var_MIP_exclude",
    ("exclusive_mip", "binary", "fork_yes"): "not_applicable",
    ("min_load_efficiency", "no_startup", "fork_no"): "not_applicable",
    ("min_load_efficiency", "no_startup", "fork_yes"): "not_applicable",
    ("min_load_efficiency", "linear", "fork_no"): "method_1way_1var_LP",
    ("min_load_efficiency", "linear", "fork_yes"): "method_1way_nvar_LP",
    ("min_load_efficiency", "binary", "fork_no"): "method_1way_1var_MIP",
    ("min_load_efficiency", "binary", "fork_yes"): "method_1way_nvar_MIP",
    ("piecewise_linear", "no_startup", "fork_no"): "method_1way_1var_off",
    ("piecewise_linear", "no_startup", "fork_yes"): "method_1way_nvar_off",
    ("piecewise_linear", "linear", "fork_no"): "method_1way_1var_LP",
    ("piecewise_linear", "linear", "fork_yes"): "method_1way_nvar_LP",
    ("piecewise_linear", "binary", "fork_no"): "method_1way_1var_MIP",
    ("piecewise_linear", "binary", "fork_yes"): "method_1way_nvar_MIP",
    ("none", "no_startup", "fork_no"): "method_1way_1var_off",
    ("none", "no_startup", "fork_yes"): "method_1way_nvar_off",
    ("none", "linear", "fork_no"): "method_1way_1var_LP",
    ("none", "linear", "fork_yes"): "method_1way_nvar_LP",
    ("none", "binary", "fork_no"): "method_1way_1var_MIP",
    ("none", "binary", "fork_yes"): "method_1way_nvar_MIP",
    ("unidirectional", "no_startup", "fork_no"): "method_1way_1var_off",
    ("unidirectional", "no_startup", "fork_yes"): "method_1way_nvar_off",
    ("unidirectional", "linear", "fork_no"): "method_1way_1var_LP",
    ("unidirectional", "linear", "fork_yes"): "method_1way_nvar_LP",
    ("unidirectional", "binary", "fork_no"): "method_1way_1var_MIP",
    ("unidirectional", "binary", "fork_yes"): "method_1way_nvar_MIP",
}
