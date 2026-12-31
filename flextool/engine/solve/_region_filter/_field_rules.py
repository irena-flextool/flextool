"""The region rule of every :class:`FlexData` field: which rows of the whole system a Benders region keeps.

A rule is a tuple of ``(column, kind)``: the field keeps the rows whose value in each column is in the region's keep
set of that kind.  The kinds:

* ``node`` — the region's nodes and the shared ones (nodes of no region without a balance: commodity nodes);
* ``process`` — the region's units and connections (listed, or of its nodes only), the shared ones and the cut
  connections of its half-flows;
* ``entity`` — node ∪ process (the ``e`` axis);
* ``group`` — the groups with a member in the region (:func:`region_groups`);
* ``node_group`` — the groups with a member node in the region (``group_node``, ``group_storage_member``): the
  features that act on the group's nodes (reserve requirements, capacity margin, inertia, non-synchronous share,
  storage windows), whatever units or connections the group also lists;
* ``constraint`` — the user constraints with a term in the region (:func:`region_constraints`);
* ``any`` — entity ∪ group ∪ constraint (a carried window state keyed by node, group or constraint);
* ``arc`` (column ``p``) — the region's processes, without the arcs the split cuts (they become half-flows).

``()`` carries the field whole: time / period / solve data, scalars and lookup tables keyed by a commodity, a
profile or a reserve, whose rows act only through the rows of the kept entities.  :data:`SET_BY_SPLIT` are the fields
:func:`~._region_data._build_region_data` sets itself.  Every field has a rule (a test pins it), so a new field
cannot be carried whole into every region unnoticed.
"""
from __future__ import annotations

import dataclasses

import polars as pl

from polar_high import Param

from flextool.engine.preprocess.flex_data import FlexData
from flextool.engine.solve._region_filter._frames import STORAGE_VIEW_FIELDS, _is_in_keep

NODE, PROCESS, ENTITY, GROUP, CONSTRAINT, ANY, ARC = "node", "process", "entity", "group", "constraint", "any", "arc"
NODE_GROUP = "node_group"

#: The fields ``_build_region_data`` sets itself: the built-in storage view (by where the storage's state node is)
#: and the coarse processes (a cut arc keeps the solve's step).
SET_BY_SPLIT: tuple[str, ...] = (*(name for name, _ in STORAGE_VIEW_FIELDS), "processCoarse", "process_coarse_step")

_WHOLE: tuple[str, ...] = (
    # time, periods, branches, blocks, representative periods, solve flags
    "dt", "p_step_duration", "p_timestep_weight", "p_inflation_op", "p_period_share", "small_number_threshold",
    "p_years_represented_d", "p_window_fraction", "dd_forward", "p_inflation_op_run", "p_inflation_inv_run",
    "dt_ramp_link", "dt_online_wrap", "dt_ramp_carry", "relax_integrality", "relax_whole_units", "dt_online_carry",
    "storage_solve_at_model_end", "storage_rp_chain_at_model_end", "rp_storage_window",
    "dtttdt", "dtttdt_forward_only", "dtttdt_within_solve", "dtttdt_within_period", "p_nested_solve_first",
    "dtt_timeline_matching", "period_branch", "period_last", "block_layout", "period_block", "period_block_succ",
    "period_block_time", "dtttdt_block_interior", "dtttdt_block_lag", "solve_is_rolling", "period_block_chain",
    "rp_base_period_set", "rp_base_chain", "rp_base_first", "rp_base_last", "rp_block_first", "p_rp_last_step",
    "rp_base__rep", "rp_period_previous", "rp_base_step", "step_clock", "roll_closes_solve", "dtt__delay_duration",
    "pdt_branch_weight", "pd_branch_weight", "period_branch_full", "dt_non_anticipativity", "period_in_use_set",
    "label_steps", "period_invest", "dd_same_scenario", "pd_non_anticipativity", "d_leaf", "recourse_invest",
    "realized_dispatch", "plan_timesteps", "realized_invest_periods",
    # the decision types a market stage ties, p null for every process (a process filter would drop those rows)
    "na_market_ties",
    # the periods of the run, the steps that the solve does not realize, and the CO2 carry share of the solve's periods
    "run_periods", "look_ahead_steps", "p_co2_f_d_k",
    # the N-1 case (the DC lines in service) of each step, and the parts of the network, whose nodes can be split nodes
    "n_1_area", "n_1_side", "n_1_side_open",
    "n_1_case", "n_1_switched_block", "n_1_blocks", "n_1_injection_blocks",
    # lookup tables: commodity, profile, storage, reserve
    "p_commodity_price", "p_co2_content", "p_profile_value", "profile_with_share", "storage_unit_conversion", "reserve_released_dt",
    "commodity_with_ladder", "commodity_with_ladder_annual", "commodity_with_ladder_cumulative",
    "ci_ladder_cumulative", "commodity__tier_ann", "commodity__tier_cum", "p_ladder_ann_price",
    "p_ladder_ann_quantity", "p_ladder_cum_price", "p_ladder_cum_quantity", "p_commodity_unitsize", "p_f_d_k",
    "p_ladder_cum_realized_mwh", "p_ladder_cum_realized_represented", "ladder_period_order",
)

_BY_NODE: tuple[str, ...] = (
    "nodeBalance", "p_inflow", "p_penalty_up", "p_penalty_down", "nodeBalancePeriod", "nodeBalance_penalty_off",
    "nodeBalance_penalty_up_off", "nodeBalance_penalty_down_off", "nodeBalance_dt", "nd_invest_set",
    "nd_divest_set", "nodeState", "nodeState_dt", "nodeState_first_dt", "storage_state_node",
    "storage_bind_within_timeblock", "storage_bind_forward_only", "storage_bind_within_solve",
    "storage_bind_within_period", "storage_bind_within_solve_blended_weights",
    "storage_bind_within_period_blended_weights", "storage_bind_forward_only_blended_weights", "storage_fix_start",
    "storage_fix_end", "storage_roll_end", "p_roll_continue_state", "n_fix_storage_quantity",
    "ndt_fix_storage_quantity", "p_fix_storage_quantity", "n_fix_storage_usage", "ndt_fix_storage_usage",
    "p_fix_storage_usage", "ndt_fix_storage_price", "nodeState_last_dt", "nodeStateBlock", "nodeCoarse",
    "node_coarse_step", "node_coarse_interior", "nodeState_rp", "p_state_upper", "p_state_unitsize",
    "p_state_self_discharge", "p_state_start", "p_state_end", "p_state_existing_capacity",
    "p_storage_balance_window", "group_storage_member", "p_storage_max_advance_time", "p_storage_max_delay_time",
    "storage_use_reference_value", "p_storage_state_reference_value", "p_storage_state_reference_price",
    "node_profile_upper", "node_profile_lower", "node_profile_fixed", "node_profile_priced",
    "p_node_profile_fee_above", "p_node_profile_fee_above_quantity", "p_node_profile_fee_below",
    "p_node_profile_fee_below_quantity", "p_node_availability", "group_node",
    "p_positive_inflow", "p_negative_inflow", "p_inflow_unmargined", "pdtNodeInflow_per_step",
    "node_dc_power_flow", "node_reference_angle", "cnd_ladder", "cndi_ladder", "cndi_ladder_ann", "cndi_ladder_cum",
)

_BY_PROCESS: tuple[str, ...] = (
    "p_unitsize", "pd_neg_cap", "process_source_canonical", "process_sink_canonical",
    "p_process_sink_max_share_of_capacity", "p_process_source_input_share_max", "p_process_source_input_share_min",
    "p_slope", "process_indirect", "process_indirect_dt", "p_process_source_conversion_flow_coeff",
    "p_process_sink_conversion_flow_coeff", "p_process_existing_count", "p_process_availability", "pd_invest_set",
    "pd_divest_set", "p_ramp_speed_up_sink", "p_ramp_speed_down_sink", "p_ramp_speed_up_source",
    "p_ramp_speed_down_source", "process_online", "process_online_linear", "process_online_integer",
    "process_exact", "process_whole_units", "process_minload", "process_min_load_eff", "process_piecewise",
    "process_piecewise_needs_online", "process_piecewise_remap", "p_piecewise_slope", "p_piecewise_intercept",
    "p_piecewise_points", "p_online_dt", "pdt_online_linear", "pdt_online_integer", "p_min_load",
    "p_process_sink_min_share_of_min_load", "p_startup_cost", "p_section", "process_reserve_failure_method", "p_connection_former_count", "pdt_uptime_set", "pdt_downtime_set",
    "uptime_lookback", "downtime_lookback", "p_roll_continue_online", "p_fix_online", "online_startup_history",
    "online_min_time", "uptime_carry", "downtime_carry", "process_unit", "process_sink_inertia",
    "process_source_inertia", "process_sink_nonSync", "p_process_sink_inertia_constant",
    "p_process_source_inertia_constant", "process_delayed", "process_delayed__duration", "process_source_delayed",
    "process_source_undelayed", "p_delay_history_input", "p_process_delay_weight", "connection_dc_power_flow", "dc_line_period", "dc_line_out",
    "dc_line_switched", "p_dc_line_most_units", "p_new_line_one_unit", "p_dc_line_big_m", "reserve_free_line", "p_reserve_free_rate",
    "n_1_pair", "n_1_outage", "n_1_outage_arc", "n_1_line_group", "n_1_rows", "n_1_injection_rows", "n_1_unchecked", "n_1_unaffected", "n_1_split", "n_1_injection", "n_1_injection_line", "n_1_split_node", "n_1_transfer", "p_post_outage_rating_ratio",
    "n_1_switched", "n_1_switched_factor", "n_1_switched_pair", "n_1_switched_area", "n_1_switched_injection", "n_1_switched_deployed", "n_1_in_service", "n_1_listed_line", "n_1_listed_outage",
    "p_connection_susceptance", "p_pdt_varCost_source", "p_pdt_varCost_sink", "p_pdt_varCost_process",
    # start-up input draws (STARTUP_FIELDS): their nodes are the unit's region's or shared (_validate_startup_nodes)
    "process_startup_node", "p_startup_energy", "startup_to_balance", "startup_from_commodity",
    "startup_from_co2_priced", "startup_from_co2_capped", "startup_from_co2_capped_cumulative",
)

_BY_ARC: tuple[str, ...] = (
    "process_source_sink", "process_source_sink_eff", "process_source_sink_noEff", "pss_dt", "flow_to_n",
    "flow_from_n", "flow_from_commodity_eff", "flow_from_commodity_noEff", "flow_to_commodity",
    "flow_from_nodeBalance_eff", "flow_from_nodeBalance_noEff", "p_flow_upper", "p_flow_upper_existing",
    "p_arc_max_cap_coef", "p_arc_fixed_flow_share", "p_indirect_input_cap", "process_source_sink_uncapped", "process_input_flows",
    "process_output_flows", "process_profile_upper", "process_profile_lower", "process_profile_fixed",
    "process_profile_priced", "p_process_profile_fee_above", "p_process_profile_fee_above_quantity",
    "p_process_profile_fee_below", "p_process_profile_fee_below_quantity", "process_source_sink_ramp_limit_sink_up",
    "process_source_sink_ramp_limit_sink_down", "process_source_sink_ramp_limit_source_up",
    "process_source_sink_ramp_limit_source_down", "process_source_sink_ramp_cost", "p_ramp_cost_arc",
    "process_source_sink_2way_1var", "p_roll_continue_flow", "p_roll_continue_flow_duration", "p_fix_flow",
    "process_source_sink_delayed", "process_source_sink_undelayed", "process_source_toSink_dc",
    "pssdt_varCost_noEff", "pssdt_varCost_eff_unit_source", "pssdt_varCost_eff_unit_sink",
    "pssdt_varCost_eff_connection", "p_pssdt_varCost",
)

_BY_ENTITY: tuple[str, ...] = (
    "p_all_entity_unitsize", "ed_invest_set", "ed_divest_set", "cohort", "cohort_alive", "ed_invest_commission",
    "edd_invest_commission", "edd_invest_in_construction", "e_construction_lead_time", "p_entity_carried_commission",
    "p_entity_carried_in_construction", "p_entity_retired_carried", "p_entity_max_units", "ed_lifetime_fixed_cost",
    "ed_lifetime_fixed_cost_divest", "ed_entity_annual_discounted", "ed_divest_salvage",
    "cd_divest_built", "cdd_divest_built",
    "cohort_divest_built", "cd_divest_built_cost", "cd_divest_built_fixed", "cd_extend", "cdd_extend",
    "cohort_extend", "cd_extend_cost", "cd_extend_fixed", "ed_entity_annual_discounted_run", "edl_invest_lines_run",
    "edl_divest_lines", "edl_existing_credit_lines", "edl_existing_replacement_lines", "cdl_divest_built_lines",
    "cdl_extend_lines", "p_entity_pre_existing", "p_entity_previously_invested_capacity", "p_entity_invested",
    "p_entity_divested", "p_ed_fixed_cost", "p_entity_all_existing", "group_entity", "storage_internal_entity",
    # investment / retirement limits of the entities (_master_side._ENTITY_LIMIT_FIELDS)
    "ed_invest_period_set", "ed_divest_period_set", "ed_invest_min_period", "ed_divest_min_period",
    "ed_invest_max_period", "ed_divest_max_period", "e_invest_total", "e_divest_total", "e_invest_min_total",
    "e_divest_min_total", "e_invest_max_total", "e_divest_max_total", "ed_invest_cumulative",
    "ed_cumulative_max_capacity", "ed_cumulative_min_capacity",
)

_BY_GROUP: tuple[str, ...] = (
    # CO2 price / cap groups (their capped and priced flows are arc rows below)
    "p_co2_price", "group_co2_max_annual", "p_co2_max_annual", "group_d_co2_capped", "group_co2_max_cumulative",
    "p_co2_max_cumulative", "co2_period_order", "p_co2_cum_realized_tonnes", "p_co2_cum_realized_represented",
    "p_co2_own_realized_represented", "p_co2_cum_rounding_tonnes", "p_co2_cum_rounding_represented",
    "p_co2_plan_quota_annual", "p_co2_plan_above_annual", "p_co2_plan_rounding_annual", "p_co2_plan_quota_cumulative",
    "p_co2_plan_quota_realized", "p_co2_plan_above_cumulative", "p_co2_plan_rounding_cumulative",
    "p_co2_fee_above_max_annual", "p_co2_fee_above_max_annual_quantity",
    "p_co2_fee_above_max_cumulative", "p_co2_fee_above_max_cumulative_quantity",
    # group investment / retirement / cumulative-capacity limits
    "g_invest_total", "g_divest_total", "g_invest_cumulative", "g_invest_period", "g_divest_period",
    "p_group_invest_max_period", "p_group_invest_min_period", "p_group_retire_max_period",
    "p_group_retire_min_period", "p_group_invest_max_total", "p_group_invest_min_total", "p_group_retire_max_total",
    "p_group_retire_min_total", "pd_group_cumulative_max_capacity", "pd_group_cumulative_min_capacity",
    # flow limits of flowGroups and their fees
    "flowgroup_realized", "p_group_max_cumulative_flow", "p_group_min_cumulative_flow", "pd_max_cumulative_flow",
    "pd_min_cumulative_flow", "pdt_max_instant_flow", "pdt_min_instant_flow",
    "p_flowgroup_fee_above_max_cumulative_flow", "p_flowgroup_fee_above_max_cumulative_flow_quantity",
    "p_flowgroup_fee_below_min_cumulative_flow", "p_flowgroup_fee_below_min_cumulative_flow_quantity",
    "p_flowgroup_fee_above_max_instant_flow", "p_flowgroup_fee_above_max_instant_flow_quantity",
    "p_flowgroup_fee_below_min_instant_flow", "p_flowgroup_fee_below_min_instant_flow_quantity",
    "flowgroup_cumulative_fee_groups", "pg_flow_window", "pdt_max_window_flow", "pdt_min_window_flow",
    "groupStochastic",
)

_BY_NODE_GROUP: tuple[str, ...] = (
    # capacity margin, inertia, non-synchronous
    "groupCapacityMargin", "groupInertia", "groupNonSync",
    "pdGroup_capacity_margin", "pdGroup_capacity_margin_relative", "pdGroup_peak_demand",
    "pdGroup_penalty_capacity_margin", "pdtGroup_inertia_limit", "pdGroup_penalty_inertia",
    "pdtGroup_non_synchronous_limit", "pdGroup_penalty_non_synchronous", "pdGroup_penalty_n_1_overload",
    # reserve requirements (the providers are process / node rows below)
    "reserve_upDown_group", "reserve_upDown_group_method_timeseries", "reserve_upDown_group_method_dynamic",
    "reserve_upDown_group_method_n_1", "pdtReserve_upDown_group_reservation", "p_reserve_upDown_group_penalty_reserve",
    "p_reserve_upDown_group_reserve_duration", "p_reserve_upDown_group_increase_reserve_ratio",
    # storage window / holding time groups
    "pg_storage_balance_window", "pg_storage_max_advance_time", "pg_storage_max_delay_time",
)

_BY_CONSTRAINT: tuple[str, ...] = (
    "p_constraint_constant", "cdt_eq", "cdt_le", "cdt_ge", "p_constraint_fee_above",
    "p_constraint_fee_above_quantity", "p_constraint_fee_below", "p_constraint_fee_below_quantity",
    "constraint_period_total", "user_constraint_realized", "constraint_window_total", "pc_constraint_window",
    "pdt_constraint_window_constant",
)

#: The user-constraint coefficients of node terms ``(n, cn)``, process terms ``(p, cn)`` and flow terms
#: ``(p, source, sink, cn)``: the terms :func:`region_constraints` reads.
CONSTRAINT_NODE_TERMS: tuple[str, ...] = (
    "p_node_constraint_invested_capacity_coeff", "p_node_constraint_state_coeff",
    "p_node_constraint_prebuilt_capacity_coeff", "p_node_constraint_capacity_coeff",
    "p_node_constraint_retired_capacity_coeff", "p_node_constraint_in_construction_capacity_coeff",
)
CONSTRAINT_PROCESS_TERMS: tuple[str, ...] = (
    "p_process_constraint_invested_capacity_coeff", "p_process_constraint_prebuilt_capacity_coeff",
    "p_process_constraint_capacity_coeff", "p_process_constraint_retired_capacity_coeff",
    "p_process_constraint_in_construction_capacity_coeff", "p_process_constraint_online_coeff",
)
CONSTRAINT_FLOW_TERMS: tuple[str, ...] = ("flow_constraint_idx", "p_flow_constraint_coef")

#: The membership frames of the groups: ``(field, ((column, kind), …))`` (:func:`region_groups`).
GROUP_MEMBERSHIP: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("group_node", (("n", NODE),)),
    ("group_entity", (("e", ENTITY),)),
    ("group_process_node", (("p", PROCESS), ("n", NODE))),
    ("group_storage_member", (("n", NODE),)),
    ("group_follow_node", (("n", NODE),)),
)

Rule = tuple[tuple[str, str], ...]


def _rules() -> dict[str, Rule]:
    out: dict[str, Rule] = {}

    def add(names, rule: Rule) -> None:
        for name in names:
            assert name not in out, f"{name} has two region rules"
            out[name] = rule

    add(_WHOLE, ())
    add(_BY_NODE, (("n", NODE),))
    add(_BY_PROCESS, (("p", PROCESS),))
    add(_BY_ARC, (("p", ARC),))
    add(_BY_ENTITY, (("e", ENTITY),))
    add(_BY_GROUP, (("g", GROUP),))
    add(_BY_NODE_GROUP, (("g", NODE_GROUP),))
    add(_BY_CONSTRAINT, (("cn", CONSTRAINT),))
    add(CONSTRAINT_NODE_TERMS, (("n", NODE), ("cn", CONSTRAINT)))
    add(CONSTRAINT_PROCESS_TERMS, (("p", PROCESS), ("cn", CONSTRAINT)))
    add(CONSTRAINT_FLOW_TERMS, (("p", ARC), ("cn", CONSTRAINT)))
    # CO2 terms of flows: (p, source, sink, c, g)
    add(("flow_from_co2_priced", "flow_from_co2_priced_noEff", "flow_to_co2_priced", "flow_from_co2_capped",
         "flow_from_co2_capped_noEff", "flow_to_co2_capped", "flow_from_co2_capped_cumulative",
         "flow_from_co2_capped_cumulative_noEff", "flow_to_co2_capped_cumulative"), (("p", ARC), ("g", GROUP)))
    # reserve providers: (p, r, ud, n, …)
    add(("prundt", "process_reserve_upDown_node_active", "process_reserve_upDown_node_increase_reserve_ratio",
         "process_reserve_upDown_node_large_failure_ratio", "p_process_reserve_upDown_node_reliability",
         "p_process_reserve_upDown_node_max_share", "p_process_reserve_upDown_node_large_failure_ratio_value",
         "p_process_reserve_upDown_node_increase_reserve_ratio_value", "p_fix_reserve"),
        (("p", PROCESS), ("n", NODE)))
    add(("group_process_node",), (("p", PROCESS), ("n", NODE)))
    add(("process_group_inside_nonSync",), (("p", PROCESS), ("g", NODE_GROUP)))
    # carried history keyed by the node under its own column name, and window states keyed by node, group or
    # constraint (kind, entity, …)
    add(("holding_history", "node__storage_nested_method"), (("node", NODE),))
    add(("window_start_state", "window_realized"), (("entity", ANY),))
    add(SET_BY_SPLIT, None)  # type: ignore[arg-type]
    return out


#: ``{field: rule}`` for every :class:`FlexData` field; ``None`` for :data:`SET_BY_SPLIT`.
REGION_FIELD_RULES: dict[str, Rule | None] = _rules()


def _frame_of(obj) -> pl.DataFrame | None:
    if isinstance(obj, Param):
        return obj.frame
    return obj if isinstance(obj, pl.DataFrame) else None


def apply_rule(name: str, obj, rule: Rule, keep: dict[str, set[str]], cut_arcs: pl.DataFrame | None):
    """*obj* (a frame or a :class:`Param`) with the rows *rule* keeps (module docstring); ``keep`` maps each kind to
    its keep set, *cut_arcs* holds the ``(p, source, sink)`` the split cuts (``None``: none).  A populated frame
    without a rule column is an error (the rule table and the field disagree)."""
    frame = _frame_of(obj)
    if frame is None or not rule:
        return obj
    for col, kind in rule:
        if col not in frame.columns:
            if frame.height == 0:
                continue
            raise RuntimeError(f"region split: field {name!r} has no column {col!r} for its region rule "
                               f"(columns {frame.columns}); fix its entry in _region_filter._field_rules")
        if kind == ARC:
            if cut_arcs is not None and cut_arcs.height > 0 and {"source", "sink"} <= set(frame.columns):
                # In the frame's key dtypes (a frame with Utf8 keys, or another Enum vocabulary): a cut arc outside
                # the frame's vocabulary has no row there.
                keys = cut_arcs.select(pl.col(c).cast(pl.Utf8).cast(frame.schema[c], strict=False)
                                       for c in ("p", "source", "sink"))
                frame = frame.join(keys, on=["p", "source", "sink"], how="anti")
            kind = PROCESS
        frame = frame.filter(_is_in_keep(col, keep[kind]))
    return Param(obj.dims, frame, name=obj.name) if isinstance(obj, Param) else frame


def _rows(data: FlexData, name: str, rule: Rule, keep: dict[str, set[str]],
          cut_arcs: pl.DataFrame | None) -> pl.DataFrame | None:
    frame = _frame_of(apply_rule(name, getattr(data, name, None), rule, keep, cut_arcs))
    return frame if frame is not None and frame.height > 0 else None


def region_groups(data: FlexData, keep: dict[str, set[str]], *, nodes_only: bool = False) -> set[str]:
    """The groups with a member in the region: a row of a :data:`GROUP_MEMBERSHIP` frame whose entities are kept
    (*nodes_only*: of ``group_node`` / ``group_storage_member``, a member node)."""
    out: set[str] = set()
    for name, rule in GROUP_MEMBERSHIP:
        if nodes_only and name not in ("group_node", "group_storage_member"):
            continue
        frame = _rows(data, name, rule, keep, None)
        if frame is not None:
            out |= {str(g) for g in frame.get_column("g").cast(pl.Utf8).to_list()}
    return out


def region_constraints(data: FlexData, keep: dict[str, set[str]], cut_arcs: pl.DataFrame | None) -> set[str]:
    """The user constraints with a term in the region (a flow of a kept arc, a kept node or process), and those with
    no term of any entity (kept everywhere: such a row fails in every subproblem, as it fails in the whole model)."""
    terms = ([(name, (("p", ARC),)) for name in CONSTRAINT_FLOW_TERMS]
             + [(name, (("n", NODE),)) for name in CONSTRAINT_NODE_TERMS]
             + [(name, (("p", PROCESS),)) for name in CONSTRAINT_PROCESS_TERMS])
    everywhere: set[str] = set()
    for name in _BY_CONSTRAINT:
        frame = _frame_of(getattr(data, name, None))
        if frame is not None and "cn" in frame.columns:
            everywhere |= {str(c) for c in frame.get_column("cn").cast(pl.Utf8).to_list()}
    out: set[str] = set()
    for name, rule in terms:
        frame = _frame_of(getattr(data, name, None))
        if frame is None or "cn" not in frame.columns:
            continue
        everywhere -= {str(c) for c in frame.get_column("cn").cast(pl.Utf8).to_list()}
        kept = _rows(data, name, rule, keep, cut_arcs)
        if kept is not None:
            out |= {str(c) for c in kept.get_column("cn").cast(pl.Utf8).to_list()}
    return out | everywhere


def unruled_fields() -> set[str]:
    """The :class:`FlexData` fields without a region rule (none: pinned by a test)."""
    return {f.name for f in dataclasses.fields(FlexData)} - set(REGION_FIELD_RULES)
