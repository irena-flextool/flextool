"""The row levels of the outputs: the level kinds, :class:`OutputDims` and :data:`OUTPUT_DIMS`, ``level_kind``,
``is_dimension``.

Part of :mod:`flextool.process_outputs._output_meta` (see the package docstring).
"""
from __future__ import annotations

from dataclasses import dataclass

from flextool.process_outputs._output_meta._transforms import (
    DIMENSION_COLUMNS,
)


#: Row levels that place a value in time.  ``solve`` counts as time, ``period`` as its own kind.
TIME_LIKE_LEVELS: tuple[str, ...] = ("period", "time", "solve")
#: Levels whose values are distinct things of one quantity: adding across them gives a total.
ENTITY_LEVELS: frozenset[str] = frozenset(
    {"unit", "node", "connection", "storage", "process", "entity", "sink", "source", "commodity"}
)
#: Levels whose values can share members (a node or a process is in several groups): adding across them can
#: count a member more than once.
OVERLAPPING_LEVELS: frozenset[str] = frozenset({"group", "node_group"})
#: What combining the values of a non-time level means (:meth:`OutputDims.level_kind`):
#:
#: - ``entity``: distinct things of one quantity; every statistic is allowed, the sum is a total;
#: - ``part``: additive parts of one whole (cost categories); the sum is the total, a mean across them is not
#:   a figure anyone means;
#: - ``overlapping``: groups that can share members; a sum may count a member twice, the other statistics hold;
#: - ``quantity``: different quantities (existing / invested / total capacity, up / down reserve); they are
#:   not combined at all.
LEVEL_KINDS: tuple[str, ...] = ("entity", "part", "overlapping", "quantity")


def default_level_kind(level: str) -> str:
    """The kind of *level* in a table that does not declare it: ``time`` / ``period`` for the time levels,
    ``entity`` / ``overlapping`` by name, else ``quantity`` (an undeclared level is never combined)."""
    if level == "period":
        return "period"
    if level in TIME_LIKE_LEVELS:
        return "time"
    if level in ENTITY_LEVELS:
        return "entity"
    if level in OVERLAPPING_LEVELS:
        return "overlapping"
    return "quantity"


@dataclass(frozen=True)
class OutputDims:
    """The layout of one result table: its row index levels and its column levels (below the top
    ``scenario`` level of the parquet), declared per table, not parsed from the table name.

    A membership set (``DIMENSION_TABLE``) has no measure columns: its ``rows`` are the set's columns.
    ``counterpart`` is the same quantity at the other time resolution (a per-step table and its
    per-period table), or ``None``.  ``kinds`` declares, as ``(level, kind)`` pairs, the kind
    (:data:`LEVEL_KINDS`) of each level that is neither a time level nor in :data:`ENTITY_LEVELS` /
    :data:`OVERLAPPING_LEVELS`.
    """

    rows: tuple[str, ...]
    columns: tuple[str, ...] = ()
    counterpart: str | None = None
    kinds: tuple[tuple[str, str], ...] = ()

    def level_kind(self, level: str) -> str:
        """``time``, ``period``, or one of :data:`LEVEL_KINDS`: what combining over *level* means."""
        if level not in TIME_LIKE_LEVELS:
            for name, kind in self.kinds:
                if name == level:
                    return kind
        return default_level_kind(level)

    @property
    def has_time(self) -> bool:
        return "time" in self.rows

    @property
    def has_period(self) -> bool:
        return "period" in self.rows


_DT = ("period", "time")
_D = ("period",)
_CATEGORY_PART = (("category", "part"),)
_PARAMETER_QUANTITY = (("parameter", "quantity"),)
_COHORT_PARTS = ("cohort", "kind", "period_online", "period_end_of_life")
_COHORT_KINDS = tuple((level, "part") for level in _COHORT_PARTS)
_PARAM_QUANTITY = (("param", "quantity"),)
_RESERVE_QUANTITY = (("reserve", "quantity"), ("updown", "quantity"))
#: A fee table: constraints are entities (their units differ, so a sum is per constraint), side and tier quantities.
_FEE_KINDS = (("constraint", "quantity"), ("side", "quantity"), ("tier", "part"), ("quantity", "quantity"))
#: A flow-group fee table: the flow groups are entities (a sum is per group), the limit, side and tier quantities.
_FLOWGROUP_FEE_KINDS = (("flowGroup", "entity"), ("limit", "quantity"), ("side", "quantity"), ("tier", "part"),
                        ("quantity", "quantity"))
#: A profile fee table: (entity, node, profile) name one profile row, side and tier quantities.
_PROFILE_FEE_KINDS = (("entity", "entity"), ("node", "entity"), ("profile", "quantity"), ("side", "quantity"),
                      ("tier", "part"), ("quantity", "quantity"))
_NODE_CATEGORY = (("category", "quantity"),)              # signed balance terms: their sum is the net (about 0)
_GROUP_FLOW_KINDS = (("type", "quantity"), ("item", "entity"))
_BAND_QUANTITY = (("band", "quantity"),)                 # the ramp lines and the up / down room of each band


OUTPUT_DIMS: dict[str, OutputDims] = {
    "costs_dt_p": OutputDims(_DT, ("category",), "annualized_costs_d_p", _CATEGORY_PART),
    "annualized_costs_d_p": OutputDims(_D, ("category",), "costs_dt_p", _CATEGORY_PART),
    "costs_discounted_d_p": OutputDims(_D, ("category",), kinds=_CATEGORY_PART),
    "costs_discounted_p_": OutputDims(("category",), kinds=_CATEGORY_PART),
    "cost_unit_annualized_d_ec": OutputDims(("period", "unit"), ("category",), kinds=_CATEGORY_PART),
    "cost_connection_annualized_d_ec": OutputDims(("period", "connection"), ("category",), kinds=_CATEGORY_PART),
    "cost_node_annualized_d_ec": OutputDims(("period", "node"), ("category",), kinds=_CATEGORY_PART),
    "cost_storage_annualized_d_ec": OutputDims(("period", "storage"), ("category",), kinds=_CATEGORY_PART),
    "cost_group_annualized_d_ec": OutputDims(("period", "group"), ("category",), kinds=_CATEGORY_PART),
    "cost_unit_discounted_d_ec": OutputDims(("period", "unit"), ("category",), kinds=_CATEGORY_PART),
    "cost_connection_discounted_d_ec": OutputDims(("period", "connection"), ("category",), kinds=_CATEGORY_PART),
    "cost_node_discounted_d_ec": OutputDims(("period", "node"), ("category",), kinds=_CATEGORY_PART),
    "cost_storage_discounted_d_ec": OutputDims(("period", "storage"), ("category",), kinds=_CATEGORY_PART),
    "cost_group_discounted_d_ec": OutputDims(("period", "group"), ("category",), kinds=_CATEGORY_PART),
    "discountFactors_d_p": OutputDims(_D, ("param",), kinds=_PARAM_QUANTITY),
    "entity_annuity_d_p": OutputDims(("solve", "period"), ("entity",)),
    "years_represented__d": OutputDims(_D, ("param",), kinds=_PARAM_QUANTITY),
    "period_share_of_year__d": OutputDims(_D, ("param",), kinds=_PARAM_QUANTITY),
    "unit_outputNode_dt_ee": OutputDims(_DT, ("unit", "node"), "unit_outputNode_d_ee"),
    "unit_outputNode_d_ee": OutputDims(_D, ("unit", "node"), "unit_outputNode_dt_ee"),
    "unit_inputNode_dt_ee": OutputDims(_DT, ("unit", "node"), "unit_inputNode_d_ee"),
    "unit_inputNode_d_ee": OutputDims(_D, ("unit", "node"), "unit_inputNode_dt_ee"),
    "unit_outputs_cf_d_ee": OutputDims(_D, ("unit", "sink")),
    "unit_inputs_cf_d_ee": OutputDims(_D, ("unit", "source")),
    "connection_dt_eee": OutputDims(_DT, ("process",), "connection_d_eee"),
    "connection_d_eee": OutputDims(_D, ("process",), "connection_dt_eee"),
    "connection_leftward_dt_eee": OutputDims(_DT, ("process", "node"), "connection_leftward_d_eee"),
    "connection_leftward_d_eee": OutputDims(_D, ("process", "node"), "connection_leftward_dt_eee"),
    "connection_rightward_dt_eee": OutputDims(_DT, ("process", "node"), "connection_rightward_d_eee"),
    "connection_rightward_d_eee": OutputDims(_D, ("process", "node"), "connection_rightward_dt_eee"),
    "connection_losses_dt_eee": OutputDims(_DT, ("process",), "connection_losses_d_eee"),
    "connection_losses_d_eee": OutputDims(_D, ("process",), "connection_losses_dt_eee"),
    "connection_cf_d_e": OutputDims(_D, ("connection",)),
    "CO2__": OutputDims(("param_CO2",), ("scope",), kinds=(("param_CO2", "quantity"), ("scope", "quantity"))),
    "CO2_d": OutputDims(_D, ("scope",), kinds=(("scope", "quantity"),)),
    "CO2_d_g": OutputDims(_D, ("group",)),
    "process_co2_d_eee": OutputDims(_D, ("type", "process", "commodity", "node"), kinds=(("type", "entity"),)),
    "node_dt_ep": OutputDims(_DT, ("node", "category"), "node_d_ep", _NODE_CATEGORY),
    "node_ramp_envelope_dt_ep": OutputDims(_DT, ("node", "band"), kinds=_BAND_QUANTITY),
    "nodeGroup_ramp_envelope_dt_gp": OutputDims(_DT, ("group", "band"), kinds=_BAND_QUANTITY),
    "timestep_hours_dt": OutputDims(_DT, ("param",), kinds=_PARAM_QUANTITY),
    "transition_hours_dt": OutputDims(_DT, ("param",), kinds=_PARAM_QUANTITY),
    "node_d_ep": OutputDims(_D, ("node", "category"), "node_dt_ep", _NODE_CATEGORY),
    "storage_state_dt_e": OutputDims(_DT, ("storage",)),
    "storage_state_rp_dt_e": OutputDims(_DT, ("storage",)),
    # ``solve`` is the solve that met the plan: two rolls can plan the same step (mostly look-ahead steps).
    "storage_plan_dt_ep": OutputDims(("solve", "period", "time"), ("storage", "parameter"), kinds=_PARAMETER_QUANTITY),
    "storage_flow_dt_ep": OutputDims(_DT, ("storage", "parameter"), "storage_flow_d_ep", _PARAMETER_QUANTITY),
    "storage_flow_d_ep": OutputDims(_D, ("storage", "parameter"), "storage_flow_dt_ep", _PARAMETER_QUANTITY),
    "storage_node_flow_dt_ee": OutputDims(_DT, ("storage", "node"), "storage_node_flow_d_eep"),
    "storage_node_flow_d_eep": OutputDims(_D, ("storage", "node", "parameter"), "storage_node_flow_dt_ee",
                                          _PARAMETER_QUANTITY),
    "storage_slack_up_dt_e": OutputDims(_DT, ("storage",), "storage_slack_up_d_e"),
    "storage_slack_down_dt_e": OutputDims(_DT, ("storage",), "storage_slack_down_d_e"),
    "storage_slack_up_d_e": OutputDims(_D, ("storage",), "storage_slack_up_dt_e"),
    "storage_slack_down_d_e": OutputDims(_D, ("storage",), "storage_slack_down_dt_e"),
    "storage_usage_dt_e": OutputDims(_DT, ("storage",)),
    "node_inflow__dt": OutputDims(_DT, ("node",)),
    "node_prices_dt_e": OutputDims(("solve", "period", "time"), ("node",)),
    # Market stages (out_market): ``solve`` is the stage (the realization stage for the imbalance).
    "market_online_dt_e": OutputDims(("solve", "period", "time"), ("process",)),
    "market_flow_dt_eee": OutputDims(("solve", "period", "time"), ("process", "source", "sink")),
    "market_reserve_dt_eppe": OutputDims(("solve", "period", "time"), ("process", "reserve", "updown", "node"),
                                         kinds=_RESERVE_QUANTITY),
    "market_prices_dt_e": OutputDims(("solve", "period", "time"), ("node",)),
    "market_imbalance_online_dt_e": OutputDims(("solve", "period", "time"), ("process",)),
    "market_imbalance_flow_dt_eee": OutputDims(("solve", "period", "time"), ("process", "source", "sink")),
    "market_imbalance_reserve_dt_eppe": OutputDims(("solve", "period", "time"),
                                                   ("process", "reserve", "updown", "node"), kinds=_RESERVE_QUANTITY),
    "node_prices_d_e": OutputDims(("solve", "period"), ("node",)),
    "node_slack_up_dt_e": OutputDims(_DT, ("node",), "node_slack_up_d_e"),
    "node_slack_down_dt_e": OutputDims(_DT, ("node",), "node_slack_down_d_e"),
    "node_slack_up_d_e": OutputDims(_D, ("node",), "node_slack_up_dt_e"),
    "node_slack_down_d_e": OutputDims(_D, ("node",), "node_slack_down_dt_e"),
    "nodeGroup_flows_dt_g": OutputDims(_DT, ("group",), "nodeGroup_flows_d_g"),
    "nodeGroup_flows_d_g": OutputDims(_D, ("group",), "nodeGroup_flows_dt_g"),
    "nodeGroup_flows_dt_gpe": OutputDims(_DT, ("group", "type", "item"), "nodeGroup_flows_d_gpe",
                                          _GROUP_FLOW_KINDS),
    "nodeGroup_flows_d_gpe": OutputDims(_D, ("group", "type", "item"), "nodeGroup_flows_dt_gpe",
                                         _GROUP_FLOW_KINDS),
    "nodeGroup_gdt_p": OutputDims(("group", "period", "time"), ("parameter",), "nodeGroup_gd_p",
                                   _PARAMETER_QUANTITY),
    "nodeGroup_gd_p": OutputDims(("group", "period"), ("parameter",), "nodeGroup_gdt_p", _PARAMETER_QUANTITY),
    "nodeGroup_g_p": OutputDims(("group",), ("parameter",), kinds=_PARAMETER_QUANTITY),
    "nodeGroup_VRE_share_dt_g": OutputDims(_DT, ("group",), "nodeGroup_VRE_share_d_g"),
    "nodeGroup_VRE_share_d_g": OutputDims(_D, ("group",), "nodeGroup_VRE_share_dt_g"),
    "nodeGroup_VRE_share_g": OutputDims(("horizon",), ("group",), kinds=(("horizon", "quantity"),)),
    "unit_VRE_potential_outputNode_dt_ee": OutputDims(_DT, ("unit", "sink"), "unit_VRE_potential_outputNode_d_ee"),
    "unit_VRE_potential_outputNode_d_ee": OutputDims(_D, ("unit", "sink"), "unit_VRE_potential_outputNode_dt_ee"),
    "unit_curtailment_outputNode_dt_ee": OutputDims(_DT, ("unit", "sink"), "unit_curtailment_outputNode_d_ee"),
    "unit_curtailment_outputNode_d_ee": OutputDims(_D, ("unit", "sink"), "unit_curtailment_outputNode_dt_ee"),
    "unit_curtailment_share_outputNode_dt_ee": OutputDims(_DT, ("unit", "sink"),
                                                          "unit_curtailment_share_outputNode_d_ee"),
    "unit_curtailment_share_outputNode_d_ee": OutputDims(_D, ("unit", "sink"),
                                                         "unit_curtailment_share_outputNode_dt_ee"),
    "unit_ramp_inputs_dt_ee": OutputDims(_DT, ("unit", "source")),
    "unit_ramp_outputs_dt_ee": OutputDims(_DT, ("unit", "sink")),
    "unit_online_dt_e": OutputDims(_DT, ("process",), "unit_online_average_d_e"),
    "unit_online_average_d_e": OutputDims(_D, ("process",), "unit_online_dt_e"),
    "unit_startup_d_e": OutputDims(_D, ("process",)),
    "unit_startup_energy_dt_ee": OutputDims(_DT, ("unit", "node"), "unit_startup_energy_d_ee"),
    "unit_startup_energy_d_ee": OutputDims(_D, ("unit", "node"), "unit_startup_energy_dt_ee"),
    "connection_online_dt_e": OutputDims(_DT, ("process",), "connection_online_average_d_e"),
    "connection_online_average_d_e": OutputDims(_D, ("process",), "connection_online_dt_e"),
    "connection_startup_d_e": OutputDims(_D, ("process",)),
    "unit_capacity_ed_p": OutputDims(("unit", "period"), ("parameter",), kinds=_PARAMETER_QUANTITY),
    "connection_capacity_ed_p": OutputDims(("connection", "period"), ("parameter",), kinds=_PARAMETER_QUANTITY),
    "storage_capacity_ed_p": OutputDims(("storage", "period"), ("parameter",), kinds=_PARAMETER_QUANTITY),
    "storage_flow_capacity_ed_p": OutputDims(("storage", "period"), ("parameter",), kinds=_PARAMETER_QUANTITY),
    **{f"{c}_cohort_capacity_ed_p": OutputDims((c, *_COHORT_PARTS, "period"), ("parameter",),
                                               kinds=_COHORT_KINDS + _PARAMETER_QUANTITY)
       for c in ("unit", "connection", "storage")},
    **{f"{c}_retirement_ed_p": OutputDims((c, "period"), ("cause",), kinds=(("cause", "part"),))
       for c in ("unit", "connection", "storage")},
    "dual_invest_effective_unit_d_e": OutputDims(_D, ("entity",)),
    "dual_invest_effective_connection_d_e": OutputDims(_D, ("entity",)),
    "dual_invest_effective_storage_d_e": OutputDims(_D, ("storage",)),
    "co2_price_annual_d_g": OutputDims(_D, ("group",)),
    "co2_price_cumulative_d_g": OutputDims(_D, ("group",)),
    "reserve_prices_dt_ppg": OutputDims(("solve", "period", "time"), ("reserve", "updown", "node_group"),
                                         kinds=_RESERVE_QUANTITY),
    "process_reserve_upDown_node_dt_eppe": OutputDims(_DT, ("process", "reserve", "updown", "node"),
                                                      "process_reserve_average_d_eppe", _RESERVE_QUANTITY),
    "process_reserve_average_d_eppe": OutputDims(_D, ("process", "reserve", "updown", "node"),
                                                 "process_reserve_upDown_node_dt_eppe", _RESERVE_QUANTITY),
    "nodeGroup_inertia_dt_g": OutputDims(_DT, ("group",)),
    "nodeGroup_unit_node_inertia_dt_gee": OutputDims(_DT, ("group", "process", "node")),
    "nodeGroup_inertia_largest_flow_dt_g": OutputDims(_DT, ("group",)),
    "nodeGroup_slack_capacity_margin_d_g": OutputDims(_D, ("group",)),
    "group_co2_plan_dt_gp": OutputDims(("solve", "period", "time"), ("group", "parameter"), kinds=_PARAMETER_QUANTITY),
    "nodeGroup_capacity_margin_d_g": OutputDims(("solve", "period", "group", "binding_time"), ("parameter",),
                                                kinds=(*_PARAMETER_QUANTITY, ("binding_time", "quantity"))),
    "nodeGroup_capacity_margin_entity_d_g": OutputDims(("solve", "period", "group", "binding_time"),
                                                       ("class", "entity"),
                                                       kinds=(("binding_time", "quantity"), ("class", "part"))),
    "nodeGroup_slack_inertia_dt_g": OutputDims(_DT, ("group",), "nodeGroup_slack_inertia_d_g"),
    "nodeGroup_slack_inertia_d_g": OutputDims(_D, ("group",), "nodeGroup_slack_inertia_dt_g"),
    "nodeGroup_slack_nonsync_dt_g": OutputDims(_DT, ("group",), "nodeGroup_slack_nonsync_d_g"),
    "nodeGroup_slack_nonsync_d_g": OutputDims(_D, ("group",), "nodeGroup_slack_nonsync_dt_g"),
    "nodeGroup_slack_reserve_dt_eeg": OutputDims(_DT, ("reserve", "updown", "node_group"),
                                                 "nodeGroup_slack_reserve_d_eeg", _RESERVE_QUANTITY),
    "nodeGroup_reserve_dt_eegp": OutputDims(_DT, ("reserve", "updown", "node_group", "quantity"),
                                            "nodeGroup_reserve_d_eegp",
                                            (*_RESERVE_QUANTITY, ("quantity", "quantity"))),
    "nodeGroup_reserve_d_eegp": OutputDims(_D, ("reserve", "updown", "node_group", "quantity"),
                                           "nodeGroup_reserve_dt_eegp",
                                           (*_RESERVE_QUANTITY, ("quantity", "quantity"))),
    "constraint_fee_dt_cstp": OutputDims(_DT, ("constraint", "side", "tier", "quantity"), "constraint_fee_d_cstp",
                                         _FEE_KINDS),
    "constraint_fee_d_cstp": OutputDims(_D, ("constraint", "side", "tier", "quantity"), "constraint_fee_dt_cstp",
                                        _FEE_KINDS),
    "flowGroup_fee_dt_glstp": OutputDims(_DT, ("flowGroup", "limit", "side", "tier", "quantity"),
                                         "flowGroup_fee_d_glstp", _FLOWGROUP_FEE_KINDS),
    "flowGroup_fee_d_glstp": OutputDims(_D, ("flowGroup", "limit", "side", "tier", "quantity"),
                                        "flowGroup_fee_dt_glstp", _FLOWGROUP_FEE_KINDS),
    "group_fee_d_glstp": OutputDims(_D, ("group", "limit", "side", "tier", "quantity"), None,
                                    (("group", "quantity"), ("limit", "quantity"), ("side", "quantity"),
                                     ("tier", "part"), ("quantity", "quantity"))),
    "profile_fee_dt_eefstp": OutputDims(_DT, ("entity", "node", "profile", "side", "tier", "quantity"),
                                        "profile_fee_d_eefstp", _PROFILE_FEE_KINDS),
    "profile_fee_d_eefstp": OutputDims(_D, ("entity", "node", "profile", "side", "tier", "quantity"),
                                       "profile_fee_dt_eefstp", _PROFILE_FEE_KINDS),
    "nodeGroup_reserve_provider_dt_eegee": OutputDims(_DT, ("reserve", "updown", "node_group", "process", "node"),
                                                      None,
                                                      (*_RESERVE_QUANTITY, ("process", "part"), ("node", "part"))),
    "nodeGroup_slack_reserve_d_eeg": OutputDims(_D, ("reserve", "updown", "node_group"),
                                                "nodeGroup_slack_reserve_dt_eeg", _RESERVE_QUANTITY),
    "flowGroup_gd_p": OutputDims(("group", "period"), ("parameter",), "flowGroup_gd_t", _PARAMETER_QUANTITY),
    "flowGroup_gd_t": OutputDims(("group", "period", "time"), ("parameter",), "flowGroup_gd_p", _PARAMETER_QUANTITY),
    "dc_angle_dt_e": OutputDims(_DT, ("node",)),
    "dc_angle_diff_dt_e": OutputDims(_DT, ("connection",)),
    "n_1_loading_dt_e": OutputDims(_DT, ("connection", "parameter"), "n_1_loading_d_e", _PARAMETER_QUANTITY),
    "n_1_loading_d_e": OutputDims(_D, ("connection", "parameter"), "n_1_loading_dt_e", _PARAMETER_QUANTITY),
    "n_1_worst_outage_dt_e": OutputDims(_DT, ("connection", "parameter"), "n_1_worst_outage_d_e", _PARAMETER_QUANTITY),
    "n_1_worst_outage_d_e": OutputDims(_D, ("connection", "parameter"), "n_1_worst_outage_dt_e", _PARAMETER_QUANTITY),
    # One outage happens at a time: the losses of two are never added up.
    "n_1_lost_dt_e": OutputDims(_DT, ("outage",), "n_1_lost_d_e", (("outage", "quantity"),)),
    "n_1_lost_d_e": OutputDims(_D, ("outage",), "n_1_lost_dt_e", (("outage", "quantity"),)),
    "group_node": OutputDims(("group", "node")),
    "group_process": OutputDims(("group", "process")),
    "group_process_node": OutputDims(("group", "process", "node")),
    "timeline_breaks": OutputDims(_DT),
    "nodeGroupDispatch": OutputDims(("group",)),
    "nodeGroupIndicators": OutputDims(("group",)),
    "flowGroupIndicators": OutputDims(("group",)),
    "connection_dc_power_flow": OutputDims(("connection",)),
    "node_dc_power_flow": OutputDims(("node",)),
}


def level_kind(stem: str, level: str) -> str:
    """What combining over *level* of the result table *stem* means (:meth:`OutputDims.level_kind`); a table
    that is not declared falls back to :func:`default_level_kind`."""
    dims = OUTPUT_DIMS.get(stem)
    return dims.level_kind(level) if dims is not None else default_level_kind(level)


def is_dimension(column: str) -> bool:
    """True if ``column`` is an index/key dimension rather than a measure."""
    return column in DIMENSION_COLUMNS
