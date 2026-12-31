"""What a comparison and the dispatch plots read of the compared scenarios.

TimeSeriesResults — the result tables, each with the scenarios side by side (the first column level).
DispatchMappings — the sets that say what a dispatch plot stacks (the scenario is a column).
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field, fields

import polars as pl

from flextool.result_table import ResultTable


# Parquet filenames that are dispatch mapping / structural files loaded separately
# by dispatch_mappings.py.  These are NOT time-series results and should be excluded
# from the TimeSeriesResults.from_dict() unknown-key warning.
_DISPATCH_MAPPING_FILENAMES: frozenset[str] = frozenset({
    # Loaded by dispatch_mappings.load_dispatch_mappings():
    'group_node',
    'group_process_node',
    'nodeGroupIndicators',   # → dispatch_groups (dispatch scoping for indicator groups)
    'flowGroupIndicators',
    'nodeGroupDispatch__processGroup_Unit_to_group',
    'nodeGroupDispatch__processGroup_Group_to_unit',
    'nodeGroupDispatch__processGroup_Connection',
    'nodeGroupDispatch__processGroup__process__unit__to_node',
    'nodeGroupDispatch__processGroup__process__node__to_unit',
    'nodeGroupDispatch__processGroup__process__connection__to_node',
    'nodeGroupDispatch__processGroup__process__node__to_connection',
    'nodeGroupDispatch__process__unit__to_node_Not_in_aggregate',
    'nodeGroupDispatch__process__node__to_unit_Not_in_aggregate',
    'nodeGroupDispatch__process__connection__to_node_Not_in_aggregate',
    'nodeGroupDispatch__process__node__to_connection_Not_in_aggregate',
    'nodeGroupDispatch__connection_Not_in_aggregate',
    'nodeGroupDispatch__process_fully_inside',
    # Other structural/metadata files (not time-series):
    'group_process',
    'nodeGroupDispatch',
    # DC power flow structural sets:
    'node_dc_power_flow',
    'connection_dc_power_flow',
})


#: Tables of a result folder that the comparison leaves out on purpose: neither a result nor a mapping.  Every other table that
#: ``write_outputs`` writes has a field in :class:`TimeSeriesResults` (tests/test_comparison_results_registry.py).
TABLES_LEFT_OUT: frozenset[str] = frozenset({'timeline_breaks'})


#: The tables that the dispatch and ramp plots read: the only ones that are read for a dispatch plot in the window, and kept in a
#: comparison without a workbook while it draws.
DISPATCH_TABLES: frozenset[str] = frozenset({
    'unit_outputNode_dt_ee', 'unit_inputNode_dt_ee', 'unit_curtailment_outputNode_dt_ee', 'connection_leftward_dt_eee',
    'connection_rightward_dt_eee', 'connection_losses_dt_eee', 'storage_node_flow_dt_ee', 'storage_state_dt_e', 'node_inflow__dt',
    'node_slack_up_dt_e', 'node_slack_down_dt_e', 'node_d_ep', 'node_ramp_envelope_dt_ep', 'nodeGroup_ramp_envelope_dt_gp',
    'timestep_hours_dt', 'transition_hours_dt',
})


@dataclass
class TimeSeriesResults:
    """The compared result tables (``flextool.result_table``), the scenario as the first column level.

    To add a new FlexTool output variable:
      1. Add a field below with type ``ResultTable | None = None``
      2. The field name must exactly match the parquet filename (without .parquet)
      3. from_dict() will populate it automatically.  A table without a field is in no comparison parquet, plot or
         workbook (from_dict only prints a warning), so tests/test_comparison_results_registry.py fails for it
    """

    # --- Unit outputs ---
    unit_outputNode_dt_ee: ResultTable | None = None
    unit_outputNode_d_ee: ResultTable | None = None
    unit_inputNode_dt_ee: ResultTable | None = None
    unit_inputNode_d_ee: ResultTable | None = None
    unit_outputs_cf_d_ee: ResultTable | None = None
    unit_inputs_cf_d_ee: ResultTable | None = None
    unit_curtailment_outputNode_dt_ee: ResultTable | None = None
    unit_curtailment_outputNode_d_ee: ResultTable | None = None
    unit_curtailment_share_outputNode_dt_ee: ResultTable | None = None
    unit_curtailment_share_outputNode_d_ee: ResultTable | None = None
    unit_VRE_potential_outputNode_dt_ee: ResultTable | None = None
    unit_VRE_potential_outputNode_d_ee: ResultTable | None = None
    unit_ramp_outputs_dt_ee: ResultTable | None = None
    unit_ramp_inputs_dt_ee: ResultTable | None = None
    unit_online_dt_e: ResultTable | None = None
    unit_online_average_d_e: ResultTable | None = None
    unit_startup_d_e: ResultTable | None = None
    unit_startup_energy_dt_ee: ResultTable | None = None
    unit_startup_energy_d_ee: ResultTable | None = None
    unit_capacity_ed_p: ResultTable | None = None
    unit_cohort_capacity_ed_p: ResultTable | None = None
    unit_retirement_ed_p: ResultTable | None = None

    # --- Connection outputs ---
    connection_online_dt_e: ResultTable | None = None
    connection_online_average_d_e: ResultTable | None = None
    connection_startup_d_e: ResultTable | None = None
    connection_leftward_dt_eee: ResultTable | None = None
    connection_leftward_d_eee: ResultTable | None = None
    connection_rightward_dt_eee: ResultTable | None = None
    connection_rightward_d_eee: ResultTable | None = None
    connection_losses_dt_eee: ResultTable | None = None
    connection_losses_d_eee: ResultTable | None = None
    connection_dt_eee: ResultTable | None = None
    connection_d_eee: ResultTable | None = None
    connection_cf_d_e: ResultTable | None = None
    connection_capacity_ed_p: ResultTable | None = None
    connection_cohort_capacity_ed_p: ResultTable | None = None
    connection_retirement_ed_p: ResultTable | None = None

    # --- Node outputs ---
    node_d_ep: ResultTable | None = None
    node_dt_ep: ResultTable | None = None
    node_ramp_envelope_dt_ep: ResultTable | None = None
    timestep_hours_dt: ResultTable | None = None
    transition_hours_dt: ResultTable | None = None
    node_inflow__dt: ResultTable | None = None
    node_prices_dt_e: ResultTable | None = None
    node_prices_d_e: ResultTable | None = None
    node_slack_up_dt_e: ResultTable | None = None
    node_slack_up_d_e: ResultTable | None = None
    node_slack_down_dt_e: ResultTable | None = None
    node_slack_down_d_e: ResultTable | None = None
    storage_state_dt_e: ResultTable | None = None
    storage_state_rp_dt_e: ResultTable | None = None
    storage_plan_dt_ep: ResultTable | None = None
    storage_usage_dt_e: ResultTable | None = None
    storage_capacity_ed_p: ResultTable | None = None
    storage_cohort_capacity_ed_p: ResultTable | None = None
    storage_retirement_ed_p: ResultTable | None = None
    storage_flow_dt_ep: ResultTable | None = None
    storage_flow_d_ep: ResultTable | None = None
    storage_node_flow_dt_ee: ResultTable | None = None
    storage_node_flow_d_eep: ResultTable | None = None
    storage_flow_capacity_ed_p: ResultTable | None = None
    storage_slack_up_dt_e: ResultTable | None = None
    storage_slack_down_dt_e: ResultTable | None = None
    storage_slack_up_d_e: ResultTable | None = None
    storage_slack_down_d_e: ResultTable | None = None

    # --- NodeGroup outputs ---
    nodeGroup_flows_d_gpe: ResultTable | None = None
    nodeGroup_flows_dt_gpe: ResultTable | None = None
    nodeGroup_ramp_envelope_dt_gp: ResultTable | None = None
    nodeGroup_flows_d_g: ResultTable | None = None
    nodeGroup_flows_dt_g: ResultTable | None = None
    nodeGroup_gd_p: ResultTable | None = None
    nodeGroup_gdt_p: ResultTable | None = None
    nodeGroup_g_p: ResultTable | None = None            # horizon totals (energy ratios)
    nodeGroup_VRE_share_d_g: ResultTable | None = None
    nodeGroup_VRE_share_dt_g: ResultTable | None = None
    nodeGroup_VRE_share_g: ResultTable | None = None    # horizon total (energy ratio)
    nodeGroup_inertia_dt_g: ResultTable | None = None
    nodeGroup_inertia_largest_flow_dt_g: ResultTable | None = None
    nodeGroup_unit_node_inertia_dt_gee: ResultTable | None = None
    nodeGroup_slack_capacity_margin_d_g: ResultTable | None = None
    nodeGroup_capacity_margin_d_g: ResultTable | None = None
    nodeGroup_capacity_margin_entity_d_g: ResultTable | None = None
    nodeGroup_slack_inertia_d_g: ResultTable | None = None
    nodeGroup_slack_inertia_dt_g: ResultTable | None = None
    nodeGroup_slack_nonsync_d_g: ResultTable | None = None
    nodeGroup_slack_nonsync_dt_g: ResultTable | None = None
    nodeGroup_slack_reserve_d_eeg: ResultTable | None = None
    nodeGroup_slack_reserve_dt_eeg: ResultTable | None = None
    nodeGroup_reserve_dt_eegp: ResultTable | None = None
    nodeGroup_reserve_d_eegp: ResultTable | None = None
    constraint_fee_dt_cstp: ResultTable | None = None
    constraint_fee_d_cstp: ResultTable | None = None
    flowGroup_fee_dt_glstp: ResultTable | None = None
    flowGroup_fee_d_glstp: ResultTable | None = None
    group_fee_d_glstp: ResultTable | None = None
    profile_fee_dt_eefstp: ResultTable | None = None
    profile_fee_d_eefstp: ResultTable | None = None
    nodeGroup_reserve_provider_dt_eegee: ResultTable | None = None

    # --- Costs ---
    costs_dt_p: ResultTable | None = None
    costs_discounted_d_p: ResultTable | None = None
    costs_discounted_p_: ResultTable | None = None
    annualized_costs_d_p: ResultTable | None = None
    discountFactors_d_p: ResultTable | None = None      # debug runs only
    entity_annuity_d_p: ResultTable | None = None       # debug runs only

    # --- Per-entity cost break-down (unit/connection/node/storage/group, period level) ---
    cost_unit_annualized_d_ec: ResultTable | None = None
    cost_connection_annualized_d_ec: ResultTable | None = None
    cost_node_annualized_d_ec: ResultTable | None = None
    cost_storage_annualized_d_ec: ResultTable | None = None
    cost_group_annualized_d_ec: ResultTable | None = None
    cost_unit_discounted_d_ec: ResultTable | None = None
    cost_connection_discounted_d_ec: ResultTable | None = None
    cost_node_discounted_d_ec: ResultTable | None = None
    cost_storage_discounted_d_ec: ResultTable | None = None
    cost_group_discounted_d_ec: ResultTable | None = None

    # --- CO2 and process outputs ---
    CO2__: ResultTable | None = None
    CO2_d: ResultTable | None = None
    CO2_d_g: ResultTable | None = None
    group_co2_plan_dt_gp: ResultTable | None = None
    market_online_dt_e: ResultTable | None = None
    market_flow_dt_eee: ResultTable | None = None
    market_reserve_dt_eppe: ResultTable | None = None
    market_prices_dt_e: ResultTable | None = None
    market_imbalance_online_dt_e: ResultTable | None = None
    market_imbalance_flow_dt_eee: ResultTable | None = None
    market_imbalance_reserve_dt_eppe: ResultTable | None = None
    co2_price_annual_d_g: ResultTable | None = None
    co2_price_cumulative_d_g: ResultTable | None = None
    process_co2_d_eee: ResultTable | None = None
    process_reserve_average_d_eppe: ResultTable | None = None
    process_reserve_upDown_node_dt_eppe: ResultTable | None = None

    # --- DC power flow ---
    dc_angle_dt_e: ResultTable | None = None
    dc_angle_diff_dt_e: ResultTable | None = None
    n_1_loading_dt_e: ResultTable | None = None
    n_1_loading_d_e: ResultTable | None = None
    n_1_worst_outage_dt_e: ResultTable | None = None
    n_1_worst_outage_d_e: ResultTable | None = None
    n_1_lost_dt_e: ResultTable | None = None
    n_1_lost_d_e: ResultTable | None = None

    # --- Other ---
    reserve_prices_dt_ppg: ResultTable | None = None
    years_represented__d: ResultTable | None = None
    period_share_of_year__d: ResultTable | None = None
    dual_invest_effective_storage_d_e: ResultTable | None = None
    dual_invest_effective_unit_d_e: ResultTable | None = None
    dual_invest_effective_connection_d_e: ResultTable | None = None

    # --- Flow groups (v58) ---
    flowGroup_gd_p: ResultTable | None = None
    flowGroup_gd_t: ResultTable | None = None

    # --- Not a result: each scenario's own rows of each compared table ---
    # {variable: {scenario: the rows of that scenario's file, in file order}}.
    # A compared table has the rows of all its scenarios, in an order that keeps that of each; this says which are the scenario's own.
    scenario_rows: dict[str, dict[str, pl.DataFrame]] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, ResultTable]:
        """All tables that are there, by name."""
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name != 'scenario_rows' and getattr(self, f.name) is not None
        }

    def only(self, names: Collection[str]) -> TimeSeriesResults:
        """These results with the tables *names* only."""
        return TimeSeriesResults(**{name: table for name, table in self.to_dict().items() if name in names},
                                 scenario_rows={name: rows for name, rows in self.scenario_rows.items() if name in names})

    def of_scenario(self, name: str, scenario: str) -> ResultTable | None:
        """The table *name* (one of :data:`DISPATCH_TABLES`) of *scenario* alone: its columns, without the scenario level, on
        its own rows in their order.  ``None`` when the scenario does not have the table."""
        if name not in DISPATCH_TABLES:
            raise KeyError(f"{name!r} is not read for the dispatch plots: add it to data_models.DISPATCH_TABLES")
        table = getattr(self, name)
        if table is None or scenario not in table.columns['scenario']:
            return None
        table = table.where(columns=pl.col('scenario') == scenario).without_first_level()
        own = self.scenario_rows.get(name, {}).get(scenario)
        return table if own is None else table.on_rows(own)

    @classmethod
    def from_dict(
        cls,
        d: dict[str, ResultTable],
        scenario_rows: dict[str, dict[str, pl.DataFrame]] | None = None,
    ) -> TimeSeriesResults:
        """Build from the tables and the ``row_order`` of combine_parquet_files().

        Warns about unknown keys (signals a field needs to be added).
        Dispatch mapping files (loaded separately) are silently excluded.
        """
        known = {f.name for f in fields(cls)} - {'scenario_rows'}
        unknown = set(d.keys()) - known - _DISPATCH_MAPPING_FILENAMES - TABLES_LEFT_OUT
        if unknown:
            print(
                f"Warning: Result variables not registered in TimeSeriesResults "
                f"(add fields to data_models.py): {sorted(unknown)}"
            )
        return cls(
            **{k: v for k, v in d.items() if k in known},
            scenario_rows=dict(scenario_rows or {}),
        )


@dataclass
class DispatchMappings:
    """The sets that say which entities a dispatch plot stacks, of all scenarios: a frame of labels each, a text column per level
    and the column ``scenario``.  ``None``: no scenario has a member.
    """

    dispatch_groups: pl.DataFrame | None = None
    group_node: pl.DataFrame | None = None
    group_process_node: pl.DataFrame | None = None
    processGroup_Unit_to_group: pl.DataFrame | None = None
    processGroup_Group_to_unit: pl.DataFrame | None = None
    processGroup_Connection: pl.DataFrame | None = None
    processGroup_unit_to_node_members: pl.DataFrame | None = None
    processGroup_node_to_unit_members: pl.DataFrame | None = None
    processGroup_connection_to_node_members: pl.DataFrame | None = None
    processGroup_node_to_connection_members: pl.DataFrame | None = None
    not_in_aggregate_unit_to_node: pl.DataFrame | None = None
    not_in_aggregate_node_to_unit: pl.DataFrame | None = None
    not_in_aggregate_connection_to_node: pl.DataFrame | None = None
    not_in_aggregate_node_to_connection: pl.DataFrame | None = None
    not_in_aggregate_connection: pl.DataFrame | None = None
    process_fully_inside: pl.DataFrame | None = None

    def get_for_scenario(self, field_name: str, scenario: str) -> pl.DataFrame | None:
        """The members of the set *field_name* in *scenario*, without the column ``scenario``; ``None`` when it has none."""
        members = getattr(self, field_name)
        if members is None:
            return None
        members = members.filter(pl.col('scenario') == scenario).drop('scenario')
        return members if members.height else None
