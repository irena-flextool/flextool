"""One sentence per result table: what it holds (``OUTPUT_DESCRIPTION``, re-exported by ``_output_meta``).

Table names are the parquet stems (``output_parquet/<scenario>/<stem>.parquet``); every key of
``_output_meta.OUTPUT_TRANSFORM`` and of the results-database spec (``write_spinedb.SPINEDB_OUTPUT_SPEC``) has one.
"""
from __future__ import annotations

OUTPUT_DESCRIPTION: dict[str, str] = {
    # Costs
    "costs_dt_p": "Operational and penalty costs incurred in each time step by cost category, in currency (not "
                  "millions), with the step duration and timestep weight applied and not scaled to a year.",
    "annualized_costs_d_p": "Total cost of each period by cost category, scaled to a full year of operation: the "
                            "investment-type categories (investment, replacement, retirement, salvage …) are their "
                            "discounted event divided by the period's investment discount factor.",
    "costs_discounted_d_p": "Cost of each period by cost category, discounted and multiplied by the years the "
                            "period represents (the net present value the objective counts); the investment-type "
                            "categories in the period the event happens.",
    "costs_discounted_p_": "Discounted cost by cost category, totalled over all periods of the run.",
    "cost_unit_annualized_d_ec": "Annualized cost of each unit and period by cost category; summed over units, "
                                 "connections, nodes, storages and groups it gives the system annualized costs.",
    "cost_connection_annualized_d_ec": "Annualized cost of each connection and period by cost category.",
    "cost_node_annualized_d_ec": "Annualized cost of each node and period by cost category: its balance slack "
                                 "penalties.",
    "cost_storage_annualized_d_ec": "Annualized cost of each storage and period by cost category: its "
                                    "investment-type cost lines and fixed costs.",
    "cost_group_annualized_d_ec": "Annualized cost of each group and period by cost category: its reserve, "
                                  "inertia, non-synchronous and capacity margin penalties.",
    "cost_unit_discounted_d_ec": "Discounted cost of each unit and period by cost category; summed over units, "
                                 "connections, nodes, storages and groups it gives the system discounted costs.",
    "cost_connection_discounted_d_ec": "Discounted cost of each connection and period by cost category.",
    "cost_node_discounted_d_ec": "Discounted cost of each node and period by cost category (its balance slack "
                                 "penalties).",
    "cost_storage_discounted_d_ec": "Discounted cost of each storage and period by cost category.",
    "cost_group_discounted_d_ec": "Discounted cost of each group and period by cost category (its reserve, "
                                  "inertia, non-synchronous and capacity margin penalties).",
    "discountFactors_d_p": "Operations and investment discount factors of each period (written only in a debug "
                           "run).",
    "entity_annuity_d_p": "Discounted investment cost per MW of the capacity of each unit, connection and storage "
                          "node decided in a period (written only in a debug run).",
    "years_represented__d": "Number of years each period represents.",
    "period_share_of_year__d": "Share of a year that each realised period covers; the per-period tables are "
                               "divided by it to give values per year.",
    # Unit and connection flows
    "unit_outputNode_dt_ee": "Flow from each unit to each of its output nodes in each time step.",
    "unit_outputNode_d_ee": "Flow from each unit to each of its output nodes summed over the period and scaled "
                            "to a full year.",
    "unit_inputNode_dt_ee": "Flow from each input node into each unit in each time step, as a negative value.",
    "unit_inputNode_d_ee": "Flow from each input node into each unit summed over the period and scaled to a full "
                           "year, as a negative value.",
    "unit_outputs_cf_d_ee": "Capacity factor of each unit's output flow in each period: the flow of the period scaled "
                            "to a full year, divided by the unit capacity and 8760 hours.",
    "unit_inputs_cf_d_ee": "Capacity factor of each unit's input flow in each period: the flow of the period scaled "
                           "to a full year, divided by the unit capacity and 8760 hours.",
    "connection_dt_eee": "Net flow through each connection in each time step, positive from the first to the "
                         "second node.",
    "connection_d_eee": "Net flow through each connection summed over the period and scaled to a full year, "
                        "positive from the first to the second node.",
    "connection_leftward_dt_eee": "Net flow of each connection into its first node in each time step.",
    "connection_leftward_d_eee": "Net flow of each connection into its first node summed over the period and "
                                 "scaled to a full year.",
    "connection_rightward_dt_eee": "Net flow of each connection into its second node in each time step.",
    "connection_rightward_d_eee": "Net flow of each connection into its second node summed over the period and "
                                  "scaled to a full year.",
    "connection_losses_dt_eee": "Losses of each connection in each time step: the flow out minus the flow in, "
                                "negative when energy is lost.",
    "connection_losses_d_eee": "Losses of each connection summed over the period and scaled to a full year, "
                               "negative when energy is lost.",
    "connection_cf_d_e": "Capacity factor of each connection in each period: the absolute flow in either "
                         "direction, scaled to a full year, divided by the connection capacity and 8760 hours.",
    # CO2
    "CO2__": "CO2 emissions of the whole model totalled over the years the periods represent (one column per "
             "scenario path when a stochastic run has several).",
    "CO2_d": "Annual CO2 emissions of the whole model, by period (times the years each period represents and "
             "summed over the periods, in Mt, they are CO2__).",
    "CO2_d_g": "Annual CO2 emissions of each group with node members, by period (a fuel counts in the groups of the "
               "node it leaves).",
    "market_online_dt_e": "Units online each stage of a market design fixed for the later stages, on the time steps "
                          "of the design solve (a step held by several rolls of a stage: the latest roll's).",
    "market_flow_dt_eee": "Flows each stage of a market design fixed for the later stages (MW; the arcs into a "
                          "node, a unit without an output: its inputs), on the time steps of the design solve.",
    "market_reserve_dt_eppe": "Reserve awards each stage of a market design fixed for the later stages, on the time "
                              "steps of the design solve.",
    "market_prices_dt_e": "Node prices of each stage of a market design over its delivery windows (the shadow price "
                          "of the stage's node balance; a later stage's price is a re-dispatch cost, not an "
                          "imbalance price; empty for a stage without prices: integer variables with a commercial solver, or a failed second solve).",
    "market_imbalance_online_dt_e": "Units online the realization of a market design ran minus the last units online "
                                    "a stage fixed, at each realized time step.",
    "market_imbalance_flow_dt_eee": "Flows the realization of a market design ran minus the last flows a stage fixed "
                                    "(MW), at each realized time step.",
    "market_imbalance_reserve_dt_eppe": "Reserve the realization of a market design held minus the last award a stage "
                                        "fixed, at each realized time step.",
    "group_co2_plan_dt_gp": "The CO2 plan of an upper solve and the limits of the rolls that follow it (co2_max_nested_method "
                            "cap_from_upper_level), per solve: planned (the upper solve's cumulative CO2 of the "
                            "period at the end of each step), realised (the cumulative realised CO2 of the period), "
                            "limit (what a roll may have emitted in the period by its horizon end) and limit_cumulative "
                            "(the same for co2_max_cumulative, in tonnes times years_represented / period_share).",
    "process_co2_d_eee": "Annual CO2 emissions of each unit and connection flow by commodity and node, by "
                         "period (negative for a removal).",
    # Nodes and node groups
    "node_dt_ep": "Energy balance of each node in each time step by category: flows from and to units and "
                  "connections, self-discharge, loss of load, excess load and inflow.",
    "node_d_ep": "Energy balance of each node by category, summed over the period and scaled to a full year.",
    "node_ramp_envelope_dt_ep": "Ramp envelope of each node for the transition from each time step to the next "
                                "realized one: the net-load and demand changes toward the next step and the room "
                                "of the units, storages, VRE and connections to move the node's supply up and "
                                "down (down bands negative, empty rows without a single next step).",
    "nodeGroup_ramp_envelope_dt_gp": "Ramp envelope of each dispatch node group: the node bands summed over the "
                                     "group's non-storage members, with the processes inside the group left out.",
    "timestep_hours_dt": "Hours a year each realized time step stands for (the step duration times the timestep "
                         "weight divided by the period's share of a year), the weight of the ramp histogram.",
    "transition_hours_dt": "Length of the transition from each realized time step to the next realized step (the "
                           "mean of the two step durations), the divisor of the ramp histogram's rate; empty "
                           "where the ramp envelope row is empty.",
    "storage_state_dt_e": "Stored energy of each storage at each time step.",
    "storage_plan_dt_ep": "What the plan of an upper solve set for each storage at the horizon ends and period ends "
                          "of each solve it contains (the target, the floor of follow_quantity, the level reached, "
                          "the shortfall below the target and the part above the solve's capacity), at those steps "
                          "only, most of them look-ahead steps of a roll (a row per solve: two rolls can plan the same step).",
    "storage_state_rp_dt_e": "Stored energy of each *_blended_weights storage of a solve on representative periods "
                             "on the timeline steps of its base periods: the base period's level plus the weighted "
                             "deviation of its representative blocks (storage_state_dt_e holds each block's own "
                             "level, from a start the solve chooses for the block).",
    "storage_flow_dt_ep": "Flows of each built-in storage in each time step: the charge into the storage, the "
                          "discharge into its node, what the losses take on each way (the draw less the flow) and "
                          "the self discharge.",
    "storage_flow_d_ep": "Flows of each built-in storage summed over the period and scaled to a full year: charge, "
                         "discharge, the losses each way and the self discharge.",
    "storage_node_flow_dt_ee": "Net flow of each built-in storage at its node in each time step: the discharge "
                               "into the node less the charging draw from it (negative while charging), in the "
                               "node's unit.",
    "storage_node_flow_d_eep": "Flows of each built-in storage at its node summed over the period and scaled to a "
                               "full year: the discharge into the node (positive) and the charging draw from it "
                               "(negative).",
    "storage_slack_up_dt_e": "Negative inflow of each built-in storage left unserved in each time step.",
    "storage_slack_down_dt_e": "Positive inflow of each built-in storage spilled in each time step.",
    "storage_slack_up_d_e": "Negative inflow of each built-in storage left unserved, summed over the period and "
                            "scaled to a full year.",
    "storage_slack_down_d_e": "Positive inflow of each built-in storage spilled, summed over the period and scaled "
                              "to a full year.",
    "storage_usage_dt_e": "Net use of each storage with storage_nested_method fix_usage in each realised time "
                          "step: the flows out of its node minus the flows into it, times the step duration (the "
                          "quantity an upper-level fix_usage caps).",
    "node_inflow__dt": "Inflow of each node in each time step as given to the model (demand is negative).",
    "node_prices_dt_e": "Price of energy at each balanced node and time step: the cost of one more unit of demand "
                        "there (the dual of the node balance), in the price base of the cost inputs.",
    "node_prices_d_e": "Price of energy at each balance_within_period node in each solve and period: the cost of "
                       "one more unit of demand in the period (the dual of the period balance), in the price base "
                       "of the cost inputs.",
    "node_slack_up_dt_e": "Upward slack (loss of load) of each balanced node in each time step.",
    "node_slack_down_dt_e": "Downward slack (excess load) of each balanced node in each time step.",
    "node_slack_up_d_e": "Upward slack (loss of load) of each balanced node summed over the period and scaled to "
                         "a full year.",
    "node_slack_down_d_e": "Downward slack (excess load) of each balanced node summed over the period and scaled "
                           "to a full year.",
    "nodeGroup_flows_dt_g": "Inflow summed over the member nodes of each indicator group (nodes with an inflow "
                            "method) in each time step.",
    "nodeGroup_flows_d_g": "Inflow summed over the member nodes of each indicator group, summed over the period "
                           "and scaled to a full year.",
    "nodeGroup_flows_dt_gpe": "Energy in each time step into and out of each dispatch group by type (slack, units, "
                              "unit groups, connections, connection groups, inflow, internal losses) and item.",
    "nodeGroup_flows_d_gpe": "Energy into and out of each dispatch group by type and item, summed over the period "
                             "and scaled to a full year.",
    "nodeGroup_gdt_p": "Indicator building blocks of each indicator group in each time step: loss of load, VRE "
                       "generation, excess load, curtailed VRE, inflow and VRE shares.",
    "nodeGroup_gd_p": "Indicators of each indicator group in each period: loss of load, excess load and "
                      "curtailment as shares of demand, the VRE share of demand and the annualized inflow.",
    "nodeGroup_g_p": "Indicators of each indicator group over the whole horizon: loss of load, excess load and "
                     "curtailment as shares of demand, the VRE share of demand and the curtailed share of the VRE "
                     "potential, each a ratio of the energies over all periods (each period scaled to a year and "
                     "times its years represented), and the inflow over the horizon.",
    "nodeGroup_VRE_share_g": "Share of the inflow (demand) of each indicator group covered by VRE units over the "
                             "whole horizon: the total VRE energy over the total inflow (each period scaled to a "
                             "year and times its years represented).",
    "nodeGroup_VRE_share_dt_g": "Share of the inflow (demand) of each indicator group covered by VRE units in "
                                "each time step.",
    "nodeGroup_VRE_share_d_g": "Share of the period's inflow (demand) of each indicator group covered by VRE "
                               "units: the VRE energy over the inflow, both summed with the timestep weights.",
    # VRE curtailment and potential
    "unit_VRE_potential_outputNode_dt_ee": "Potential output of each VRE unit to each output node in each time "
                                           "step: capacity times the upper-limit profile.",
    "unit_VRE_potential_outputNode_d_ee": "Potential output of each VRE unit to each output node in the period, "
                                          "summed with the timestep weights and scaled to a full year (MWh/a).",
    "unit_curtailment_outputNode_dt_ee": "Curtailment of each VRE unit at each output node in each time step: "
                                         "the potential minus the actual output.",
    "unit_curtailment_outputNode_d_ee": "Curtailment of each VRE unit at each output node in the period, summed "
                                        "with the timestep weights and scaled to a full year (MWh/a).",
    "unit_curtailment_share_outputNode_dt_ee": "Curtailment of each VRE unit as a share of its potential output "
                                               "in each time step.",
    "unit_curtailment_share_outputNode_d_ee": "Curtailment of each VRE unit as a share of its potential output "
                                              "over the period.",
    # Ramps
    "unit_ramp_inputs_dt_ee": "Change of each unit's input flow from the previous time step.",
    "unit_ramp_outputs_dt_ee": "Change of each unit's output flow from the previous time step.",
    # Online units and startups
    "unit_online_dt_e": "Number of units online of each unit with online variables, in each time step.",
    "unit_online_average_d_e": "Average number of units online of each unit with online variables over the "
                               "period, weighted by step duration and timestep weight.",
    "unit_startup_d_e": "Startups of each unit with online variables in the period, scaled to a full year.",
    "unit_startup_energy_dt_ee": "Energy that the start-ups of each unit take from each of its start-up input "
                                 "nodes (startup_input_method) in each time step: startup_energy times the MW "
                                 "started.  Also in the unit's input from the node, the commodity cost and CO2.",
    "unit_startup_energy_d_ee": "Energy that the start-ups of each unit take from each of its start-up input "
                                "nodes, summed over the period and scaled to a full year.",
    "connection_online_dt_e": "Number of units online of each connection with a startup method, in each time "
                              "step.",
    "connection_online_average_d_e": "Average number of units online of each connection with a startup method "
                                     "over the period, weighted by step duration and timestep weight.",
    "connection_startup_d_e": "Startups of each connection with a startup method in the period, scaled to a full "
                              "year.",
    # Capacity and investment
    "unit_capacity_ed_p": "Capacity of each unit in each period: existing, invested, in construction, divested "
                          "and the total in service.",
    "connection_capacity_ed_p": "Capacity of each connection in each period: existing, invested, in construction, "
                                "divested and the total in service.",
    "storage_flow_capacity_ed_p": "Flow capacity of each built-in storage in each period (charge into the storage, "
                                  "discharge into its node): existing, invested, in construction, divested and "
                                  "total.",
    "storage_capacity_ed_p": "Energy capacity of each storage in each period: existing, invested, in "
                             "construction, divested and the total in service.",
    "unit_cohort_capacity_ed_p": "Capacity of each cohort of each unit (the existing capacity, each investment, "
                                 "each replacement plant, each life extension) in each period it is in service.",
    "connection_cohort_capacity_ed_p": "Capacity of each cohort of each connection in each period it is in "
                                       "service.",
    "storage_cohort_capacity_ed_p": "Energy capacity of each cohort of each storage in each period it is in "
                                    "service.",
    "unit_retirement_ed_p": "Capacity of each unit leaving service at the start of each period, by cause: end of "
                            "life, economic retirement, replaced, extended.",
    "connection_retirement_ed_p": "Capacity of each connection leaving service at the start of each period, by "
                                  "cause.",
    "storage_retirement_ed_p": "Energy capacity of each storage leaving service at the start of each period, by "
                               "cause.",
    "dual_invest_effective_unit_d_e": "Marginal value of one more unit of capacity of each investable unit in "
                                      "each period (positive: more capacity would lower the cost).",
    "dual_invest_effective_connection_d_e": "Marginal value of one more unit of capacity of each investable "
                                            "connection in each period (positive: more capacity would lower the "
                                            "cost).",
    "dual_invest_effective_storage_d_e": "Marginal value of one more unit of energy capacity of each "
                                         "investable storage in each period (positive: more capacity would lower "
                                         "the cost).",
    # Prices of constraints
    "co2_price_annual_d_g": "Shadow price of the annual CO2 cap of each group, in the currency of the period "
                            "(positive when the cap binds).",
    "co2_price_cumulative_d_g": "Shadow price of the cumulative CO2 cap of each group, in discounted currency per "
                           "tonne, in the solves that realize each period (a stochastic solve: the sum over its "
                           "scenario paths).",
    "reserve_prices_dt_ppg": "Price of each reserve, direction and group in each time step: the cost of one more "
                             "MW of every requirement of the group held for the step.",
    # Reserves
    "process_reserve_upDown_node_dt_eppe": "Reserve held by each unit, connection or built-in storage for each "
                                           "reserve, direction and node in each time step.",
    "process_reserve_average_d_eppe": "Reserve held by each unit, connection or built-in storage for each reserve, "
                                      "direction and node, the time-step-weighted average MW over the period's "
                                      "realized steps.",
    "nodeGroup_reserve_dt_eegp": "Reserve requirement of each reserve, direction and group in each time step: the "
                                 "need of the binding requirement row and the reserve it counts (for an n-1 row "
                                 "without the failing process's own reserve, so requirement − counted is the "
                                 "shortfall), the need of each method, the reserve provided and the shortfall.",
    "nodeGroup_reserve_d_eegp": "Reserve requirement, provision and shortfall of each reserve, direction and group "
                                "in each period: time-step-weighted averages and step maxima.",
    "constraint_fee_dt_cstp": "Compliance fee of each user constraint with a fee_above / fee_below in each time "
                              "step: the deviation above or below the constant per fee tier and its cost.",
    "constraint_fee_d_cstp": "Compliance fee of each user constraint with a fee_above / fee_below in each period, "
                             "per year: the deviation per fee tier and its cost.",
    "flowGroup_fee_dt_glstp": "Compliance fee of each flow group with a fee on its instant flow limit in each time "
                              "step: the net flow above the max / below the min per fee tier and its cost.",
    "flowGroup_fee_d_glstp": "Compliance fee of each flow group with a fee on a flow limit in each period, per year: "
                             "the violation per fee tier and its cost (a cumulative limit settled from the realized "
                             "flow).",
    "group_fee_d_glstp": "Compliance fee of each group with a fee on its co2_max_annual or co2_max_cumulative in each period, per year: the excess emissions per fee tier and its cost, settled from the realized emissions.",
    "profile_fee_dt_eefstp": "Compliance fee of each profile with a fee_above / fee_below (unit, connection or "
                             "storage, node, profile) in each time step: the deviation above or below the profile "
                             "per fee tier and its cost (a curtailment cost: the curtailment), and the parts of both that are "
                             "reserve held beyond the profile.",
    "profile_fee_d_eefstp": "Compliance fee of each profile with a fee_above / fee_below in each period, per year: "
                            "the deviation per fee tier and its cost.",
    "nodeGroup_reserve_provider_dt_eegee": "Counted reserve (× reliability) of each unit, connection or storage at each "
                                           "node for each reserve, direction and group in each time step, summing "
                                           "to the group's provided reserve.",
    # Inertia
    "nodeGroup_inertia_dt_g": "Inertia available in each inertia group in each time step.",
    "nodeGroup_unit_node_inertia_dt_gee": "Inertia contribution of each unit or connection at each node of each "
                                          "inertia group in each time step.",
    "nodeGroup_inertia_largest_flow_dt_g": "Largest single flow into the nodes of each inertia group in each time "
                                           "step.",
    # Slacks of group constraints
    "nodeGroup_slack_capacity_margin_d_g": "Capacity margin shortfall of each group in each investment period, "
                                           "not scaled to a year.",
    "nodeGroup_capacity_margin_d_g": "Capacity margin of each solve with investment periods, per group and "
                                     "investment period at the step with the largest deficit: the requirement, "
                                     "what firm, VRE, storage, other units, connections and consumption count, "
                                     "the shortfall, its penalty and the shadow price.",
    "nodeGroup_capacity_margin_entity_d_g": "Contribution of each unit, connection and node to the capacity margin "
                                            "of each group at its binding step, per solve and investment period, "
                                            "summing to the counted capacity.",
    "nodeGroup_slack_inertia_dt_g": "Inertia shortfall of each inertia group in each time step.",
    "nodeGroup_slack_inertia_d_g": "Inertia shortfall of each inertia group summed over the period and scaled to "
                                   "a full year.",
    "nodeGroup_slack_nonsync_dt_g": "Non-synchronous generation above the allowed share of each group in each "
                                    "time step.",
    "nodeGroup_slack_nonsync_d_g": "Non-synchronous generation above the allowed share of each group summed over "
                                   "the period and scaled to a full year.",
    "nodeGroup_slack_reserve_dt_eeg": "Reserve shortfall of each reserve, direction and group in each time step.",
    "nodeGroup_slack_reserve_d_eeg": "Reserve shortfall of each reserve, direction and group summed over the "
                                     "period and scaled to a full year.",
    # Flow groups
    "flowGroup_gd_p": "Sum of the absolute flows of the member legs of each flow group in the period, summed "
                      "with the timestep weights and scaled to a full year (cumulative_flow, MWh/a), and its "
                      "average power (average_flow, MW).",
    "flowGroup_gd_t": "Signed net flow into the nodes of each flow group in each time step (into the group's "
                      "nodes positive).",
    # DC power flow
    "dc_angle_dt_e": "Voltage angle of each DC power-flow node in each time step.",
    "dc_angle_diff_dt_e": "Voltage angle difference between the first and the second node of each DC power-flow "
                          "connection in each time step.",
    # N-1 security of the DC power flow
    "n_1_loading_dt_e": "Each protected line after its worst outage in each time step: the loading (flow divided by the rating after "
                        "an outage), the flow, the rating, and the largest overload after any outage.",
    "n_1_loading_d_e": "Largest loading of each protected line after an outage in the period, the hours a year with an overload and "
                       "the energy of the overload that the model priced.",
    "n_1_worst_outage_dt_e": "Names of the outage after which each protected line is fullest and of the outage with the largest overload "
                             "in each time step (text).",
    "n_1_worst_outage_d_e": "The outages behind the largest loading and the largest overload of each protected line in the period: "
                            "name, what fails and the time step (text).",
    "n_1_lost_dt_e": "Power lost by each outage that splits the DC power-flow network, less what reserve replaces, in each time step.",
    "n_1_lost_d_e": "Largest power lost by each outage that splits the DC power-flow network, less what reserve replaces, in the period's time steps.",
    # Membership sets
    "group_node": "Membership set: the nodes of each group.",
    "group_process": "Membership set: the units and connections of each group.",
    "group_process_node": "Membership set: the (unit, connection or built-in storage, node) flows of each group.",
    "timeline_breaks": "Realized time steps at which a time-series plot starts a new line (gaps, representative "
                       "period starts, periods that do not continue the previous one).",
    "nodeGroupDispatch": "Set of the node groups with dispatch output (print_dispatch).",
    "nodeGroupIndicators": "Set of the node groups with indicator output (print_indicators).",
    "flowGroupIndicators": "Set of the flow groups with indicator output.",
    "connection_dc_power_flow": "Set of the connections in a DC power-flow network.",
    "node_dc_power_flow": "Set of the nodes in a DC power-flow network.",
}
