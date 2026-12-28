# Flow groups (`flowGroup`)

A `flowGroup` aggregates a set of *flows* — where each flow is a `(process, node)` arc. Members are declared through the 3-dim membership classes `flowGroup__unit__node` and `flowGroup__connection__node`, and a built-in storage through `flowGroup__storage` (flowGroup, storage). A `flowGroup` carries the flow-limit parameters and the `flow_aggregator` method; it does not carry any of the node-group / system-constraint / investment parameters (those stay on [`group`](groups.md)).

## Cumulative and instant flow limits

The limits apply to the net flow into the group's member nodes. A connection counts by its net flow at the member node: flow into the node is positive, flow out of it is negative, for every transfer method (also `no_losses_no_variable_cost` and DC power flow, whose two directions share one flow variable). When both ends of a connection are members, its flow leaves one member node and enters the other, so it adds nothing to the net flow. A built-in storage (`flowGroup__storage`) counts as a connection at its node (`storage__node`): its discharge into the node is positive and its charging draw from the node negative, and every limit and fee of the group applies to it. A *node_is_the_storage* storage cannot be a member (an error): it has no flows of its own, so put the flows of its units and connections in the group instead, e.g. a hydro reservoir's turbine as `flowGroup__unit__node` (turbine, electricity node).

- `max_cumulative_flow` - [MW] Maximum average flow, which limits the cumulative flow for a group of connection_nodes and/or unit_nodes. The average value is multiplied by the model duration to get the cumulative limit (e.g. by 8760 if a single year is modelled). Constant or period: a constant limits every period and the whole model, a period map each period. In a rolling solve, and over the solves of a run, the limit is carried across the rolls and solves: each roll may use the limit times the hours realized so far plus its own hours, minus the flow already realized, so the realized flow of each period (and of the whole model, for a constant) stays within the limit. A period map must give a value for every period of the solve, look-ahead periods included (a missing period is an error). An explicit 0 is a limit of 0 (the net flow into the group can be negative). `inf` means no limit in that period (a constant `inf`: in no period); its row is left out. Without a value the group has no such limit. A very large finite number is used as a limit and makes the solve numerically unstable; FlexTool warns about a value of 1e15 or more. `-inf` is an error.
- `min_cumulative_flow` - [MW] Minimum average flow, which limits the cumulative flow for a group of connection_nodes and/or unit_nodes. The average value is multiplied by the model duration to get the cumulative limit (e.g. by 8760 if a single year is modelled). Constant or period: a constant limits every period and the whole model, a period map each period. In a rolling solve, and over the solves of a run, the limit is carried across the rolls and solves: each roll may use the limit times the hours realized so far plus its own hours, minus the flow already realized, so the realized flow of each period (and of the whole model, for a constant) stays within the limit. A period map must give a value for every period of the solve, look-ahead periods included (a missing period is an error). An explicit 0 is a limit of 0 (the net flow into the group can be negative). `-inf` means no limit in that period (a constant `-inf`: in no period); its row is left out. Without a value the group has no such limit. A very large finite number is used as a limit and makes the solve numerically unstable; FlexTool warns about a value of 1e15 or more. `inf` is an error. A minimum that earlier rolls fell short of must be made up by the later rolls. Without forecasts they can, as long as the model can run at the minimum average flow; the plan of the previous roll still holds. With stochastic forecasts a roll plans to meet the minimum on every forecast, so when the realized data turn out worse than all the forecasts, a later roll may be unable to make up the shortfall, and that solve is infeasible.
- `max_instant_flow` - [MW] Maximum instantaneous flow for the aggregated flow of all group members. Constant, period, time or period+time. A period map, or the period level of a period+time map, must give a value for every period of the solve, look-ahead periods included (a missing period is an error). An explicit 0, also at a single time step, is a limit of 0. `inf` means no limit in that period or time step (a constant `inf`: nowhere); its row is left out. Without a value the group has no such limit. A very large finite number is used as a limit and makes the solve numerically unstable; FlexTool warns about a value of 1e15 or more. `-inf` is an error. With a solve's `new_stepduration`, a solve step that combines `inf` time steps with finite ones takes their mean, which is `inf`: the limit is dropped for the whole solve step, and FlexTool warns (naming the entity, the periods and the solve steps). To keep the limit, give `inf` in all or none of the time steps of a solve step, or use a shorter `new_stepduration`.
- `min_instant_flow` - [MW] Minimum instantaneous flow for the aggregated flow of all group members. Constant, period, time or period+time. A period map, or the period level of a period+time map, must give a value for every period of the solve, look-ahead periods included (a missing period is an error). An explicit 0, also at a single time step, is a limit of 0. `-inf` means no limit in that period or time step (a constant `-inf`: nowhere); its row is left out. Without a value the group has no such limit. A very large finite number is used as a limit and makes the solve numerically unstable; FlexTool warns about a value of 1e15 or more. `inf` is an error. With a solve's `new_stepduration`, a solve step that combines `-inf` time steps with finite ones takes their mean, which is `-inf`: the limit is dropped for the whole solve step, and FlexTool warns (naming the entity, the periods and the solve steps). To keep the limit, give `-inf` in all or none of the time steps of a solve step, or use a shorter `new_stepduration`.

When authoring `min_instant_flow` / `max_instant_flow` as a Map, set the Map's `index_name` to `period` or `time` so the period-vs-time axis is unambiguous — see [the note on naming the Map index](entities_and_time.md#timesteps-and-periods) above. A map without that name whose keys are none of the solve's periods is read as giving no value for the solve, so a missing period is not caught there.

## Window flow limits

A window flow limit holds the average net flow into the group over each window of `flow_window` hours: a weekly
minimum release of a hydro plant under its annual budget, a daily nomination of a gas plant under its yearly
contract. The windows are placed as the storage balance windows (see [Storages, "Windows"](storages.md#windows)):
every `flow_window` hours from the timeline's first step, or from midnight (a multiple of 24 h) / Monday 00:00 (a
multiple of 168 h) on a timeline of date-time
steps, ended by a gap in the timeline, along each forecast's path in a stochastic solve.

- `flow_window` - [hours] The window length. Constant or period. Needs `max_window_flow` or `min_window_flow`.
- `max_window_flow` - [MW] Largest average net flow into the group over each window: the net flow summed over the
  window's time steps (each step's flow times its duration, in plain hours: no timestep weight, no annualisation) is
  at most this times the window's hours. Constant, period, time or period+time. 0 is a limit of 0; `inf` means no
  limit for that window, and without a value the group has no such limit. Needs `flow_window`.
- `min_window_flow` - [MW] Smallest average net flow into the group over each window, as `max_window_flow`. 0 is a limit
  of 0; `-inf` means no limit for that window, and without a value the group has no such limit.

**The value at the window's first step applies to the whole window.** A time series gives each window its own value:
a daily cap on weekdays only is a `max_window_flow` time series with `inf` at the first hour of each Saturday and
Sunday (the other hours of a window do not matter). With a solve's `new_stepduration` the first step of a window
is a solve step, whose value is the mean of its time steps: give the value for the whole first solve step of each
window (or the whole window). An `inf` (`-inf` for `min_window_flow`) in any time step of that solve step makes the
mean infinite, so the whole window has no limit; an `inf` in a later solve step of the window does not matter. A
window boundary inside a solve step, or inside a coarse step of a member node (the
`new_stepduration` of its group), stops the run with an error. A window limit without `flow_window`, or
`flow_window` without a limit, stops the run with an error naming the group.

**With the other limits.** The window limits come on top of `max_cumulative_flow` / `min_cumulative_flow` (the
period or model limits) and the instant limits: a group may have all of them. Example: a hydro plant may release on
average at most 2 MW over the year (`max_cumulative_flow` 2) but at least 1.5 MW in every week (`min_window_flow`
1.5, `flow_window` 168): the model moves the water to the dearest weeks only as far as the weekly minimum allows.

**Rolling solves and chains of solves.** A window is limited in the solve whose horizon reaches its end; a roll or
a solve of a chain that starts inside a window counts what the earlier rolls or solves realised of it (the flow, the
hours and the window's value), so the realised flow of each window stays within its limit. Every roll must see the
end of each window it realises a part of, else the run stops with an error naming the group, the window and the roll
(the rule and how to meet it: [Storages, "Windows"](storages.md#windows)). A solve of a chain that realises time steps
of a window it does not see to the end has no row for it, and a warning says so (W-0664): let the solves of a chain
end at window boundaries. A solve that starts inside a window without such a carry
(another window length before it, the first solve of a nested level) limits the window from its own first step
(W-0663).

The window rows have no compliance fee: they are hard.

## Compliance fees

A flow limit is hard: the model must keep the net flow within it. A compliance fee makes it soft: the net flow may go beyond the limit at a price per MWh of violation. Use it for a take-or-pay fuel contract (pay for the shortfall below the contracted minimum), a soft import or export cap, or a water allocation with a penalty.

- `fee_above_max_cumulative_flow` — [CUR/MWh] Fee per MWh of net flow above `max_cumulative_flow` over a period.
- `fee_below_min_cumulative_flow` — [CUR/MWh] Fee per MWh of net flow short of `min_cumulative_flow` over a period (the take-or-pay payment).
- `fee_above_max_instant_flow` — [CUR/MWh] Fee per MWh of net flow above `max_instant_flow` in a time step.
- `fee_below_min_instant_flow` — [CUR/MWh] Fee per MWh of net flow below `min_instant_flow` in a time step.

The model keeps to the limit where that costs less than the fee, and pays the fee where it costs more. A fee is a cost the modelled actor would pay, not a slack penalty (`penalty_up` …, which keep a solve feasible): the fees have their own cost lines. A fee on a group without the matching limit does nothing. The dual of a limit with a fee is at most the fee.

**Shapes.** The cumulative fees take a constant, a period map or a **fee ladder** (no time series: the limit is one row per period; a time series is an error). The instant fees take a constant, a period, time or period + time map, or a fee ladder. A tier's `quantity` is in MW: of net flow in the time step on an instant limit, of average net flow over the period on a cumulative limit (as the limit itself). Not set, or `inf` as a constant or a period value: no fee (the limit stays hard); 0: no limit on that side (FlexTool warns, W-0653). Ladders and the other rules all fees share: see [Compliance fees](../compliance_fees.md).

**Cumulative limits: the whole model and each period.** A constant `max_cumulative_flow` limits every period and the whole model. With a fee on that side (in any period) each period pays for its own violation, and the whole-model limit is not added for that side; a period whose fee is `inf` keeps its own hard limit: the whole model is the sum of its periods, so a violation that is paid in one period need not be made up in another.

**Rolling solves and chains of solves.** A cumulative limit is carried across the rolls and solves (see above), and so is its fee: each roll prices the violation of the period so far (the realized flow plus its own plan, against the limit times the hours realized so far plus its own), so a roll that falls behind a minimum already pays for it in its objective. The fee in the results is settled once from the realized flow of the period, when the last roll or solve that realizes steps of the period has run; a run that ends partway through a period settles against the limit times the hours it realized. In a stochastic solve every forecast branch period has its own limit and fee, weighted by its probability. How carried limits are priced and settled: [Compliance fees](../compliance_fees.md#rolling-solves-and-chains-of-solves).

**Results.** `flowGroup_fee_dt_glstp` gives the instant-flow violation [MW] and its fee per time step, and `flowGroup_fee_d_glstp` per period and year (MWh/a and CUR/a), for each flow group, limit (instant / cumulative), side and tier; a cumulative limit's row is the settled violation. In the cost tables the fees are the lines `instant flow fee` (per time step) and `cumulative flow fee` (per period); they appear only in a run with such a fee. See [Results](../results.md#compliance-fees).

**Example: a take-or-pay gas contract.** A contract obliges the buyer to take at least 50 MW on average over the year, or pay 12 CUR/MWh for the shortfall. Flow group *gas_contract* holds the arc (*gas_terminal* | *gas_node*): `min_cumulative_flow` 50, `fee_below_min_cumulative_flow` 12. When cheaper fuel is available, the model takes less gas where the saving is above 12 CUR/MWh and pays the fee on the shortfall.

## Flow aggregation method

- `flow_aggregator` — choice of flow-aggregation method for this flowGroup (default `none`). Values:
    - `none` (default) — no aggregated output; the flowGroup exists only for flow limits.
    - `dispatch_plots_only` — member flows are shown as aggregated bands inside a node group's dispatch table (the table produced by `print_dispatch` on a `group`). Produces no output file of its own.
    - `standalone_aggregator_only` — emits the flowGroup's own outputs: the per-period `cumulative_flow` (MWh/a, scaled to a full year) and `average_flow` (MW), plus a signed net-flow timewise series (see [Results](../results.md)). Does not feed any node-group dispatch table.
    - `both` — both of the above.

**Double-counting guard.** If a flow arc belongs to two flowGroups that are *both* dispatch-bound (`dispatch_plots_only` or `both`), the arc is double-counted in the node-group dispatch balance; the model emits a loud validation warning in this case. For overlapping thematic aggregates, use `standalone_aggregator_only` — overlap is harmless there.

Some of the outputs are optional. They can be removed to speed up the post-processing of results. The user can enable/disable them by changing parameters of the the `model` entity:

- `output_node_balance_t`: Default: yes. Produces detailed inflows and outflows for all the nodes for all timesteps. Mainly useful to diagnose what is wrong with the model. 
- `output_connection__node__node_flow_t`: Default: yes. The flows between the nodes for each timestep.
- `output_unit__node_flow_t`: Default, yes. The flows from units to the nodes for each timestep.
- The ramp envelope of the nodes and of the node groups with `print_dispatch` is always written; see [Ramp envelope](../results.md#ramp-envelope).
- `output_connection_flow_separate`: Default, no. Produces the connection flows separately for both directions.
- `output_unit__node_ramp_t`: Default, no. Produces the ramps of individual units for all timesteps.

A further debug option writes everything the LP holds over the model horizon to a separate raw dump: the look-ahead of each roll after `rolling_solve_jump` and the forecast branches of stochastic solves. The normal outputs keep only the realized results, with or without it.

- model: `output_horizon`: Default, no. Writes one raw parquet per LP variable and constraint, with every row of every solve and a `realized` column, to `output_parquet/<scenario>/horizon/` (see [Results](../results.md)). The normal outputs are unchanged.
