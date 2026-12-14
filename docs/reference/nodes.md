# Nodes

## Defining how the node functions

These parameters will define how the node will behave and use the data it is given (available choices are marked in *italics*):

- `name` - unique name identifier (case sensitive)
- `node_type` - role of the node in the LP (default *balance*):
    - *commodity* - price-exposed source/sink with no balance constraint (fuel imports, no storage)
    - *balance* - energy balance maintained every timestep; a storage is linked to a balance node with `storage__node` (see [Storages](storages.md))
    - *balance_within_period* - balance aggregated over the whole period (e.g. an annual gas budget)
- `inflow_method` - choice how to treat inflow time series
    - *use_original* - does not scale the original time series (no value defaults here)
    - *no_inflow* - ignores any inserted inflow time series
    - *scale_to_annual_flow* - will scale the time series to match the `annual_flow` so that the sum of inflow is multiplied by 8760/`hours_in_solve`
    - *scale_in_proportion* - calculates a scaling factor by dividing `annual_flow` with the sum of the period's time series inflow, annualized by the length of the whole timeline (its hours / 8760)
	- *scale_to_annual_and_peak_flow* - scales the time series to match the 'annual_flow' target while transforming the time series to match the highest load with the 'peak_inflow'
    - With `timeset_weights` or representative periods, the annual-energy match weights each time step by its share of the year, so a biased sample of time steps still gives the annual energy; the peak match is not weighted. The energy and cost results use the same weights. If the weights do not reflect how well the time steps represent the year, the demand level shifts with them: FlexTool warns when the weighted scaling differs from the unweighted one by more than 1 %, and `inflow_scaling_diagnostics.csv` (written with `--csv-dump`) gives the factor `f` per node and period.
- `unit_of_measure` - [text] The unit of the node's amounts, for example *m3*, *t* or *MWh_th* (default *MWh*). A label only: FlexTool converts nothing. The node's results and the inputs about it are labelled in it: flows and the capacity of a unit on its side per hour (m3 → m3/h), storage and `inflow` per time step in the unit (m3), annual results per year (m3/a), prices and penalties per the unit (CUR/m3). See [Unit of measure](#unit-of-measure).

![image.png](../img/concept/nodes.png)

## Unit of measure

`unit_of_measure` names what the node holds: *MWh* (the default) for electricity, *m3* for water, *t* for
hydrogen, *MWh_th* to tell heat from electricity. FlexTool uses it only for the labels of the results, the plots
and the AI assistant; it changes no number. The node's rate is its unit per hour: m3 gives m3/h for its flows and
for the capacity of a unit that delivers to it, MWh_th gives MW_th. The full rule and the table of labels are in
[Units of measure](entities_and_time.md#units-of-measure).

The inputs about the node are then in its units too:

- `inflow`, and the capacities of a storage on the node (`unit_size_energy`, `invest_max_total` and the others): in
  the node's unit (m3, or m3/h for a unit's capacity on the node), entered as they are.
- `penalty_up`, `penalty_down`, the `price` of a commodity on the node, `other_operational_cost` of a flow into
  or out of it: per the node's unit (CUR/m3). Size the penalties for the unit: the default 10 000 is per MWh.
- `invest_cost`, `fixed_cost`, `net_salvage_value` (of a storage: `invest_cost_energy`, `fixed_cost_energy`): per kW
  or kWh in an MWh model, so per 0.001 of the rate or the amount here. A water tank that costs 20 CUR per m3 of
  storage has `invest_cost_energy` 0.02 (20 × 0.001); a
  desalination unit that costs 500 CUR per m3/h of capacity has `invest_cost` 0.5. Its annuity in the results is
  per m3 for the tank (a storage capacity is an amount) and per m3/h for the unit (a capacity is a rate).
- `efficiency` of a unit between nodes of different units: output units per input unit (12 m3/MWh).

FlexTool warns when a connection, a commodity, a nodeGroup or flowGroup, or a group capacity limit spans nodes of
different units (their sums are labelled *Mixed units of measure!*), when a reserve, inertia, non-synchronous or
capacity-margin group has a member node that is not MWh, and when the value looks like a rate (*m3/h* instead of
*m3*).

## Data for nodes

Input data is set with the following parameters:

- `inflow` - [MWh] per time step. Energy flowing into the node in each time step (negative is outflow, e.g. demand). The value is the energy of the whole step, not a rate: on 1 h steps it equals the average MW, and on 3 h steps it is 3 × the average MW. When the step length of your data changes, rescale the values yourself, e.g. sum hourly values to get 3 h steps, or halve MW values for 0.5 h steps. FlexTool does not convert them, and time-series values whose time names are not on the timeline are ignored. FlexTool sums the values for you only when a solve's `new_stepduration` coarsens the timeline, and when a group's `new_stepduration` balances the node per coarse step. A constant value is used as the same energy in every step. Constant, time or stochastic time.
- `annual_flow` - [MWh/a] Annual flow in energy units (always positive, the sign of inflow defines in/out). Constant or period.
- `peak_inflow` - [MWh] per time step. The highest inflow of a time step that the scaled inflow should reach. Used only with `inflow_method = scale_to_annual_and_peak_flow`, which then needs `annual_flow` and an `inflow` profile for every period. Use the same scale and sign as `inflow` (negative for a demand); if you change the step length, rescale it as you rescale `inflow`. Each period reaches its own `peak_inflow`; with a solve's `new_stepduration`, `peak_inflow` is matched per original time step.
- `energy_margin_method` - How the node's investment-stage energy margin is applied. Options: *none* (default, off, no scaling), *inflow_multiplier* (multiply this node's inflow by `energy_margin_multiplier` in the investment solve only) and *inflow_adder* (add `energy_margin_adder` MWh of extra demand to each time step of the investment solve only). See [How to add an energy margin for investment adequacy](../how_to/solve_sequences.md#how-to-add-an-energy-margin-for-investment-adequacy).
- `energy_margin_multiplier` - [factor] Multiplier applied to the node's inflow in the investment solve only, when `energy_margin_method = inflow_multiplier`. Default 1 (no effect). A value of 1.1 makes the investment stage build for ~10% more demand, so the built capacity meets the true demand under the true (lower) annual VRE availability. Dispatch solves always see the true, un-margined inflow. The margin does not enter the reserve requirement (a group `increase_reserve_ratio`), the non-synchronous limit or the capacity margin, which follow the real demand (set `capacity_margin` for a capacity surplus). Constant.
- `energy_margin_adder` - [MWh] per time step of the timeline. Extra demand (negative inflow) added to every time step of the investment solve, when `energy_margin_method = inflow_adder`. The value is not a total that is divided over the steps: each time step gets the full value. On a timeline of 24 h time steps, a margin of 10 MW needs a value of 240. When the investment solve uses `new_stepduration`, a solve step gets the sum of the values of the time steps it combines (a constant or period value counts once per time step: on 4 h solve steps of an hourly timeline, 10 adds 40 MWh per solve step). Default 0 (no effect). Adds a fixed amount of demand rather than scaling existing demand, so it also works on a node with no native inflow (e.g. a zero-inflow slack node) where the multiplier is a no-op. Dispatch solves always see the true, un-margined inflow. Like the multiplier, the added demand does not enter the reserve requirement, the non-synchronous limit or the capacity margin. Constant, period or period+time.

### Balance penalties

The slack of the node balance, used unless the node's `penalty_method` is *off*:

- `penalty_up` - [CUR/MWh] Penalty cost for energy not served (decreasing consumption) in the node. The cost scales with both the magnitude (MW) and the duration (hours) of the violation. Default value is 10 000. Constant, period, time, period+time or stochastic time. The default applies to every node without a value of its own, and to the periods and timesteps that a map leaves out.
- `penalty_down` - [CUR/MWh] Penalty cost for excess energy (increasing consumption) in the node. The cost scales with both the magnitude (MW) and the duration (hours) of the violation. Default value is 10 000. Constant, period, time, period+time or stochastic time. The default applies to every node without a value of its own, and to the periods and timesteps that a map leaves out.
- Loss of load is shared in proportion to demand when that costs nothing. Nodes usually have the same `penalty_up`, so when a shortage could be placed on several nodes at the same cost (the grid can move the energy without losses or costs), FlexTool spreads it over the nodes in proportion to their demand (negative `inflow`) in that time step: with demands of 30 and 10 MW and 8 MW missing, 6 MW are unserved in the first node and 2 MW in the second. Where the placement does cost something, the cheaper one is chosen as before: a node with a lower `penalty_up` sheds first, and a congested line keeps the shortage on its side. The total loss of load and the costs do not change. The sharing is a tie-break in the objective that never weighs more than 1e-5 times the lowest `penalty_up` of the time step per MWh, so a cost difference smaller than that (0.1 CUR/MWh at the default penalty) can decide the placement instead, and the reported objective leaves the tie-break out. What is not shared: a node without demand in the time step (no negative `inflow`), with `penalty_method` *off* or with `penalty_up` 0; and nodes that together hold less than a tenth of the time step's demand when their shortage cannot spread further (a small node, or a region behind a congested line), whose shortage is then placed as before. When a node without demand can pass energy to the short nodes at no cost or loss, the shortage may show there. A node with a much lower `penalty_up` than the others weakens the tie-break in its time steps. In each time step where two or more nodes take part, the sharing adds two variables and one constraint per node and one variable for the step.
- `penalty_method` - *regular* (default) keeps this slack, so the node balance can be broken at a cost. *off* removes the slack: the node balance is a hard equality, and the solve is infeasible if the node cannot balance. Use *off* only when you are sure a solution exists, since infeasible models are hard to debug. *off* makes the model smaller and can move a shortfall to other nodes, where it is more useful to see.
- The node of a storage keeps its balance slack (`penalty_up`, `penalty_down`) unless its `penalty_method` is *off*. When a unit or a connection links it to a node with `penalty_method` *off*, its slack can supply or absorb that node's energy and so bypass the hard balance at the storage node's penalty; a warning names such storage nodes, once per solve (the debug log, `--debug`, gives the nodes they are linked to). Give the storage node `penalty_method` *off* too (or a high penalty) so that a shortfall shows where it arises.

## Storages

The storage parameters (`unit_size_energy`, `number_of_existing_storages`, the storage state methods, investment,
retirement and lifetime) are on the storage linked to the node: see [Storages](storages.md).
