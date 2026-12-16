# Storage and hydro

## How to add a storage unit (battery) 

**(examples.sqlite, scenario: wind_battery)**
***init - west - wind - battery***

In the ***Init*** SQLite database, there is a `scenario` *wind_battery*.
In the example, the *wind_plant* alone is not able to meet the load in all conditions, but the *battery* will help it to improve the situation.

A storage is an entity of its own (class `storage`), linked to the node it serves with `storage__node`. This
example uses the method *node_is_the_storage*: the node *battery* holds the storage state, and the connection
*battery_inverter* (below) charges and discharges it from *west*. The two sections after this one show the built-in
methods, where FlexTool makes the charging and discharging itself (scenarios *wind_battery_round_trip* and
*wind_hydrogen_round_trip* in the same database). An older database with storage nodes like this one can be converted
to the built-in methods with `flextool-flatten-storages` (see
[Storages](../reference/storages.md#converting-existing-storages)).

The `node` *battery* and the `storage` *battery* both need to be added to an alternative in the **Entity alternative**
table of the Spine database editor (in Excel input, the *Entity Alternative* column of their sheets); a storage is off
where it has no entity alternative.

The node *battery* keeps the balance parameters:

- `node_type`: balance
- `penalty_up`: a large number to prefer not creating energy from nowhere
- `penalty_down`: a large number to prefer not losing energy to nowhere

The storage *battery*, linked with `storage__node` (*battery*, *battery*), has the storage parameters (`storage_c` and
`storage_t` sheets if using Excel input data):

- `storage_method`: *node_is_the_storage*
- `unit_size_energy`: The storage size of one battery [MWh]
- `number_of_existing_storages`: How many such batteries exist (the existing storage is the product of the two)

Additional parameters:

- `self_discharge_loss` The fraction of energy lost in each hour (0.01: the content shrinks by 1/1.01 per hour). It is applied continuously, so it is exact for time steps of any length; energy charged within a step is treated as spread evenly over the step.

Storage states can be tied to a value. For this three storage parameters are introduced:

- `storage_start_end_method`: Fixes start and/or end state of the storage to a chosen value. This is for the start and the end of the whole model timeline (not for individual solves in case the model is rolling forward): the end value applies to the model's last timestep in every solve whose horizon contains it. It is meant for simple models; with several solves or rolls `storage_state_reference_value` with `storage_solve_horizon_method` *use_reference_value* is usually the better choice. A later roll or a later solve of a solve sequence starts from the storage state realised at the end of the realised part of the previous roll or solve.
    -  `storage_state_start` and `storage_state_end` set these values.
- `storage_binding_method`: Forces the start and end values to be the same for the chosen  time interval (timeset, period or solve)
- `storage_solve_horizon_method`: Fixes the state of the storage at the end of the solve horizon or sets a price for the stored energy at the end of the solve horizon
    - `storage_state_reference_value` and `storage_state_reference_price` set these values
  
> **Note on end-of-horizon valuation.**  When
> `storage_solve_horizon_method = use_reference_price` is set, the
> `storage_state_reference_price` is applied *in the solver
> objective* (the model sees a credit for leaving energy in the
> storage at the end of the horizon).  However, this credit is
> **not** included in the calculated cost totals reported in
> `costs_discounted_*` and `summary_solve.csv` — end-of-horizon
> storage valuation has several valid interpretations (reference
> price × end state, difference between initial and final state
> priced at an average commodity price, opportunity cost, or simply
> book value) and is typically done as post-analysis rather than as
> part of the optimization cost breakdown.  If you need the credit
> as a reported line item, compute it yourself in post-processing
> from the storage state of the last timestep (result table
> `storage_state__dt`, see [Results](../results.md)) and the
> `storage_state_reference_price`.

Having multiple storage methods can create infeasible problems. This is why some of the combinations shouldn't (and cannot) be used at the same time. If multiple methods are used, some of them might be ignored by the method hierarchy. More information can be found from [Model Parameters: Storage state methods](../reference/storages.md#storage-state-methods). 

Battery also needs charging and discharging capabilities. These could be presented either with a `connection` or by having a charging `unit` and a discharging `unit`. In here, we are using a `connection` called *battery_inverter*. Please note that the `efficiency` parameter of the `connection` applies to both directions, so the round-trip `efficiency` will be `efficiency` squared.

The `transfer_method` can be used by all types of connections, but in this case it is best to choose *regular*, which tries to avoid simultaneous charging and discharing, but can still do it when the model needs to dissipate energy. *exclusive_mip* would prevent that, but it would require integer variables and make the storage computationally much more expensive.

The `connection` needs to be added to an alternative in the **Entity alternative** table.

The required paremeters of the connection are:

- `existing`: The capacity of energy transsmission [MW]
- `transfer_method`: (see above)

Additional parameters:

- `efficiency`: by default 1

Finally `connection__node__node` is needed between inverter, the battery and the demand node (west): in the example
(*battery_inverter*, *west*, *battery*). The figure shows the parameter values of the alternative *battery*.

![Add a battery](../img/concept/battery.png)

## How to add a built-in battery (round_trip) and size it

**(examples.sqlite, scenario: wind_battery_round_trip)**
***init - west - wind - battery_round_trip***

In the example, the storage is called *battery_built_in* and has the numbers used below.

A `storage` with a built-in `storage_method` (*round_trip_combined_limit* is the default for a new storage) charges
and discharges from its node by itself: no storage node, unit or connection of your own is needed.

1. Add a `storage` *battery_built_in*, link it to its node with `storage__node` (*battery_built_in*, *west*) and add it to an
   alternative in the **Entity alternative** table.
2. Give its two sizes, both measured after the losses:
    - `unit_size_energy` - how much energy one battery holds, e.g. 400 [MWh];
    - `unit_size_flow` - how much power one battery puts into the node when discharging, and into the storage
      when charging, e.g. 100 [MW]. This is the power after the efficiency, as a unit's capacity is its output.
3. Give `efficiency`, the round trip, e.g. 0.9025: 0.95 is lost on the way in and 0.95 on the way out.
4. Give `number_of_existing_storages` (e.g. 1) for a battery that exists, or an `invest_method` and the invest
   costs for one the model may build.

With these numbers, the battery discharging at full power delivers 100 MW to *west* and takes 100 / 0.95 ≈ 105.3 MW
from the storage, so a full battery lasts about 3.8 hours (400 / 105.3), not 4. Charging at full power puts 100 MW
into the storage and draws ≈ 105.3 MW from *west*; an empty battery is full after 4 hours. If you know the
power the inverter takes from the battery instead, multiply it by √`efficiency` to get
`unit_size_flow`. An `efficiency` that varies in time changes only the power drawn (the 105.3 MW), not
the 100 MW.

`storage_method` says how charging and discharging share the flow capacity: *round_trip_combined_limit* (the
default) keeps charge + discharge within the 100 MW in each step; *round_trip_simultaneous_allowed* lets each go up
to 100 MW; *round_trip_exclusive_mip* never charges and discharges in one step (an integer variable per step).
*charge_only* and *discharge_only* make a storage that only charges or only discharges; their `efficiency` is the
one-way loss. `availability` (e.g. 0.5 while half of the inverters are out) limits the charge and the discharge to
that share of the 100 MW; the 400 MWh stay usable.

For investment, `invest_cost_energy` [CUR/kWh] prices the storage and `invest_cost_flow` [CUR/kW] the power.
Give only one of them and the model invests in whole batteries (energy and power in the 400:100 ratio); give both
and it sizes energy and power on their own. See [Storages](../reference/storages.md#built-in-storages).

## How to add a built-in hydrogen storage in its own unit (kg)

**(examples.sqlite, scenario: wind_hydrogen_round_trip)**
***init - west - wind - hydrogen_round_trip***

A built-in storage may be measured in another unit than its node. The example *hydrogen_tank* is a hydrogen storage
on the electricity node *west*, measured in kg, that one reversible machine charges and discharges.

1. Add a `storage` *hydrogen_tank*, link it to its node with `storage__node` (*hydrogen_tank*, *west*) and add it to
   an alternative in the **Entity alternative** table (here *hydrogen_round_trip*). It keeps the default
   `storage_method` *round_trip_combined_limit*.
2. A storage in its own unit of measure gives `unit_of_measure` (*kg*) and `unit_conversion`, how many node units one
   storage unit is: 0.0333 MWh per kg. Without them the storage is measured in its node's unit (here MWh).
3. Give its two sizes in the storage's unit, measured after the losses:
    - `unit_size_energy` - how much one tank holds, 300 000 [kg];
    - `unit_size_flow` - how much the machine puts into the tank when charging, and gives to the node when
      discharging, 1500 [kg/h] (1500 × 0.0333 ≈ 50 MW at *west*).
4. Give `efficiency`, the round trip: 0.35 (√0.35 ≈ 0.59 lost each way).
5. Give `number_of_existing_storages` for a storage that exists (1 in the example), or an `invest_method` and invest
   costs for one the model may build.

With these numbers, charging at full power puts 1500 kg/h into the tank and draws 1500 × 0.0333 / 0.59 ≈ 84.4 MW
from *west*; discharging at full power gives ≈ 50 MW to *west* and takes 1500 / 0.59 ≈ 2535 kg/h from the tank, so a
full tank lasts about 118 hours. A built-in storage has one flow capacity and one efficiency: an electrolyser and a
fuel cell of different sizes or efficiencies are modelled as a *node_is_the_storage* storage with a unit for each
machine (as the hydro reservoir below). See
[Unit of measure of a built-in storage](../reference/storages.md#unit-of-measure-of-a-built-in-storage).

## How to create a hydro reservoir
**(hydro_reservoir.sqlite)**

### Simple hydro reseroir
***(scenario: hydro)***

The objective is to create a hydro power plant with a reservoir and connect it to a demand node.

Hydro reservoir power plant requires three components:

- Reservoir `node` and its `storage`
- Hydro `unit`
- Output `node`

It can be useful to create a new alternative for these components to be able to include and exclude them from the scenarios.

The reservoir is a node *reservoir* with a storage *reservoir* on it (`storage__node`, `storage_method` *node_is_the_storage*): the hydro unit draws from the node, which holds the storage state. The incoming water can be represented by the inflow parameter of the node. It can be a constant or a time variant. 

There are two ways to handle the water to electricity coefficient. In this example we store the water as volume and convert it to electricity in the unit. 
This option is better when modelling river systems with multiple reservoirs. Note that in the results, the state of the reservoir is then as volume.
For the other option of converting the volume to potential energy in the reservoir, look at the start of the 'How to create a hydro pump storage'.

In this implementation of reservoir hydro power, there is an option to spill water from the storage so that it does not run through the plant. The simplest way of allowing spilling is setting the downward penalty of the node to 0. This way the energy can disappear from the storage without a cost. The quantity of spilled water can be seen from the results as the 'downward slack' of the node.

Add the *reservoir* node to an alternative in the **Entity alternative** table.

Add the *reservoir* storage to the same alternative and link it to its node with `storage__node` (*reservoir*, *reservoir*).

The required parameters of the reservoir node are (node_c and node_t sheets if using Excel input data):

- `node_type`: balance
- `inflow`: Mapping of the incoming water as volume [m^3/h]
- `penalty_up`: a large number, so that the model does not create water when electricity is short. Compare it per MWh of electricity: the example's 6000 per m^3 is 6000 / 0.57 ≈ 10 500 per MWh, above the demand node's `penalty_up` of 6000
- `penalty_down`: 0 or a large number (spilling or not)

The required parameters of the reservoir storage are (storage_c and storage_t sheets if using Excel input data):

- `storage_method`: *node_is_the_storage*
- `unit_size_energy` and `number_of_existing_storages`: The size of the reservoir [m^3] is their product (e.g. the size and 1)
- a `storage_binding_method` to set the behaviour on how the storage levels should be managed - for short duration storages *bind_within_timeblock* may be best (a rolling solve uses it as *bind_within_period*) and for seasonal storages it could be best to use *bind_within_solve*. If historical storage level time series are available, it can be beneficial to use *fix_start* in the `storage_start_end_method` together with `storage_solve_horizon_method` *use_reference_value*, which will pick the storage level at the end of each solve from the time series provided as a reference (*storage_state_reference_value*). See [Storage state methods](../reference/storages.md#storage-state-methods) for all the `storage_binding_method` values.
- the example fixes the start and the end instead: `storage_start_end_method` *fix_start_end* with `storage_state_start` and `storage_state_end` 0.5 (half full), and the size `unit_size_energy` 16800 with `number_of_existing_storages` 1.

The `unit` is connected to the *reservoir* `node` and the output `node` *demand_node* (unit_c and unit_node_c in excel):

- Add the unit to an alternative in the **Entity alternative** table.
- The `efficiency` of the plant is the coefficient of transfering an unit of volume to an unit of electricity (using piecewise linear efficiency is naturally possible), here we use 0.57. 
- Set `existing` capacity [MW]
- Create entities `unit__inputNode`: *hydro_plant*|*reservoir* and `unit__outputNode`: *hydro_plant*|*demand_node*.

The figure shows the parameter values of the alternatives *start* and *hydro_plant* (the scenario *hydro*).

![Hydro reservoir](../img/concept/hydro_reservoir.png)

### River system with multiple reservoirs
**(scenario: hydro_with_downriver_spill_unit)**
**(scenario: river_system)**

In this example, we create a hydro system with multiple reseroirs and downriver water demand. Here the the reservoir content is represented as volume of water (m3) and the conversion factor to electricity (MWh) is expressed in the hydro power plant parameters. This could also be done the other way around where the reservoir content is expressed as energy (MWh). Especially in a cascading river system it is better to use the first approach.

The reservoir and demand node are the same as above. The `penalty_down` of the reservoir now needs to be other than 0 as the spilled water needs to flow to the downriver node (the alternative *downriver* sets it to 10000).

Let's start with the downriver demand. 

The downriver node represents the requirement to pass a minimum amount of water through the plant to not dry out the river. The downriver node needs:

- To be added to an alternative in the **Entity alternative** table.
- `node_type`: balance
- `inflow`: the minimum requirement of water flow as a negative number (Map or constant) [m^3/h]; -90 in the example
- `penalty_up`: a large number to prefer not creating water from nowhere (the example leaves the default, 10000)
- `penalty_down`: 0, this makes the requirement to be at least the amount of water as the demand, not the equal to it

The hydro plant unit now also needs the relation `unit__outputNode`: *hydro_plant*|*downriver*.

The hydro plant now needs to both pass the water to downriver and the electricity to the demand node. Also, it needs to handle the water to electricity transformation as the reservoir now has volume not energy. The user needs to get the water to electricity coefficient ie. how much energy does one unit of volume create when passing the unit in this example the coefficient is 0.57. As the unit creates both the water and the electricity, the efficiency now is the sum of the two. 

- `efficiency`: 1 + coefficient, 1.57 in the example (alternative *downriver*)

Now the unit creates enough stuff to output, but the model can still choose how it will distribute it between the two output nodes. We still need to fix the ratio of output flows. This is done with an user constraint. Here we call this constraint *hydro_split*. First, it needs to be added to an alternative in the **Entity alternative** table. User constraints need the database extension *user constraints* (`user_constraints`), which the example databases have (see [Database extensions](../terminal_workflow.md#database-extensions)).

The constraint needs parameters:

- `sense`: equal
- `constant`: 0

As we are fixing the output flows, we need to add the flows with their coefficients to this constraint. This is done with the `unit__outputNode` parameter `constraint_flow_coeff`:

- `unit__outputNode` (*hydro_plant*|*downriver*): `constraint_flow_coeff`: Map (hydro_split| 0.57)
- `unit__outputNode` (*hydro_plant*|*demand_node*): `constraint_flow_coeff`: Map (hydro_split| -1)

These create the constraint: 
```
-flow_to_demand_node + 0.57 flow_to_downriver = 0
```

The capacity of a unit limits the sum of its outputs. The example keeps the `existing` capacity of the scenario *hydro*, 878, which now covers both outputs: at full power 878 / 1.57 ≈ 559 m^3/h of water flow to downriver and 0.57 × 559 ≈ 319 MW of electricity to the demand node. To keep an electrical capacity of 500 MW, the capacity would be 500 + 500 / 0.57 ≈ 1377 (m^3/h + MW).

To add a spill option to the reservoir we need to create another unit. This is because just making extra water disappear with the `penalty_down`: 0, will not transfer this water to the downriver node to fulfil its needs. 
This spill unit has to be in entities:

- `unit__inputNode` (*spill_unit*|*reservoir*)
- `unit__outputNode` (*spill_unit*|*downriver*)

It needs to be added to an alternative in the **Entity alternative** table.

And parameters:

- `efficiency`: 1
- `existing`: large enough that the spill is not limited in practice. The example uses 1 000 000 m^3/h, far above any inflow into the reservoir. Do not go much further (such as 1e9): a capacity many orders of magnitude above the system's other flows can make the solve numerically unstable. The peak inflow into the reservoir is a safe size.

The figure shows the scenario *hydro_with_downriver_spill_unit* in the graph view of the Spine database editor. The node *reservoir* and the storage *reservoir* have the same name: the storage is the battery icon linked to the node by `storage__node`.

![Hydro reservoir with downriver](../img/concept/hydro_reservoir_with_downriver.png)

The database also includes an example of a river system with two additional reservoirs and plants. Both of them flow to the reservoir already made in this how to. These two are created the exact same way as above, but with just different values and the relations `unit__outputNode`: (hydro_plant_2| reservoir) and `unit__outputNode`: (hydro_plant_3| reservoir), and their spill units `unit__outputNode`: (spill_unit_2| reservoir) and (spill_unit_3| reservoir) (scenario *river_system*).

In principle you can create as large river systems as you want, but each reservoir adds extra computational burden. Think about the possibility to combine the reservoirs and plants in the system and what information you lose with this approximation.

The figure shows the scenario *river_system* in the graph view.

![River system](../img/concept/hydro_river_system.png)

## How to create a hydro pump storage
**(hydro_reservoir_with_pump.sqlite)**

For a hydro pump storage one needs the following components:

- Demand `node` 
- hydro_plant `unit` with 
- reservoir `node` with its `storage`, 
- hydro_pump `unit` with 
- pump storage `node` with its `storage` 
- a source for external energy (pumped storage plant will lose energy due to charging losses). Wind power plant will be used as a source for external energy.

There are two ways to handle the water to electricity coefficient. Here, we convert the reservoir capacity and inflow to potential energy. 
The inflow should be the energy that can be created from the incoming water of each time step at maximum efficiency [MWh] per time step (on hourly steps, the potential power in MW). In the same way, the existing storage capacity should be the maximum amount of stored energy that the reservoir can hold [MWh].
In this implementation of reservoir hydro power, there is an option to spill water (energy) from the storage so that it does not run through the plant. The simplest way of allowing spilling is setting the downward penalty of the node to 0. This way the energy can disappear from the storage without a cost. The quantity of spilled energy can be seen from the results as the 'downward slack' of the node.

The *reservoir* `node` needs to be added to an alternative in the **Entity alternative** table.

The required parameters of the reservoir node are (node_c and node_t sheets if using Excel input data):

- `node_type`: balance
- `inflow`: Mapping of the incoming water as the potential energy [MWh] per time step (on hourly steps, the potential power in MW)
- `penalty_up`: a large number to prefer not creating energy from nowhere
- `penalty_down`: 0 or a large number (spilling or not)

The storage *reservoir* on that node (`storage__node`, added to the same alternative; storage_c and storage_t sheets) has:

- `storage_method`: *node_is_the_storage*
- `unit_size_energy` and `number_of_existing_storages`: The size of the reservoir as the potential energy [MWh] is their product
- a `storage_binding_method` to set the behaviour on how the storage levels should be managed - for short duration storages *bind_within_timeblock* may be best (a rolling solve uses it as *bind_within_period*) and for seasonal storages it could be best to use *bind_within_solve*. If historical storage level time series are available, it can be beneficial to use *fix_start* in the `storage_start_end_method` together with `storage_solve_horizon_method` *use_reference_value*, which will pick the storage level at the end of each solve from the time series provided as a reference (*storage_state_reference_value*). See [Storage state methods](../reference/storages.md#storage-state-methods) for all the `storage_binding_method` values.

The `unit` is connected to the *reservoir* `node` and the output `node` *nodeA* (unit_c and unit_node_c in excel):

- It needs to be added to an alternative in the **Entity alternative** table.
- The `efficiency` of the unit can be set to 1 as the inflow time series are directly expressed in MWh (using piecewise linear efficiency is naturally possible).
- Set `existing` capacity [MW]
- Create entities `unit__inputNode`: *hydro_plant*|*reservoir* and `unit__outputNode`: *hydro_plant*|*nodeA*.

The figure shows the parameter values of the alternatives *start* and *hydro_plant* (the scenario *hydro*).

![Hydro reservoir for pump](../img/concept/hydro_reservoir_for_pump.png)

Next create the pump_storage. This is the downstream storage from the hydro plant. Again it is a node and a storage of the same name (`storage__node`), both added to an alternative in the **Entity alternative** table, with the same parameters as the reservoir:

- node `node_type`: balance
- node `penalty_up`: a large number to avoid creating energy from nowhere
- node `penalty_down`: 0
- storage `storage_method`: *node_is_the_storage*
- storage `unit_size_energy` and `number_of_existing_storages`: The size of the storage [MWh] is their product. Note that this really represents the mass of the water and it should be converted as the potential of the energy of the reservoir-plant system. So that 1 liter of water has the same energy in both storages.

In this example database, we have both a closed system (scenario *hydro_with_pump_closed_system*) and a river system (scenario *hydro_with_pump*). The difference is that in the closed system the inflow is zero in both reservoir and pump_storage. In river system we have the incoming water for the reservoir as in the reservoir example. In the downstream pump storage, we implement an outflow as the negative inflow representing the minimum amount of water that has to flow out of the system at each timestep to not dry out the river. The `penalty_down` is set as 0 to allow it let more water go when it needs to, otherwise the storages will keep filling up if the incoming water is larger than the minimum outgoing water.

The storage level fixes should be the same in both storages (reservoir and pump storage). Here, on the storages:

- `storage_start_end_method`: *fix_start*
- `storage_state_start`: 0.5
- `storage_binding_method`: *bind_within_timeblock*

This sets the starting storage levels to be 50%. The binding will also constrain the state of the storage at the end of of each timeset to be the same as in the beginning of the timeset.

Then create the pump unit and add it to an alternative in the **Entity alternative** table.

It only needs two parameters:

- `efficiency` = 1, The real efficiency of the pump is set elsewhere, so use 1.0 here. 
- `existing`: The wanted capacity (1000 in the example)

Set the entities as follows:

- `unit__outputNode` for (hydro_plant | nodeA), (hydro_plant | pump_storage ), (hydro_pump | reservoir)
- `unit__inputNode` for (hydro_plant | reservoir), (hydro_pump | pump_storage), (hydro_pump | nodeA)

Your system should look something like this (the scenario *hydro_with_pump* in the graph view; each storage is the battery icon linked to its node of the same name):

![Hydro pump](../img/concept/hydro_pump.png)

Next comes the tricky part of preserving the water and energy as both are represented as generic energy in the model. This is done by setting extra coefficents and constraints to the flows. First the hydro_plant needs to both create the energy for the demand node and pass the mass to the pump_storage. This is done by doubling the efficiency in this example to 2 and setting a extra constraint to force the output flows to both the demand node and the storage to be the same. 

For the hydro plant:

- `efficiency`: 2

Create a new constraint (here *plant_storage_nodeA_split*), add it to an alternative in the **Entity alternative** table and add the parameters: User constraints need the database extension *user constraints* (`user_constraints`), which the example databases have (see [Database extensions](../terminal_workflow.md#database-extensions)).

- `sense`: equal
- `constant`: 0.0

And for the `unit__outputNode` entities:

- (hydro_plant | nodeA) `constraint_flow_coeff` Map: plant_storage_nodeA_split , -1
- (hydro_plant | pump_storage) `constraint_flow_coeff` Map: plant_storage_nodeA_split , 1
- Meaning:
```
flow to pump_storage - flow to nodeA = 0
```

As for the pump storage, we will have to make sure that the same amount of water leaves the pump_storage and enters the reservoir. Also it still should use electricity from the demand node without increasing the amount of water that is moving from storage to another. 
First to prevent the energy from the demand node from increasing the water flow, add a coefficient to the flow between the demand node and the pump.

`unit__inputNode` (hydro_pump|nodeA):

- `conversion_flow_coeff`: 0 (default 1; the example also gives 1 explicitly on (hydro_pump|pump_storage))

This prevents the water amount from increasing as:
```
unit_output_flow = efficiency * (conversion_flow_coeff1 * unit_input_flow1 + conversion_flow_coeff2 * unit_input_flow2)
```
A zero `conversion_flow_coeff` also takes the flow out of the unit's capacity limits, so the pump's electricity use is bounded only by the constraint below. The example also sets `input_share_max` 0.0 on (hydro_pump|nodeA); it has no effect, as `input_share_max` does not apply to an input with `conversion_flow_coeff` 0.
We still have to make the unit to consume electricity even though it does not affect the unit output directly. This is done by setting a new constraint to tie the flows to the pump unit from pump storage and the nodeA. Add a constraint (here *pump_storage_nodeA_fix*), add it to an alternative in the **Entity alternative** table, and add the parameters:

- `sense`: equal
- `constant`: 0.0

And setting parameters for `unit__inputNode`:

- (hydro_pump | nodeA) `constraint_flow_coeff` Map: *pump_storage_nodeA_fix* , 2
- (hydro_pump | pump_storage) `constraint_flow_coeff` Map: *pump_storage_nodeA_fix* , -1

```
2 * flow_from_nodeA - flow_from_pump_storage = 0
```
Note that here the (`constraint_flow_coeff` Map: pump_storage_nodeA_fix , 2) actually sets the efficiency of the pump.
This means that here only half of the electricity used by the pump can be recovered when that amount of water is used by the hydro_plant. (Two units of energy are used to move 1 unit of water_energy)
The `constraint_flow_coeff` for pump_input should therefore be (1/efficiency)

The figures show the parameter values of the alternatives *hydro_pump* and *hydro_pump_closed_system*, and the
`constraint_flow_coeff` map of (hydro_pump|nodeA).

![Hydro pump parameters](../img/concept/hydro_pump_parameters.png)
![Hydro pump relation](../img/concept/hydro_pump_relations.png)
