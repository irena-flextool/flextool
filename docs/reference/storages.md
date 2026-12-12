# Storages

A storage (class `storage`) holds energy over time: a battery, a hydro reservoir, a heat tank. It is linked to
exactly one balance node with `storage__node`, and `storage_method` says how it is modelled:

- *round_trip* (default) - FlexTool charges and discharges the storage from its node itself, with one
  `round_trip_efficiency`: the square root of it is lost on the way in and the square root on the way out (0.81
  gives 0.9 each way). The storage has its own flow capacity, flow costs and, if it needs one, its own `inflow`
  (see [Built-in storage: round_trip](#built-in-storage-round_trip)).
- *separate* - FlexTool charges the storage through a charging unit and discharges it through a discharging unit,
  each with its own size, efficiency and costs: an electrolyser, a hydrogen tank and a fuel cell, or a pumped hydro
  plant with a separate pump and turbine (see [Built-in storage: separate](#built-in-storage-separate)).
- *node_is_the_storage* - the node of `storage__node` holds the storage state. The units and connections
  attached to that node charge and discharge it, and their efficiencies carry the losses. The node keeps its own
  parameters (`inflow`, `penalty_up`, `penalty_down`, `penalty_method`, `unit_of_measure`); a storage's amounts
  are in the node's `unit_of_measure`. Use it for a storage with several inputs or outputs, or with detail the
  built-in method does not have (start-ups, ramps, separate lifetimes).
  Databases of FlexTool 4.7 and older become *node_is_the_storage* storages.

The storage is active only where it has an `entity_alternative` (the class is off by default). A storage on a node
of `node_type` *commodity* or *balance_within_period*, a storage linked to more than one node, and two
*node_is_the_storage* storages on one node stop the run with an error; a storage without an active node is left
out with a warning (W-0313). Databases of FlexTool 4.7 and older are converted when they are opened: each storage
node becomes a storage of the same name on that node (see the CHANGELOG of 4.8.0).

`storage__profile` limits the state with a profile (or a built-in storage's charge or discharge, `profile_target`)
and `group__storage` puts a storage in a group's investment,
retirement and cumulative capacity limits (in MWh; see [Groups](groups.md)). Other group roles come from the
`group__node` of the storage's node: a *node_is_the_storage* storage is its node, and a built-in storage goes with
its node where noted below ("Groups" under [Built-in storage: round_trip](#built-in-storage-round_trip), which
applies to both built-in methods).

## What changed for my storages in 4.8.0

- **Test version only: your 4.7 files stay as they are.** The test version's FlexTool window copies each input
  source `<name>.sqlite` (`<name>.xlsx`) once to `<name>.v85test.sqlite` (`<name>.v85test.xlsx`) next to it and
  works only on the copy (upgrade, editing, runs); its project settings are `settings.v85test.yaml` and its results
  go to `output_parquet.v85test/`, `output_csv.v85test/`, `output_plots.v85test/`, `output_excel.v85test/`, the
  comparison folders with the same mark and `results.v85test.sqlite`, so FlexTool 4.7 keeps using its own files.
  Delete a copy to copy the original again (the log names the file in use). `flextool-assistant` reads the same
  files as the window; command-line runs use the files you name. The test version also converts the storages of
  each database copy into built-in storages where they qualify (the rules of
  [Converting existing storages](#converting-existing-storages)), once, right after it upgrades the copy: the log
  and the Execution window list the converted storages and, for each other storage, why it was not converted; the
  full report is `<name>.v85test.flatten_storages.txt` beside the copy. A copy that another program keeps busy is
  converted at the next refresh. Excel copies (`<name>.v85test.xlsx`) are not converted. The test version keeps no
  `.v84.bak` of its copies: the original is the copy from before the upgrade.
- **Your database is upgraded when it is opened, and the original is kept.** FlexTool keeps the file as it was as
  `<name>.v84.bak` beside it (e.g. `input.sqlite.v84.bak`; an older database gets its own version number), which
  FlexTool 4.7 can still open. An existing copy is never overwritten. An Excel workbook is kept as
  `<stem>.v<version>.bak.xlsx`.
- **Each storage node becomes a storage of the same name** with `storage_method` *node_is_the_storage*, on the
  same node, and the model is the same. The storage parameters move from the node to the storage: `existing` and
  `virtual_unitsize` become `number_of_existing_storages` and `unit_size_energy`, `invest_cost` and `fixed_cost`
  become `invest_cost_energy` and `fixed_cost_energy`, and state profiles become `storage__profile`. Where old
  data give a storage sizes that no single pair can reproduce in every scenario, the upgrade prints the storage and
  the scenarios.
- **The storage results are in the `storage_*` tables** (`storage_state__dt`, `storage_capacity__d`, ...) and
  under the **Storages** group of the result viewer (the capacities under **Capacities**), keyed by the storage's
  name; the node tables keep the node's balance. Plot settings of your own that name a removed node table get warning W-0407.
- **Results of FlexTool 4.7 are not plotted.** The result viewer, the comparison and the AI assistant refuse result
  folders of an earlier FlexTool: run the scenarios again (the model is the same, so are the results).
- **A new storage is *round_trip* by default.** A storage you add yourself and charge with your own units or
  connections needs `storage_method` *node_is_the_storage*.
- **To try the built-in methods,** accept the FlexTool window's offer after the upgrade, or run
  `flextool-flatten-storages` on your database (it writes a converted copy and a report and never changes your file;
  see [Converting existing storages](#converting-existing-storages)), or add a new storage with *round_trip* or
  *separate*. The example database has two scenarios with built-in storages: *wind_battery_round_trip* (a 400 MWh,
  100 MW battery, `round_trip_efficiency` 0.9025) and *wind_hydrogen_separate* (a hydrogen tank in kg with an
  electrolyser and a fuel cell); see [How to add a built-in battery](../how_to/storage_hydro.md#how-to-add-a-built-in-battery-round_trip-and-size-it).

## Size of the storage

- `unit_size_energy` - [MWh] Energy capacity of one unit of the storage (in the storage's unit of measure: see
  [Unit of measure of a built-in storage](#unit-of-measure-of-a-built-in-storage)). Required, above 0. Constant.
- `number_of_existing_storages` - [count] Number of existing units: the existing capacity is
  `number_of_existing_storages` × `unit_size_energy`. Default 0. Constant or period: a constant is aged and ends at its end of
  life, a period map is the count of each period (a schedule that lifetime and age never end; it must give every period of
  each solve; a built-in storage's flow capacity follows the same count), see [lifetime, age and end of life](units.md#lifetime-age-and-end-of-life). Investments and retirements are
  continuous, in units of `unit_size_energy`; their limits and costs are per MWh (kWh).
- `storage_method` - see above.

## Built-in storage: round_trip

A *round_trip* storage S on node X is modelled as an internal node `S|state` that holds the state and an internal
connection `S|flow` between X and `S|state`. These names may appear in logs; the result tables show only the
storage. A user node, unit or connection may not have one of these names.

**Results.** Besides the tables of every storage (state, energy capacity, costs), a *round_trip* storage has its
flows in `storage_flow__dt` / `storage_flow__d` (*charge* into the storage, *discharge* into its node, *charge_loss*
and *discharge_loss*, *self_discharge*), its flow capacity in `storage_flow_capacity__d` (part *flow*) and the
slack of its `inflow` in `slack__upward__storage__dt` / `slack__downward__storage__dt`. Its flow-side costs are in its rows of
`cost_storage_*`. Its node's balance shows it as *From storages* / *To storages*, a node group's dispatch as
*from_storage* / *to_storage*. The result viewer plots its flows at its node in *Storage flows* (group Flows;
discharge positive, charging negative) and its flow capacity in *Storage flow capacity* (group Capacities). See [Storage results](../results.md#storage-results).

**Sizes.** A *round_trip* storage has two sizes, both required:

- `unit_size_energy` - [MWh] energy capacity of one unit.
- `unit_size_flow` - [MW] flow capacity of one unit, measured after the efficiency, at the output of each
  direction (as a unit is measured at its output and a connection at its receiving end): the largest charge into
  the storage and the largest discharge into the node, in the storage's unit of measure. The losses come on top:
  charging at full power draws `unit_size_flow` / √`round_trip_efficiency` from the node, and discharging at full
  power takes as much more from the storage. A time-varying `round_trip_efficiency` changes only these draws, not
  the flow capacity.

For example, a battery with `unit_size_energy` 400 MWh, `unit_size_flow` 100 MW and `round_trip_efficiency`
0.9025 (0.95 each way):

- discharging at full power, 100 MW reaches the node and 100 / 0.95 ≈ 105.3 MW leaves the storage, so a full
  battery is empty after 400 / 105.3 ≈ 3.8 hours, not 4;
- charging at full power puts 100 MW into the storage and draws ≈ 105.3 MW from the node, so an empty battery is
  full after 4 hours.

The time a full storage lasts at full power is `unit_size_energy` × √`round_trip_efficiency` / `unit_size_flow`.
With a `round_trip_efficiency` that varies in time, the 100 MW stays and only the 105.3 MW drawn changes with it.

`number_of_existing_storages` counts units of both sizes.

**Parameters of round_trip** (also see the state methods below, which apply to both methods):

- `round_trip_efficiency` - [-] share of the energy charged from the node that comes back to the node. Above 0, at
  most 1. Default 1. Constant, period, time or period+time.
- `charge_discharge_method` - how charging and discharging share the flow capacity:
    - *combined_limit* (default): charge + discharge ≤ the flow capacity in each step, so the storage cannot burn
      energy by charging and discharging at full power at once;
    - *simultaneous_allowed*: each up to the flow capacity (as a *regular* connection). When surplus energy has a
      negative value, the model may charge and discharge at once to burn it through the losses;
    - *exclusive_mip*: never both in one step (one integer variable per step, as a connection's *exclusive_mip* method;
      `reduce_unit_detail_method` *integers* relaxes it);
    - *charge_only*: no discharge (e.g. an EV fleet without vehicle-to-grid);
    - *discharge_only*: no charge (e.g. a reservoir with natural `inflow` and no pump).

    A *simultaneous_allowed* storage with `round_trip_efficiency` 1 and no variable cost (`other_operational_cost`
    absent or 0, or `other_operational_cost_method` *none*) needs only one flow, positive when charging and
    negative when discharging: FlexTool then uses one signed flow variable internally (as a
    *no_losses_no_variable_cost* connection), a smaller model with the same results. *combined_limit* and
    *exclusive_mip* keep their two flows, since they limit charging and discharging together (a non-synchronous
    limit counts each direction).
- `availability_flow` - [-] share of the flow capacity usable in each step (e.g. the connected share of an EV
  fleet). Default 1. Constant, period, time or period+time.
- `invest_cost_flow` [CUR/kW], `fixed_cost_flow` [CUR/kW/a] - costs of the flow capacity, beside
  `invest_cost_energy` and `fixed_cost_energy`. Constant or period.
- `other_operational_cost` - [CUR/MWh] variable cost of the flows `other_operational_cost_method` names: charge
  measured into the storage, discharge measured after the discharge losses. Constant, period, time or period+time.
- `other_operational_cost_method` - *discharge_only* (default), *charge_only*, *both_directions* or *none*. A cost
  on a direction the storage does not have (e.g. *discharge_only* with `charge_discharge_method` *charge_only*)
  gives warning W-0315.
- `inflow` - [MWh] per time step, energy flowing into the storage itself (a reservoir's natural inflow; negative is
  outflow). Constant, time or stochastic time. The scaling methods of node inflow are not available.
- `penalty_down` - [CUR/MWh] cost of spilling positive `inflow`. Default 0. `penalty_up` - [CUR/MWh] cost of
  negative `inflow` left unserved. Default 10000. A storage without `inflow` has neither slack: its node keeps the
  model feasible. A storage with only positive inflow can only spill, one with only negative inflow can only leave
  it unserved.
- `is_non_synchronous` - [yes/no] whether the discharge counts as non-synchronous in the non-synchronous limits of
  the groups of the storage's node. Default no.

`node_is_the_storage` takes none of these parameters (an error names them). `charge_discharge_method`,
`availability_flow`, `other_operational_cost` and its method, `inflow`, the penalties and `is_non_synchronous` mean
the same for *separate* (below).

**Investment and retirement.** The energy part is priced by `invest_cost_energy` and `fixed_cost_energy`, the flow
part by `invest_cost_flow` and `fixed_cost_flow`. The invest costs decide whether the parts are invested together:

- without `invest_cost_energy`, the storage is one plant: energy and flow are invested and retired together (one
  decision, in the ratio of the unit sizes), priced by the flow costs (and `fixed_cost_energy` if given);
- with `invest_cost_energy` and without `invest_cost_flow`, the flow follows the energy in the same way;
- with both invest costs, each part is invested on its own (e.g. a flow battery whose tanks and stacks are sized
  on their own), and the model may then retire each on its own.

`tie_energy_power_ratio_method` overrides this rule: *tie_by_unit_size* invests and retires energy and flow
together in the ratio of the unit sizes even when both parts have an invest cost (each cost then applies to its own
part: a unit of 100 MWh and 25 MW costs 100 × `invest_cost_energy` + 25 × `invest_cost_flow`); *not_tied* invests
each part on its own even without an invest cost on it (a part without one is then built at no investment cost,
paying only its fixed cost). Fixed costs do not decide: each part pays its own fixed cost on its own capacity. Note
W-0314 says which applies.
The investment, retirement and cumulative limits count the energy capacity (MWh); the flow capacity has no limits
of its own, but user constraints can bound it: `constraint_flow_capacity_coeff` (in service),
`constraint_flow_invested_capacity_coeff` (coming online) and `constraint_flow_retired_capacity_coeff` (retired) put
the flow capacity in a constraint, as `constraint_capacity_coeff` and its siblings put the energy capacity there. For
a duration between 2 and 8 hours of a storage invested part by part, give two constraints with `constant` 0,
*dur_max* (*less_than*) and *dur_min* (*greater_than*), with `constraint_capacity_coeff` {dur_max: 1, dur_min: 1}
and `constraint_flow_capacity_coeff` {dur_max: -8, dur_min: -2}: energy − 8 × flow ≤ 0 and energy − 2 × flow ≥ 0. A
*less_than* constraint with only `constraint_flow_capacity_coeff` 1 and `constant` 50 caps the flow capacity at
50 MW. In a storage with its own `unit_of_measure` the flow coefficients are per storage unit per hour, as
`unit_size_flow`. One lifecycle (lifetime, discount rate, lead time, age) covers the whole storage;
`life_extension_years` needs energy and flow invested together.

**Groups.** The storage counts in the non-synchronous limits of its node's groups (with `is_non_synchronous`).
It provides reserves at its node with `reserve__upDown__storage__node` (see [Reserves](reserves.md#reserve-provision-by-storages)). In the capacity margin of its node's groups it counts by its flows,
as a storage node behind a unit or a connection does: its discharge into the node helps cover the demand and its
charging draw adds to it; its capacity does not count (it can only discharge what it holds). `group__storage` puts
it in investment limits. Where a group places its nodes in the model's structure, the storage goes with its node:
in a group with `include_stochastics` its storage use is tied across the forecasts like that of a storage node in the
group (and a stochastic `inflow` is read per forecast), in a group with `new_stepduration` its state and its charge
and discharge take the group's coarse step, and in a decomposition region (`decomposition_method`) it is solved in
its node's region (or in the Benders master with a master-hosted node). Every other role of the group (CO2,
inertia, reserves, capacity margin, the group `transfer_method`, investment limits) sees only its node. In the
representative-period selection the storage's `inflow` counts as the inflow of a storage node in its node's groups.

## Built-in storage: separate

A *separate* storage S on node X is modelled as an internal node `S|state` that holds the state, an internal unit
`S|charge` from X to `S|state` and an internal unit `S|discharge` from `S|state` to X. These names may appear in
logs; the result tables show only the storage. A user node, unit or connection may not have one of these names.
Use it when charging and discharging are different machines with their own size, efficiency or costs.

**Sizes.** A *separate* storage has three sizes. Like any unit, each machine is measured at its output, after its
efficiency:

- `unit_size_energy` - [MWh] energy capacity of one unit. Required.
- `unit_size_charge` - [MW] charging capacity of one unit: the largest charge into the storage. Charging at full
  power draws `unit_size_charge` / `charge_efficiency` from the node. Required unless `charge_discharge_method` is
  *discharge_only*.
- `unit_size_discharge` - [MW] discharging capacity of one unit: the largest discharge into the node. Discharging at
  full power takes `unit_size_discharge` / `discharge_efficiency` from the storage. Required unless
  `charge_discharge_method` is *charge_only*.

A time-varying efficiency changes only the draw, not the capacity. For example, a storage with `unit_size_energy`
100 MWh, `unit_size_charge` 20 MW, `unit_size_discharge` 15 MW, `charge_efficiency` 0.8 and `discharge_efficiency`
0.75:

- charging at full power puts 20 MW into the storage and draws 20 / 0.8 = 25 MW from the node;
- discharging at full power gives 15 MW to the node and takes 15 / 0.75 = 20 MW from the storage, so a full storage
  is empty after 100 / 20 = 5 hours;
- with a `discharge_efficiency` of 0.5 in some step, the storage still gives 15 MW to the node there, and takes
  30 MW from the storage.

`number_of_existing_storages` counts units of all three sizes. A size for a direction the storage does not have
(`unit_size_discharge` on a *charge_only* storage) is an error.

**Parameters of separate** (beside the shared ones listed under round_trip):

- `charge_efficiency`, `discharge_efficiency` - [-] the share of the energy that gets through when charging (into
  the storage) and when discharging (into the node). Above 0, at most 1. Constant, period, time or period+time.
  Without them, the square root of `round_trip_efficiency` each way, or 1 without that either. Giving
  `round_trip_efficiency` together with one of them is an error.
- `invest_cost_charge`, `invest_cost_discharge` [CUR/kW], `fixed_cost_charge`, `fixed_cost_discharge` [CUR/kW/a] -
  costs of the charging and discharging capacity, per kW of each machine's output. Constant or period.
- `charge_discharge_method` - as for round_trip, with the two machines:
    - *combined_limit* (default): charge / charging unit size + discharge / discharging unit size ≤ the number of
      units in each step: the two machines share their running time, as one machine that runs either way would
      (see below for machines invested on their own);
    - *simultaneous_allowed*: each machine up to its own capacity, for example an electrolyser and a fuel cell
      that may run at the same time;
    - *exclusive_mip*: never both machines in one step (one integer variable per step; `reduce_unit_detail_method`
      *integers* relaxes it to *simultaneous_allowed*);
    - *charge_only* / *discharge_only*: only the charging or only the discharging machine.
- `other_operational_cost` - [CUR/MWh] paid on the charge into the storage or the discharge into the node (by
  `other_operational_cost_method`), like the output cost of a unit.
- `is_non_synchronous` - the discharging machine's output to the node counts as non-synchronous.

*round_trip* parameters (`unit_size_flow`, `invest_cost_flow`, `fixed_cost_flow`, the `constraint_flow_…`
coefficients) on a *separate* storage, and *separate* ones on a *round_trip* storage, are errors.

**Investment and retirement.** Each machine is a part of its own, beside the energy part:

- without `invest_cost_energy`, the storage is one plant: energy, charging and discharging are invested and retired
  together, in the ratio of the unit sizes, priced by the charge and discharge costs;
- with `invest_cost_energy`, a machine with its own invest cost (`invest_cost_charge` or `invest_cost_discharge`)
  is invested and retired on its own; one without follows the energy.

`tie_energy_power_ratio_method` overrides this rule for all parts, as for round_trip: *tie_by_unit_size* ties both
machines to the energy whatever costs are given, *not_tied* invests each on its own. User constraints bound the
machines with `constraint_charge_capacity_coeff`, `constraint_charge_invested_capacity_coeff`,
`constraint_charge_retired_capacity_coeff` and the three `constraint_discharge_…` versions (the charging capacity
measured into the storage, the discharging capacity at the node). Note W-0314 names each part. *combined_limit* counts both machines in one number of units, which holds while that
number cannot change between them: without investment and retirement (both machines have
`number_of_existing_storages`) or with both machines invested together with the energy. When a machine is invested
on its own, the limit is left out and the storage charges and discharges as *simultaneous_allowed* (note W-0316);
charging and discharging at once only loses energy, so the model rarely does it, and *exclusive_mip* forbids it.
`life_extension_years` needs every part invested together.

**Results** as for round_trip: the storage's flows (*charge* is the charging machine's output into the storage,
*discharge* the discharging machine's output into the node, the losses each way), its flow capacity by part
(*charge* and *discharge*) and its costs, both machines included, are under the storage's name.

**Groups** as for round_trip: the storage goes with its node where a group places its nodes in the model's
structure (stochastics, coarse step, decomposition region); the two machines are in no group of their own.

## Unit of measure of a built-in storage

A *round_trip* or *separate* storage may be measured in its own unit, for example a hydrogen tank in kg on an
electricity node in MWh:

- `unit_of_measure` - [text] the unit of the storage's amounts (default: its node's). A label, as on a node.
- `unit_conversion` - [node unit per storage unit] how many node units one storage unit is, e.g. 0.0333 MWh/kg
  (the lower heating value of hydrogen, 33.3 kWh/kg). Lossless: the efficiencies stay dimensionless losses. Needed
  only when the units differ; default 1. Above 0, constant. A storage whose `unit_of_measure` differs from its
  node's without a `unit_conversion` gets warning W-0317 (one storage unit is then one node unit); so does a
  storage with a `unit_conversion` other than 1 but no `unit_of_measure` (its results would be labelled in its
  node's unit).

In the storage's unit are `unit_size_energy`, `inflow`, the investment, retirement and cumulative limits, the
storage state and the per-kWh costs (per 0.001 of the storage's unit); `penalty_up`, `penalty_down`,
`storage_state_reference_price` and `other_operational_cost` are per storage unit (for a *separate* storage's
discharge too: per storage unit of the discharge, `other_operational_cost` / `unit_conversion` per node unit). The flow sizes are measured
where they arrive (see the sizes above):

- *round_trip*: `unit_size_flow` is in the storage's unit per hour, as the charge into the storage and as the
  discharge into the node (that is `unit_size_flow` × `unit_conversion` node units); `invest_cost_flow` and
  `fixed_cost_flow` are per kW (0.001) of the storage's unit per hour.
- *separate*: `unit_size_charge` and its costs are in the storage's unit, `unit_size_discharge` and its costs in the
  node's. Charging c storage units draws c × `unit_conversion` / `charge_efficiency` from the node; discharging d
  node units takes d / (`discharge_efficiency` × `unit_conversion`) from the storage.

For example, a hydrogen storage of 10 kg on an electricity node, `unit_conversion` 0.0333 MWh/kg,
`charge_efficiency` 0.7 and `discharge_efficiency` 0.5: an electrolyser of `unit_size_charge` 1 kg/h draws
0.0333 / 0.7 = 0.0476 MW (47.6 kW) from the node; a fuel cell of `unit_size_discharge` 0.0167 MW (16.7 kW) takes
0.0167 / (0.5 × 0.0333) = 1 kg/h from the storage.

**Results** are in the unit where each quantity is measured: the state, the energy capacity, the slacks, the
*charge*, the *self_discharge*, the charging capacity (and the *round_trip* flow capacity) and the *discharge_loss*
(taken from the storage) in the storage's unit; the *discharge*, the discharging capacity and the *charge_loss*
(drawn from the node) in the node's unit. The column and row labels (and `units.csv`) say which; the node's
*From storages* / *To storages* are in the node's unit.

A group's investment, retirement and cumulative capacity limits (`group__storage`) count each storage in its own
unit, for both methods. A limit over members in different units adds them up as one number: warning W-0107. A *node_is_the_storage* storage is in its node's unit: a
`unit_conversion`, or a `unit_of_measure` other than its node's, is an error.

## Converting existing storages

Databases of FlexTool 4.7 and older have only *node_is_the_storage* storages: a storage node X and the connection or
units that charge and discharge it from a node Y. Many of them are exactly what a built-in storage builds
internally. The command `flextool-flatten-storages <database>` converts them:

```
flextool-flatten-storages my_model.sqlite                       # every storage that qualifies
flextool-flatten-storages my_model.sqlite --storages battery --dry-run
flextool-flatten-storages h2.sqlite --unit-conversion h2_tank=0.0333
flextool-flatten-storages my_model.sqlite --rename battery_node=battery
```

**From the FlexTool window.** When the window upgrades a database from FlexTool 4.7 or older and some of its
storages would convert, it asks once: "N storages can be converted to built-in storages", listing them with their
method and node. **Show report** shows the report described below (and comes back to the question). **Convert**
converts that database itself, by exactly these rules, in one step (one database transaction), so the database is
either as it was or fully converted; when another program (a database editor, a run) saves to it at that moment,
nothing is converted and the window says so. The report is written
beside it (`<name>.flatten_storages.txt`), and the copy kept before the upgrade (`<name>.sqlite.v84.bak`) stays as
it is, so you can go back to it. **Not now** leaves the database as it is; the window does not ask again (the
database is current from then on), and the command below still converts it. Frozen databases are never offered.

**From the command line.** The database you give is never changed. The command writes a converted copy (`my_model_flattened.sqlite`, or
`--output`; an existing file is never overwritten) only when a storage converts. It also writes a report beside the
copy (`.flatten_storages.txt`; `.flatten_storages.json` for tools): each converted storage with every value it
wrote, and why each other storage was not converted. It starts with a summary line per converted storage: the old
storage node, the storage and the node it is on now. An older database is upgraded in the copy first.

The upgrade from FlexTool 4.7 gives each storage the name of its storage node. `--rename OLD=NEW` (repeatable)
gives a converted storage a new name in the copy, for example `battery_node` → `battery`; its internal parts then
take the new name (`battery|state`). OLD must be a storage that converts in this run, and the new name must not be
another storage's, must have no `|` and no surrounding spaces, and its internal names must not be a node, unit or
connection of the copy; otherwise the command stops without writing anything.

What converts (in every scenario where the storage is active):

- *round_trip*: exactly one connection between X and Y.
- *separate*: a charging unit Y → X and / or a discharging unit X → Y, each with one input, one output and a
  constant efficiency. With one unit, the storage is *charge_only* or *discharge_only*.
- Nothing else uses X or the connection or units: no other unit or connection, no commodity, no flow group, no
  reserve at X. Y is a balance node, and no other storage on X or Y is active in a scenario where this one is
  (a chain of storages is not converted).
- The storage, node X and the connection or units are active in the same scenarios, and Y wherever the storage is.

Node X and the connection or units are removed. The storage moves to Y with the values below, written in the same
alternatives as the old values. Each scenario is then checked: the converted storage must give exactly the old
model. One scenario that cannot be written this way keeps the storage as it is, and the report names it.

| Old | Built-in storage |
|---|---|
| connection `efficiency` e | `round_trip_efficiency` e² |
| `transfer_method` *regular*, *variable_cost_only* / *exclusive_mip* | `charge_discharge_method` *simultaneous_allowed* / *exclusive_mip* |
| *unidirectional* from X / into X | *discharge_only* / *charge_only* |
| *no_losses_no_variable_cost* | *simultaneous_allowed* with `round_trip_efficiency` 1 (the same signed flow) |
| unit `efficiency` | `charge_efficiency` / `discharge_efficiency` |
| `availability` | `availability_flow` (two units: the same value) |
| `other_operational_cost` | `other_operational_cost`, with `other_operational_cost_method` for the directions that paid it (two units: the same cost) |
| `is_DC`; the discharging unit's `is_non_synchronous` | `is_non_synchronous` |
| unit size and existing capacity | `unit_size_flow` / `unit_size_charge` / `unit_size_discharge`, so that `number_of_existing_storages` × size is the old existing capacity |
| `invest_cost`, `fixed_cost` | `invest_cost_flow`, `fixed_cost_flow` (or `_charge` / `_discharge`).  A storage that may invest or retire gets an explicit invest cost on every part (0 where none was given), so that its parts are still invested on their own (unless a tie constraint ties them, below) |
| a user constraint invested power = h × invested energy | `tie_energy_power_ratio_method` *tie_by_unit_size* with `unit_size_flow` (or `_charge` / `_discharge`) = h × `unit_size_energy`; the constraint is removed (below) |
| `constraint_flow_coeff` | `constraint_charge_coeff` / `constraint_discharge_coeff` |
| the connection's or a unit's `constraint_capacity_coeff`, `constraint_invested_capacity_coeff`, `constraint_retired_capacity_coeff` | `constraint_flow_capacity_coeff`, `constraint_flow_invested_capacity_coeff`, `constraint_flow_retired_capacity_coeff` (or the `constraint_charge_…` / `constraint_discharge_…` ones); a tie constraint's entry goes with the tie (below) |
| a one-way connection's or a unit's output profile | `storage__profile` with `profile_target` *charge* / *discharge* |
| reserve of the connection or of both units at Y | `reserve__upDown__storage__node` |
| X's `inflow`, `penalty_up`, `penalty_down` | the storage's (the node defaults 10 000 written where needed; no `inflow` under `inflow_method` *no_inflow*) |
| X in a group | the same structural group as Y (stochastics, `new_stepduration`, decomposition); `group__storage` for investment limits; output-only groups (their outputs change) |

These stop the conversion: any other parameter of X, the connection or the units, except at its default value.
That includes start-ups, minimum load, ramps, delay, `life_extension_years` (on the storage or its parts), and a
lifetime or other lifecycle value that differs from the storage's. These also stop it:

- an investment, retirement or cumulative capacity limit of the connection or a unit (`invest_max_period`,
  `invest_max_total`, `retire_max_period`, `cumulative_max_capacity` and their minimum counterparts) that its
  `invest_method` reads, unless a tie constraint ties the part's investment to the energy's (below): the limit
  counts the flow capacity [MW], while the storage's parameter of the same name counts the energy capacity [MWh],
  and a built-in storage's flow capacity has no limits of its own. A limit the old model did not use (its
  `invest_method` does not read it, for example `invest_max_period` without a *period* method, or a maximum of
  `inf` or a minimum of 0) does not stop the conversion: it is left out, and the report names it;

- a profile on both directions of a connection;
- a reserve on only one of two units;
- different unit sizes in different scenarios;
- X in a group with any other role (a reserve requirement, capacity margin, non-synchronous or CO2 limits ...);
- an efficiency above 1 between nodes in the same unit (a unit conversion: give X its `unit_of_measure`);
- a node X with `penalty_method` *off* and an `inflow` (the built-in storage would get a slack the old model did not
  have).

**Tie constraints.** FlexTool 2 databases (through the importer) and many 4.7 models tie the invested power to the
invested energy with a user constraint: *equal*, `constant` 0, `constraint_invested_capacity_coeff` 1 on the
connection (or the discharging unit) and −h on the storage, so that the power is h × the energy. The importer also
ties the charging unit to the discharging unit the same way. The command turns these into
`tie_energy_power_ratio_method` *tie_by_unit_size*: each part's unit size becomes h × `unit_size_energy`, the
constraints and the storage's coefficients for them are removed, and the invest costs stay on their parts. It does
so only when it is exactly the same model: each such constraint has these two terms and nothing else, every part is
tied to the energy, h is the same in every scenario, the storage cannot retire (the old constraint tied only the
investment), and a part with existing capacity already has that ratio to the existing energy. Otherwise the report
says why and the storage is left as it is.

With a tie, the part's investment is r × the energy's in every period, so an investment limit of the part
(`invest_max_period`, `invest_min_period`, `invest_max_total`, `invest_min_total`) that its `invest_method` reads is
the energy limit F / r. It is written as the storage's limit of the same name, combined with the storage's own value
of the same alternative: the smaller maximum, the larger minimum, period by period for a period map. For example,
with power = 0.5 × energy, a connection's `invest_max_period` 15 MW is 30 MWh, and a storage's own 20 MWh stays.
The storage's `invest_method` must read that limit. A storage or a part whose `invest_method` reads a maximum it does not have is an input error of the old model and is not converted. When the two values are in different alternatives and no
alternative can give their combination in every scenario, the report names the scenario and the storage is left as
it is.

Three things are reported but do not stop the conversion:

- *Slack.* A storage node with `penalty_method` *regular* (the default) can add energy at `penalty_up` and dump it at
  `penalty_down`. A built-in storage has no slack without `inflow`, and with `inflow` only the side the inflow needs
  (the spill for a positive inflow). The report names the slack that is dropped: the results change only if the old
  model used it.
- *Unit of measure.* A *separate* storage in another unit than its node (a hydrogen tank in kg) needs
  `--unit-conversion STORAGE=c` (node units per storage unit). The old efficiencies give the model for every c, and
  the report gives the range of c that keeps both efficiencies at or below 1. c only decides how the losses are
  split between charging and discharging in the results. A *round_trip* storage whose node X has another unit than
  Y is not converted.
- *Penalties.* A storage with `inflow` gets its node's `penalty_up` and `penalty_down`, written where they differ
  from the storage's defaults (a node's `penalty_down` defaults to 10 000, a storage's to 0). The report names each
  penalty carried over that differs from the storage's default, so you can check that the spill should cost that.

In the converted copy the storage reports like every built-in storage: charge, discharge, losses and the flow
capacity are in the storage tables, and the connection or units and node X leave the connection, unit and node
tables. Node Y shows the storage under *From / To storages*. Plot or colour settings that name the removed entities
need editing by hand. Logs may name the internal parts, for example `battery|state` and `battery|flow`.

## Investment and data for storages

- `invest_method` - Whether the storage may invest and retire: either *not_allowed* or then a combination of 
    - *invest* and/or *retire* 
    - investment limits for each *period* and/or for all periods (*total*) or *no_limit*. A *period* method needs `invest_max_period` (and `retire_max_period` when it retires), a *total* method `invest_max_total` (and `retire_max_total`): 0 forbids, `inf` sets no limit, and a missing one stops the run with an input error naming it. The minimums are optional
    - *cumulative_limits* considers investments, retirements and existing together, requires `cumulative_max_capacity` and/or `cumulative_min_capacity` (one is enough, the other side then has no limit; neither stops the run with an input error)
    - the limits count the energy capacity (MWh). A built-in storage's flow capacity invests and retires under the same method and has no limits of its own (see `tie_energy_power_ratio_method`)
    - any method other than *not_allowed* offers storage investment (retirement) in every investment period, also without `invest_cost_energy` (`net_salvage_value`) or where it is 0: that capacity has no annuity, its `fixed_cost_energy` still counts. To forbid investment in a period, use a *period* method (*invest_period*, *invest_period_total* and their *invest_retire_* forms) and set `invest_max_period` 0 for it: the other methods do not use `invest_max_period`. A 0 in an `invest_cost_energy` map does not forbid it.
- `invest_cost_energy` - [CUR/kWh] Overnight investment cost of new storage capacity. It is annualized over `payback_time` with `discount_rate`; with `lifetime_method` *reinvest_choice* or *no_reinvestment* that annuity is spread evenly over `lifetime_technical` and paid for each year the storage capacity is in service (with *reinvest_automatic*: each replacement at the `invest_cost_energy` of the period it comes online, for its years in service). Construction time costs with their interest must be included here. Constant or period: the value of the period when the storage capacity is built (comes online) is used. A built-in storage's flow capacity has its own invest cost (`invest_cost_flow`, or `invest_cost_charge` and `invest_cost_discharge`).
- `tie_energy_power_ratio_method` - (built-in) *tie_by_unit_size* or *not_tied*: whether the energy and flow capacities are invested and retired together in the ratio of the unit sizes, or each on its own, whatever invest costs are given. No value: the invest costs decide (see [round_trip](#built-in-storage-round_trip) and [separate](#built-in-storage-separate)). Note W-0314 says which applies.
- `net_salvage_value` - [CUR/kWh] Net salvage value of the storage: scrap value minus decommissioning cost. An income when positive. A retirement receives it in full at the start of the retirement period (the investment is sunk; not for a period map of `number_of_existing_storages`, which has no salvage value); the value at the end of life is a level yearly credit that lowers the yearly price of storage kept to its end of life (see [retirements](units.md#retirements)). A period map can express a resale value that falls with time. Constant or period: the value of the period the salvage happens in.
- `life_extension_cost` - [CUR/kWh] One-off cost of keeping storage capacity in service for `life_extension_years` beyond the end of its `lifetime_technical`, paid when the extension starts. Only with `lifetime_method` *reinvest_choice* or *no_reinvestment*. The model decides how much of the storage capacity still in service at its end of life to extend (see [life extension](units.md#life-extension)). Needs `life_extension_years`; no `invest_method` is needed. Constant or period: the value of the period the extension starts in.
- `life_extension_years` - [years] How long storage capacity can be kept in service beyond the end of its `lifetime_technical` for `life_extension_cost`; the extended end of life is rounded by `end_of_life_method`. Needs `life_extension_cost`. Must be above 0. Constant or period: the value of the period the extension starts in.
- `lifetime_method` - What happens when storage capacity reaches the end of its `lifetime_technical`, as for units: *reinvest_automatic* replaces it, without a model choice, by a new plant at the values of the period the replacement comes online, to the end of the horizon; *reinvest_choice* (default) retires it and the model decides how much new storage to build; *no_reinvestment* retires it and allows investment only during the first technical lifetime from the model start. See [lifetime, age and end of life](units.md#lifetime-age-and-end-of-life).
- `lifetime_technical` - [years] Technical lifetime: how long the storage capacity operates, from its start of operation (a constant `number_of_existing_storages`: from the model start minus its age; a period map is a schedule it never ends). Without it the storage capacity never reaches an end of life, whatever the `lifetime_method`. Its end is rounded to a period start by `end_of_life_method`. Without `payback_time`, `invest_cost_energy` (and a built-in storage's flow invest costs) is annualized over it. A built-in storage's flow capacity has the same lifetime. Constant or period: the value of the period the capacity comes online.
- `payback_time` - [years] Years over which `invest_cost_energy` (and a built-in storage's flow invest costs) is annualized with `discount_rate`; it sets only the size of the level yearly price the storage pays over its `lifetime_technical` (see [discount calculations](units.md#discount-calculations)). No value: `lifetime_technical`. Constant or period.
- `age_at_model_start` - [years] or `build_year` - [year] (with the `model` parameter `start_year`): the age of the existing storage at the model start, which shortens its remaining life. Only for a constant `number_of_existing_storages` (not used with a period map, warning W-0596). Give one, not both. Constant.
- `end_of_life_method` - How an end of life inside a period is rounded to a period start: *closest_seam* (default), *previous_seam* (for capacity-adequacy studies) or *next_seam*, as for units.
- `construction_lead_time` - [years] Time from the investment decision until the storage capacity starts to operate. The start is rounded to the start of a period (see `construction_lead_time_method`). Investments whose rounded start is after the end of the solve or the model horizon are not offered, with a warning. Constant or period. Default 0. See [construction lead time](../how_to/investment.md#how-to-make-investments-storageunit).
- `construction_lead_time_method` - How the start of operation (decision year plus `construction_lead_time`) is rounded to the start of a period: *immediate* (no lead time, the storage capacity operates from the decision period), *closest_seam* (the nearest period start; a tie goes to the later one), *previous_seam* (the period start before), *next_seam* (the period start after). Without a value: *immediate* when there is no lead time, else *closest_seam*.
- `discount_rate` - [e.g. 0.05 equals 5%] Discount rate for investments (WACC). Reflects the financing cost and risk for this technology. In the same terms as the cost inputs: a real rate for inputs in real prices, a nominal rate for nominal inputs. Not the model's `social_discount_rate`, which weighs costs over time. Constant or period.
- `invest_max_total` - [MWh] Largest allowed total storage investment over all solves. Every investment decision counts, also reinvestments and investments that are no longer in service; retirements and existing capacity do not reduce it (to limit the capacity in service, use `cumulative_max_capacity`). Constant.
- `invest_max_period` - [MWh] Largest allowed storage capacity coming online in each period. Existing capacity and retirements do not change it. With a construction lead time, the investment is decided earlier. Constant or period. A period map must give a value for every period in which capacity of the solve comes online: its investment periods, or with a construction lead time the periods the investments start to operate in (a missing period is an error). `inf` means no limit in that period (a constant `inf`: in no period): the per-period row is left out and the investment there is bounded as with an *invest_no_limit* method (by the model's `max_flow_for_unconstrained_variables`). A very large finite number is used as a limit and makes the solve numerically unstable; FlexTool warns about a value of 1e15 or more. `-inf` is an error.
- `invest_min_total` - [MWh] Smallest required total storage investment over all solves, counted as for `invest_max_total`. Constant.
- `invest_min_period` - [MWh] Smallest required storage capacity coming online in each period, counted as for `invest_max_period`. Constant or period. A period map must give a value for every period in which capacity of the solve comes online: its investment periods, or with a construction lead time the periods the investments start to operate in (a missing period is an error). 0 or `-inf` means no minimum in that period; `inf` is an error.
- `retire_max_period` / `retire_min_period` - [MWh] Largest allowed / smallest required retirement of storage capacity in each period. Counts only what is retired in that period. The existing storage can be retired with an `invest_method` that allows retirement, and with *invest_retire_…* or *cumulative_limits* also the storage the model builds (see [retirements](units.md#retirements)). Constant or period. A period map must give a value for every investment period of the solve (a missing period is an error). For a maximum, `inf` means no limit in that period (a constant `inf`: in no period) and its row is left out; for a minimum, 0 or `-inf` means no minimum. A very large finite number is used as a limit and makes the solve numerically unstable; FlexTool warns about a value of 1e15 or more. The opposite infinity (`-inf` for a maximum, `inf` for a minimum) is an error.
- `retire_max_total` / `retire_min_total` - [MWh] Largest allowed / smallest required total retirement over all solves. Investments and existing capacity do not change it. Constant.
- `cumulative_max_capacity` - [MWh] Maximum cumulative capacity (considers existing, invested and retired capacity). Constant or period. A period map must give a value for every investment period of the solve (a missing period is an error). `inf` means no limit in that period (a constant `inf`: in no period): the row is left out and the capacity there is bounded as without a `cumulative_max_capacity` (by the model's `max_flow_for_unconstrained_variables`). A very large finite number is used as a limit and makes the solve numerically unstable; FlexTool warns about a value of 1e15 or more. `-inf` is an error.
- `cumulative_min_capacity` - [MWh] Minimum cumulative capacity (considers existing, invested and retired capacity). Constant or period. A period map must give a value for every investment period of the solve (a missing period is an error). 0 or `-inf` means no minimum in that period; `inf` is an error.
- `fixed_cost_energy` - [CUR/kWh/a] Annual fixed cost of the storage capacity. New storage capacity pays it only while it operates. Constant or period.
- `self_discharge_loss` - [-] e.g. 0.01 means the content shrinks by the factor 1/1.01 every hour. Loss of stored energy over time: the content decays continuously at ln(1 + loss) per hour, for every modelled time step whatever its length; energy charged or discharged within a step is treated as spread evenly over the step. Constant, period, time or period+time (a time-varying loss decays each step at its own rate; a coarse step or timeset block decays by the sum of its hours' losses; this is exact for stored energy, while energy charged within such a step is weighted as if the loss were constant over the step, which overstates what is kept when the loss changes a lot inside the step).
- `availability` - [e.g. 0.9 means 90%] Fraction of capacity available for storage. Constant, period, time, period+time or stochastic time.
- `invest_forced` - [MWh] Forces exactly this much new storage capacity to come online in the period, overriding the investment optimisation (as setting `invest_min_period` and `invest_max_period` equal). Constant or period.
- `constraint_state_coeff` - A map of coefficients (Index: constraint name, value: coefficient) placing the storage state variable on the left side of a user-defined `constraint`. See [User constraints](user_constraints.md).
- `constraint_invested_capacity_coeff` - A map of coefficients (Index: constraint name, value: coefficient) putting the storage capacity that comes online in each period on the left side of a user-defined `constraint`. Without a construction lead time, this is the storage capacity invested in that period. Coefficient per MWh. See [User constraints](user_constraints.md).
- `constraint_cumulative_pre_built_capacity_coeff` - A map of coefficients (Index: constraint name, value: coefficient). Puts the storage capacity in service at the start of each period on the left side of the user constraint. This is existing capacity plus capacity that came online in earlier periods, minus earlier retirements. Capacity coming online in the period itself is in the invested term. Coefficient per MWh. See [User constraints](user_constraints.md).
- `constraint_capacity_coeff` - A map of coefficients (Index: constraint name, value: coefficient). Puts the storage capacity in service in each period on the left side of the user constraint (existing plus investments still in service minus retirements). Coefficient per MWh. Capacity in construction is not included. See [User constraints](user_constraints.md).
- `constraint_retired_capacity_coeff` - A map of coefficients (Index: constraint name, value: coefficient). Puts the storage capacity retired in each period on the left side of the user constraint. Coefficient per MWh. See [User constraints](user_constraints.md).
- `constraint_in_construction_capacity_coeff` - A map of coefficients (Index: constraint name, value: coefficient). Puts the storage capacity in construction in each period on the left side of the user constraint. Capacity is in construction from the period of the investment decision until it comes online. It is zero without a construction lead time. Coefficient per MWh. See [User constraints](user_constraints.md).
- `constraint_charge_coeff` - (built-in) A map of coefficients (Index: constraint name, value: coefficient) placing the charge on the left side of a user-defined `constraint`: the charge measured into the storage, in the storage's unit of measure per hour. See [User constraints](user_constraints.md).
- `constraint_discharge_coeff` - (built-in) A map of coefficients (Index: constraint name, value: coefficient) placing the discharge on the left side of a user-defined `constraint`: the discharge measured at the node. See [User constraints](user_constraints.md).
- `constraint_flow_capacity_coeff`, `constraint_flow_invested_capacity_coeff`, `constraint_flow_retired_capacity_coeff` - (*round_trip*) Maps of coefficients (Index: constraint name, value: coefficient) putting the flow capacity in service, coming online or retired in each period on the left side of a user-defined `constraint`, as `constraint_capacity_coeff`, `constraint_invested_capacity_coeff` and `constraint_retired_capacity_coeff` do for the energy capacity. Coefficient per MW (per storage unit per hour with its own `unit_of_measure`). See [User constraints](user_constraints.md).
- `constraint_charge_capacity_coeff`, `constraint_charge_invested_capacity_coeff`, `constraint_charge_retired_capacity_coeff` and `constraint_discharge_capacity_coeff`, `constraint_discharge_invested_capacity_coeff`, `constraint_discharge_retired_capacity_coeff` - (*separate*) the same for the charging capacity (measured into the storage) and the discharging capacity (measured at the node). A coefficient of a machine the storage does not have (*charge_only*, *discharge_only*) is an error.
- `storage__profile` with `profile_method` - limits the storage with a profile (*upper_limit*, *lower_limit*, *fixed*). The default is *none*: the profile is not applied, and FlexTool warns about a link without a `profile_method`. An *upper_limit* or *fixed* link to a profile without a value in the scenario stops the run with an error (it would hold the storage state or flow at 0). See [units constrained by profiles](units.md#units-constrained-by-profiles).
- `storage__profile` with `profile_target` - what the profile limits: *state* (default; a share of the storage capacity, scaled by `availability`), *charge* (built-in; the charge measured into the storage, a share of the charging capacity × `availability_flow`) or *discharge* (built-in; the discharge measured at the node, a share of the discharging capacity × `availability_flow`). A *round_trip* storage's charge and discharge share one flow capacity (`unit_size_flow`), a *separate* storage's are `unit_size_charge` and `unit_size_discharge`. One link has one target: to limit the charge and the discharge of a storage, link it to two profiles. A *charge* or *discharge* target on a *node_is_the_storage* storage (its node's units and connections carry the profiles), or on a direction the storage does not have (*charge_only*, *discharge_only*), stops the run with an error.
- `storage__profile` with `fee_above`, `fee_below` - compliance fees for the target going above, or staying below, the profile: per MWh of storage level away from the profile for an hour [CUR/MWh per hour] on *state*, per MWh of charge or discharge [CUR/MWh] on *charge* / *discharge*. On a side the `profile_method` makes hard the profile becomes soft; on a free side the fee prices the deviation. A *none* profile with both fees is a soft target, such as a reservoir's rule curve. See [compliance fees on profiles](units.md#compliance-fees-on-profiles).

## Storage state methods

Since FlexTool allows different temporal structures (multi-periods, rolling optimization, etc.) there needs to be ways to define how the storages behave when the model timeline is not fully consequtive. By default, storages are forced to match start level to the end level within timesets. This is an acceptable setting for small storages that do not carry meaningful amounts of energy between longer time periods in the model.

There are three methods associated with storage start and end values: `storage_binding_method`, `storage_start_end_method` and `storage_solve_horizon_method`. 

- The most simple one of these is the `storage_start_end_method` and it overrides the other methods, since it forces the start and/or the end state of the storage to a predefined value based on the proportional parameters `storage_state_start` and `storage_state_end` (proportional means that the parameter needs to be set between 0-1 and will be scaled by the storage capacity in the model). The default is *fix_nothing* (the start and the end are not fixed). *fix_start* needs `storage_state_start` on the storage and *fix_end* needs `storage_state_end`; *fix_start_end* needs both. A storage that fixes a start or an end without its value stops the run with an error naming every such storage, the method and the missing parameter (set the value, or a method that does not fix that end). In older databases the default was *fix_start*, and a fix without its value was not applied, or pinned the storage at 0 when another storage had a value; the upgrade rewrites such stored methods to what they did (*fix_nothing*, or a value of 0) where every scenario of the database used them the same way, and lists them (results unchanged). A storage that used the old default with its own `storage_state_start` gets *fix_start* written in that value's alternative (results unchanged). Where scenarios differ, the method is left and the error names the scenarios. Storages that relied on the old default now start free; in a model where another storage had a `storage_state_start` they started at 0 (or at their own value) before, and runs of an upgraded database name them (see "Behaviour-change notices" below). These two parameters affect only the first and the last timesteps of the entire model (even when the model has more than one solve). A later solve or roll starts from the storage state realised before it: the end of the realised part of the previous roll or solve at the same nesting level or below (so a storage or investment solve continues from the dispatch solved below it). In nested solves the start applies to the first step of each nested level where the level first appears. A storage whose end an upper-level solve fixes (`storage_nested_method`) and that chains forward there (*bind_forward_only*, or *bind_within_solve* in a rolling solve under *fix_quantity* or *fix_usage*; also *bind_within_period*, and *bind_within_timeblock*, which a rolling solve uses as *bind_within_period*, when the first roll's horizon cuts the period, whose wrap would otherwise land on the upper target) starts instead from the level the upper solve planned for the same moment, unless *fix_start* applies (the lower level starts with the model): the lower solve then works with the energy of the upper plan and cannot start fuller than it. A storage the upper solve fixes with *fix_quantity*, *follow_quantity* or *fix_usage* also starts from the upper solve's planned level where that plan restarts, even when it carries a level from an earlier solve: at the start of each period for *bind_within_period* (also *bind_within_period_blended_weights* and, in a rolling solve, *bind_within_timeblock*) and at the start of the upper solve for *bind_within_solve* (also *bind_within_solve_blended_weights*) in a rolling solve. With one storage solve per period, the dispatch of a later period thus starts from its own storage solve's plan, not from the level the previous period's dispatch ended at, and closes its year on that plan (note W-0651 names a storage whose level steps there). A *bind_forward_only* storage keeps the carried level: its upper solve continued from the same level. *fix_price* hands a price, not a level, so the lower solve keeps the carried start. A cyclic binding method (*bind_within_timeblock*, *bind_within_period*, a looping *bind_intraperiod_blocks*, and *bind_within_solve* in a solve that is not rolling) cycles within each later solve without the start value; in a rolling solve *bind_within_solve* continues from roll to roll, and the per-period methods continue a period that a roll boundary cuts (see below). In a solve with representative periods the start and the end value of a *_blended_weights* storage set the stored level where its base-period chain starts and ends (the chronological level that the representative blocks add up to, not a state inside the first or the last block, whose offset is free); a later solve (or roll) with representative periods starts the base-period chain of a *bind_forward_only_blended_weights* storage from the level realised before it, and a solve with representative periods hands on the level of its chain at the end of its realised period (not a state inside a representative block). The end value (*fix_end*, *fix_start_end*) applies to the last timestep of the entire model, in every solve whose horizon contains that timestep: e.g. both an investment solve and the last dispatch solve (or roll) when both reach the end of the model, the solve of each nested level that contains it, and a roll whose look-ahead reaches it; a solve whose horizon ends earlier is not pinned. In a stochastic solve each terminal branch ends at it. Where an upper-level solve fixes the storage at that step with `storage_nested_method` *fix_quantity* or *fix_usage*, the upper solve's value takes precedence; *fix_price* only values that end, so the end value still applies. A storage that chains forward (*bind_forward_only*, *bind_forward_only_blended_weights*) and whose start the solve decides ends at least at that start (the matching end), so that the solve cannot use energy that was never produced: with a free start (*fix_nothing*, *fix_end*) the end is at least the level the chain started from (with *fix_end* or a reference value this bounds the start by the end); with *fix_start* on storage the solve can invest in during the period it starts in, the end holds at least the `storage_state_start` share of the capacity built in that period. Both are inequalities: a start of 0, or no investment, always meets them. Storage capacity that comes into service later in the model (built, or a larger `existing` in a later period) holds no energy of its own: the level continues from the previous step (or the carry, in MWh) and only `fix_start` at the start of the model fills a share of the capacity. This applies in a solve that holds both the start of the model and its last step (a single solve, an investment solve over the whole horizon), in every solve with representative periods (whose chain always starts in the solve) and, for a free start (*fix_nothing*), in a rolling solve without representative periods: its first roll ends its horizon at least at the level it starts from, and the rolls reaching the end of the model end at least at that level; likewise a later solve of a sequence (also a later rolling solve, or a later instance of a nested rolling solve) that continues the chain from a carry and reaches the end of the model ends it at least at the level the model started it from at that nesting level (a carried start is not a decision of that solve, so the end is not held to it); otherwise a solve without representative periods whose start is carried, or that does not reach the end of the model, does not apply it. A free start is therefore matched over a sequence, while an explicit start (*fix_start*, or the reference start of *use_reference_value*) on storage that an investment solve not reaching the end of the model can build or extend is not: a warning names such storages. Capacity the solve can extend (`life_extension_cost`) in the start period counts as capacity it can invest in. *fix_start* on capacity the solve cannot change, with a free end, is an explicit start energy that the run may use: a valid model of an initial stock (an endowment), named in a warning (one line per solve; the debug log, `--debug`, gives its size). *fix_start_end* with `storage_state_end` below `storage_state_start` is a planned drawdown of the existing storage. Storage the solve can invest in during the start period must still return its start energy (the matching end stays), which caps that investment at `storage_state_end` × existing / (`storage_state_start` − `storage_state_end`). The same holds for *use_reference_value* whose reference value at the end lies below the start (see `storage_solve_horizon_method`). `storage_start_end_method` is meant for simple models: in a model with several solves or rolls `storage_state_reference_value` with `storage_solve_horizon_method` *use_reference_value* is usually the better choice, since it guides the storage at the end of every solve horizon (from a time series when one is available), not only at the end of the model.
- `storage_binding_method` chooses the cycle-closure scope for the storage state over discontinuities in the model timeline. There are seven cycle-scope methods plus one orthogonal aggregation method. See the parameter description in `flextool/schemas/spinedb_schema.json` for the canonical enumeration; in short:

    - *bind_within_timeblock* — state cycles within each timeblock (block start = block end + flows). With `fix_start` the start state is pinned at the last step of the first timeblock, the state the first step starts from. Timeblocks are meant for solves that are not rolling, e.g. investment or storage solves on sampled weeks or representative periods. A rolling solve runs over a continuous timeline, so each of its periods is one timeblock: it uses *bind_within_timeblock* as *bind_within_period* (see below) and prints one line naming how many storages and the first. A solve that is not rolling (e.g. an investment solve above the rolling dispatch) keeps *bind_within_timeblock*.

    - *bind_within_period* — state cycles within each FlexTool period; blocks chain inside the period. In a rolling solve a period that a roll begins cycles within its part in the roll; a roll that starts inside a period continues it (see below).

    - *bind_within_solve* — state cycles across the whole solve horizon. With `fix_start` the start state is pinned at the last step of the solve, the state the first step starts from (*bind_within_period*: at the last step of the first period). In a stochastic solve the cycle closes once per path: the last step of every forecast branch ends at the level the solve's first step starts from; when the forecasts open in the solve's first period, each forecast's first step continues from the last step of its own path, so they all start from the same level. With `storage_start_end_method` *fix_start* (or *fix_start_end*) the start of each forecast is pinned to the given share (`storage_state_start`) of that forecast's own storage capacity, so where the capacity differs by forecast (investment or divestment per forecast) the starting energy differs although the share is the same; without a fixed start all the forecasts start from the same level.

    - In a rolling solve (`solve_mode` *rolling_window*, without representative periods; also *bind_within_solve_blended_weights*, which such a solve uses as *bind_within_solve*) the solve is the cycle: the first roll cycles on itself as above (its end is its start, pinned by `fix_start`), and every later roll continues from the storage level realised by the previous roll. A roll whose horizon does not reach the end of the solve ends at least at the level it started from (lower only by the storage's own `self_discharge_loss` and `inflow`, what doing nothing would leave), so that it does not empty the storage in its look-ahead. Each roll whose horizon reaches the last step of the solve (two rolls when the horizon is not a multiple of the jump) ends at the level the first roll started from, so the solve returns the energy it took. With several periods that level is kept in MWh: where the capacity changes between periods, the end is the start energy, not the same share of the new capacity, but never more than the storage capacity of the closing period. An upper-level *fix_quantity* or *fix_usage* at the end of a roll's horizon replaces these end conditions there (the upper solve's target carries its own cycle), *fix_price* replaces the end of a roll that does not reach the end of the solve but only values the end of the closing rolls, and *fix_end* wins at the last step of the model; with *fix_end* and without *fix_start* the first roll's cycle is pinned at `storage_state_end` when the solve reaches the end of the model. A roll that cannot reach the closing level (a long-duration store whose level drifted during the year) uses its node's penalty slack: such stores need a storage solve above the dispatch (`storage_nested_method`).

    - *bind_within_period* in a rolling solve (without representative periods; also *bind_within_period_blended_weights*, which such a solve uses as *bind_within_period*, and *bind_within_timeblock*, which it uses as *bind_within_period*) follows the same rule per period: a roll that starts inside a period that an earlier roll began continues it from the level realised by the previous roll, ends its part in the roll at least at that level, and the roll(s) that hold the period's last step end it at the level it started from in the roll that began it (in MWh, at most the capacity of the closing period). The periods that begin in a roll cycle within their part in the roll, as before. A `rolling_solve_jump` of whole periods never starts a roll inside one, so nothing changes then. The start of a period that begins in a roll's look-ahead is set by the next roll that begins it; the roll choosing it sees only its own horizon, so a later roll may need its node's penalty slack to return to it.

    - *bind_forward_only* (default) — state chains forward across the solve; no end-to-start closure. In a stochastic solve whose forecasts open in the solve's first period, all the forecasts start from the same level (the carried state, or without one a single free level). The exception is `fix_start` (or `fix_start_end`): each forecast's start is the `storage_state_start` share of its own storage capacity, so the starting energy differs between forecasts whose capacity differs (investment or divestment per forecast).

    - *bind_within_solve_blended_weights*, *bind_within_period_blended_weights*, *bind_forward_only_blended_weights* — representative-period variants of the three above. They apply RP weighting on top of the same cycle scope. With several periods each period uses its own representative periods and base periods (also when periods share a timeset); *bind_within_solve_blended_weights* and *bind_forward_only_blended_weights* chain the periods in solve order like *bind_within_solve* / *bind_forward_only*. With a blended variant every period of the solve needs a timeset with `representative_period_weights`. In a stochastic solve each forecast branch period uses the representative periods of the period it branches from, and each branch is independent: its first period continues from the last base period of the trunk period (the shared period before the split), a later period from the previous period of the same branch. *bind_within_solve_blended_weights* closes once per path: every branch's last period ends at the level the trunk period starts from. *bind_within_period_blended_weights* closes every branch period on itself. When the forecasts open in the solve's first period, all of them start from the same level (*bind_within_solve_blended_weights* through its closure, *bind_forward_only_blended_weights* through an equal chain start); with `fix_start` each forecast's chain starts at the `storage_state_start` share of its own storage capacity, as with *bind_forward_only*. The level a *bind_forward_only_blended_weights* chain starts from is within the storage capacity, as every base-period level. Inside the non-anticipativity window of a storage whose node is in an `include_stochastics` group the start levels of the representative blocks are the same in every forecast. A rolling solve (`solve_mode` *rolling_window*) on representative periods stops with a configuration error: rolling over representative periods is not supported (use a single solve on the representative periods, and roll a separate solve over a timeset without `representative_period_weights`).

    - *bind_intraperiod_blocks* — orthogonal aggregation method: state is held constant within each block and the energy balance of the storage's node is summed over each block (every flow stays at the solve's time step); the blocks of a period form a loop, and the state of a block is its state at the end of the block. A block runs over consecutive time steps of the period: timeset blocks that touch (the next one starts right after the previous one ends, with no gap) are one block here. With `fix_start` the start state is pinned at the end of the first period's last block, the state the first block starts from. In a rolling solve (`solve_mode` *rolling_window*) the blocks of each roll also end at the end of the roll's realized part. A period that the roll holds whole loops as above (so a single roll over the whole timeline gives the same result as a solve that is not rolling). In a period that the roll holds only in part, the blocks chain forward: the first block of the period continues from the previous step of the roll, and the storage level is carried from roll to roll, as for *bind_forward_only*. When the roll's first period is held in part, the roll starts from `fix_start` (first roll) or from the level carried from the previous roll. With neither (`fix_nothing`), the first block has no state change, so its flows must balance on their own. Without a loop, `storage_solve_horizon_method` sets the end of the roll; it also sets the end of a period held in part when the next period of the roll is held whole (that period loops, so nothing continues from the end of the part). A period held in part is still closed over the rolls: the roll(s) that hold its last step end it at the level it started from (its start level in the roll that began it), a later roll that does not reach its end ends its part at least at the level it started from, and so does the roll that begins the period at its first step (instead of the horizon method); a period that begins after the first step of a roll keeps the horizon method at the end of that roll. A `rolling_solve_jump` that is a whole number of periods keeps every realized period looping; otherwise a warning is given.

  - A rolling solve over a timeline with gaps (a period with several timeblocks, e.g. sampled weeks) stops with a configuration error: rolling solves need a continuous timeline; use a single solve for sampled timeblocks.

  - In a solve on representative periods, *bind_forward_only* (also the default) stops the run with a configuration error naming how many storages and the first: the forward chain runs through the representative periods without their weights. Blended weights need to be provided: choose a *_blended_weights* method (or *bind_within_timeblock*). With *fix_start_end* the binding method is ignored: a *bind_within_timeblock*, *bind_within_period*, *bind_within_solve* or *bind_intraperiod_blocks* storage with *fix_start_end* chains forward on the base-period chain there (as *bind_forward_only_blended_weights*), so its start and end are pinned on the weighted chronological level. In a solve that mixes periods with and without representative periods (where no base-period chain spans the solve) such a storage cycles within each timeblock instead (*bind_within_timeblock*: no energy moves between the representative periods; `storage_state_start` pins the first timeblock's cycle and `storage_state_end` the last step of the model).

  - In a solve on representative periods, *bind_within_solve*, *bind_within_period* and *bind_intraperiod_blocks* (without *fix_start_end*, see above) move the storage level from the end of one representative period into the start of the next without their weights, while the flows of each representative period count with its weight; the run prints a warning naming how many storages and the first. This is reasonable when the representative periods have equal weights, or when the timing of the storage's inflows does not matter (e.g. pumped hydro, a large heat storage). Otherwise energy stored in a period of low weight can serve a period of high weight: the *_blended_weights* variants weight the transfer, and *bind_within_timeblock* cycles the storage within each representative period (each representative period is one timeset block).

  - How a `*_blended_weights` storage stays within its capacity: the level of each base period (an original period
    of the full timeline) moves by the weighted net change of the representative blocks that stand for it, and the
    level at each hour of the base period is that level plus the weighted deviation of its blocks' hourly paths.
    FlexTool bounds it between empty and full with each block's highest and lowest level (Kotzur et al. 2018,
    *Time series aggregation for energy system design: modeling seasonal storage*; Parolin et al. 2024; the same
    bounds as the `inter_and_intra_rep_period` option of TulipaEnergyModel). A base period that one block stands for
    (weight 1) gets its exact hourly path, so consecutive such blocks continue where the previous one ended. For a
    base period blended from several blocks the bound is conservative: it adds the blocks' highest (lowest) levels
    as if they came at the same hour, so a daily-cycling battery in a blend of days whose peaks come at different
    hours can use less than its full swing. Seasonal storages, whose swing within a block is small next to their
    capacity, are hardly affected. The deviation of a block with `self_discharge_loss` decays from the block's own
    start, not from the base period's level, as in the net change the chain adds up (a small error for usual loss
    rates). The solve's `representative_period_storage_window` (hours) tightens the bound for blends: each block
    is cut into consecutive windows of that duration from its start (the last one may be shorter), the windows of
    the blended blocks are lined up by position, and the highest and lowest levels are taken per window, so blocks
    that peak in different windows no longer add up. A shorter window comes closer to the real level at the cost
    of a larger model (two variables per window and block, two rows per window and base period); one time step per
    window is exact. Without it each block is taken whole. `storage_state__dt` shows each representative block's
    own level, from a start the solve chooses for the block (within the capacity), not the level of the base
    periods it stands for; `storage_state_rp__dt` shows the level rebuilt on the time steps of each base period
    (its level plus the weighted deviation of its blocks).

  - Silent-degrade behaviour: any `*_blended_weights` method on a storage in a solve whose active timeset has no `representative_period_weights` is automatically downgraded to the corresponding non-RP variant for that solve. The same storage entity can therefore drive an RP investment solve and a chronological dispatch solve back-to-back without changing the parameter value.

  - Older databases: the parameter used to take an array of methods, and three methods had other names (*bind_within_timeset* → *bind_within_timeblock*, *bind_using_blended_weights* → *bind_within_solve_blended_weights*, *bind_within_model* → *bind_within_solve*). Migration reduces an array to one method, by priority, and renames the old methods.
- `storage_solve_horizon_method` is meant for models that roll forward between solves and have an overlapping temporal window between those solves (e.g. a model with 36 hour horizon rolls forward 24 hours at each solve - those 12 last hours will be overwritten by the next solve). In these cases, the end state of the storage will be replaced by the next solve, but it can be valuable to have some guidance for the end level of storage, since it will affect storage behaviour. There are three methods: *free* is the default and will simply let the model choose where the storage state ends (usually the storage will be emptied, since it would have no monetary value). *use_reference_value* will use the value set by `storage_state_reference_value` (a share of the storage capacity in the period, invested storage included) to force the end state in each solve (the last step of its last period and of each stochastic branch of it) to match the reference value (not for a storage whose `storage_binding_method` ties its end to its start: *bind_within_timeblock*, *bind_within_period*, *bind_within_solve* and *bind_intraperiod_blocks* (in a rolling solve only when the roll holds its last period whole: otherwise its blocks chain forward and the pin applies, also at the end of a period held in part that a period held whole follows), including a *_blended_weights* storage in a solve without representative periods, which uses the method without *_blended_weights*). In a solve with representative periods a *bind_forward_only_blended_weights* storage takes the reference value at the end of its base-period chain (the level at the end of the last base period; the reference is read at the last step of the last representative block); a *bind_within_solve_blended_weights* or *bind_within_period_blended_weights* storage takes none (its chain closes on itself). Without *fix_start* the start comes from the reference value at the first step (the model's first step in the first solve), not free; with *fix_start* its `storage_state_start` wins, and a warning names the storages whose two values differ. A reference series that falls during the year (a historical drawdown) thus drains the existing storage by the drop, as the user stated. Where the reference at the end lies below the start on storage the solve can invest in during the period it starts in, the matching end (see `storage_start_end_method`) stays and caps that investment, so storage built must return its start energy, and a warning says so (one line per solve). *use_reference_price* assigns a monetary value (in CUR per energy unit, consistent with other commodity prices) to the storage content at the end of the solve horizon — only at the last `(d, t)` of the solve's last period (and of each stochastic branch of it), not at every roll boundary or at the end of an earlier period of a multi-period solve, also when the periods share a timeset — using the `storage_state_reference_price` parameter; the model is then free to choose how much it stores at the end of horizon based on this monetary value. In a nested lower-level solve, where the upper-level solve fixes the storage at the end of the horizon (`storage_nested_method` *fix_quantity*, *fix_usage* or *fix_price*), the upper solve's value overrides the *use_reference_value* end value at that step. The objective term is **negative** (`−Σ storage_state_reference_price × v_state_end × unitsize × weight_factors`), so a higher terminal state reduces the objective, offsetting the operational cost of leaving energy in storage.

  > **Note: reference-price credit is in the solver objective but
  > not in the calculated cost totals.**  The credit above influences the
  > solver's optimization but is **omitted** from the
  > `costs_discounted_d_p` / `costs_discounted_p_` parquet files and
  > the `summary_solve.csv` totals — it is an artificial endogenous
  > valuation, not a real-world cost. End-of-horizon storage valuation
  > has several valid interpretations and is typically computed as
  > post-analysis rather than as part of the reported cost breakdown.
  > If needed, compute the credit from last-timestep `v_state` values
  > and the `storage_state_reference_price` parameter yourself.

-Method hierarchy:

  1. `storage_start_end_method`
  2. `storage_binding_method`
  3. `storage_solve_horizon_method`

-Meaning:

  - The `storage_binding_method` is ignored (exeption *bind_forward_only*), if `storage_start_end_method` has the value *fix_start_end*: such a storage chains forward like *bind_forward_only* (a *_blended_weights* method like *bind_forward_only_blended_weights*), so that the start and the end can take different values. A *bind_intraperiod_blocks* storage keeps its timeset blocks, which then chain forward from period to period instead of looping within each period,
  - The `storage_solve_horizon_method` *use_reference_value* is ignored, if other storage state methods are used. Only exeptions are *fix_start* or *bind_forward_only* (and *bind_forward_only_blended_weights*). Note W-0319 names each storage whose `storage_state_reference_value` has no effect and why: another `storage_solve_horizon_method`, `storage_start_end_method` *fix_end* or *fix_start_end*, or a `storage_binding_method` that ties the end to the start

-Nested Parameters:

- `storage_nested_method` (called `storage_nested_fix_method` before FlexTool 4.8.0): Sets this storage as a long-term storage whose end state at the period boundary is passed to the contained lower-level solve as a constraint. Available choices:
    - *fix_nothing* (or *no*) — no handoff for this storage (default).
    - *fix_quantity* — pins the lower solve's storage state at the boundary to the parent-solved level (`v_state` equality at the last `(d, t)` of each `plans_to_lower_solve_periods` entry, via `node_balance_fix_quantity_eq_lower`): at the end of every period the lower solve holds, also in a lower solve that holds several periods and in a roll whose horizon crosses a period end, and at the end of its horizon.
    - *follow_quantity* — the lower solve's storage level at the end of each horizon is at least the level the upper solve planned for that moment (`storage_follow_quantity_ge`); each MWh below it costs `storage_nested_shortfall_penalty` (CUR/MWh, constant or period; empty: half the `penalty_up` of the storage's node, note W-0646; a value at or above `penalty_up` gives warning W-0647), and the level may end above the plan. Besides, a hard floor (`storage_follow_quantity_floor`): the level is never below the plan at the end of the model, and for a storage bound over periods in the lower solve (*bind_within_solve*, *bind_forward_only* and their *_blended_weights* forms) at the end of each period. Where the floor cannot be reached the storage's upward balance slack fills it at the node's `penalty_up` (a built-in storage gets that slack on its state node; a storage whose node has none is a configuration error). Your own `fix_end` / `fix_start_end` at the end of the model wins over the floor (warning W-0648 where it is below the plan). It works under any upper solve: from a solve with representative periods it follows the level plan (below), from another solve its level interpolated inside its step. The targets, floors, levels and shortfalls of each horizon end are in the result table `storage_plan__dt`.
    - *fix_price* — gives the lower solve a per-MWh price tier `p_fix_storage_price` (taken from the parent solve's node price `price_t` at the fix step, or from `storage_state_reference_price`); the lower solve then chooses its own boundary state, paying this price for the energy it holds. Uses the same `storage_state_reference_price`-driven objective term described in the `use_reference_price` paragraph. A price carries no level: the lower solve starts from the level realised before it (or `fix_start`), not from the upper solve's level.
    - *fix_usage* — passes the *change* in storage between the solve start and the boundary (i.e. net energy charged or discharged across the dispatch window) as a less-than-or-equal cap `p_fix_storage_usage`, enforced by `node_storage_usage_fix_le`. Useful when the parent solve cares about total throughput rather than the absolute level. The cap holds in every period of the lower solve: a lower solve that holds several periods (a single dispatch over several years) uses in each period at most what the upper solve planned for it. The cap is cumulative: a lower solve may use, over the last period of its horizon, the upper solve's usage from the start of that period (within the instance nested in the same upper solve) to the end of its horizon, less what its earlier rolls realised there; an upper step that lies only partly in that span counts pro rata to its hours inside it. A roll whose horizon reaches into the next period is capped in the earlier period the same way, up to that period's end.
  A parent solve may set any subset of the three metrics per storage — the carriers are independent and each travels as its own `handoff/fix_storage_*` Provider key.
  From a solve with representative periods, *fix_quantity* uses the solve's level plan instead of its states, which are relative to each representative period: for a storage with a `*_blended_weights` `storage_binding_method`, the level its chain of base periods starts each period of `plans_to_lower_solve_periods` from, and the rebuilt level at every timeline step of the base periods (the base period's chain level `v_state_inter` plus the weighted deviation of its representative periods from their own ends, as in `storage_state_rp__dt`). The lower solve's horizon end is fixed at the plan's level of that moment, found by position on the timeline (a step that no representative period covers lies on the line between the known levels around it), clipped to the storage capacity of the lower solve in that period (warning W-0645); a roll that begins a period of a *bind_within_period* storage (also the *_blended_weights* form) starts from the plan's start of the period. A stochastic upper solve hands the plan of its `realized: yes` branch; without one, a configuration error. Before the solve on representative periods runs, the hand-off stops with a configuration error for a storage the plan cannot carry: *fix_usage* or *fix_price* (put a full-year storage solve with `new_stepduration` and `plans_to_lower_solve_periods` between the solves for these), *fix_quantity* or *follow_quantity* without a `*_blended_weights` `storage_binding_method`; and for a contained solve on another timeline in a handed period.
  The upper solve holds its flows constant within each of its steps, so its level changes linearly within a step: a lower horizon that ends inside an upper step is fixed (*fix_quantity*) at the upper level interpolated at that moment, and *fix_price* uses the price of the upper step that contains it.
  A lower solve whose end is fixed this way and that has no storage state realised before it starts from the level the upper solve planned for its first step (interpolated when it starts inside an upper step) (a forward chain, or *bind_within_solve* — and *bind_within_period* / *bind_within_timeblock* whose first period or timeblock the first roll cuts — in a rolling solve under *fix_quantity* / *fix_usage*), unless `fix_start` applies at the start of the model: the start then comes from the same `storage_state_start` as the upper solve's, and a warning names a storage whose two starts differ (for example a different capacity).

## Windows

A *window* is a span of hours inside a period. `storage_balance_window` [hours] makes the storage's state at the end
of each window equal its state at the start of the window: one cycle per window, for a heat store or a
demand-response storage that must return every day, or a storage that returns to its level every week. It comes on
top of `storage_binding_method`, which keeps closing the timeblock, period or solve. Constant or period; not set: no
window. A `group` with `storage_balance_window` does the same for the summed state of its storages
(`group__storage`), see [Groups](groups.md#storage-balance-window-of-a-group).

How the windows are placed (the same rules hold for every window parameter):

- Windows of W hours run from the first time step of the timeline, every W hours (hours counted with the
  `timestep_duration` of the timeline), so every solve and every roll places them at the same hours. When every
  step of the timeline is a date-time (for example `2030-01-01T06:00:00` or `2030-01-01 06:00`), a W that is a
  multiple of 168 runs from Monday 00:00 and another multiple of 24 from midnight; the part before the first such
  start is a shorter first window (a timeline that starts at 06:00 with W 24: the first window is 06:00-24:00, 18
  hours). Any other W on a date-time timeline runs from the timeline's first step. The steps are placed by their
  durations; names that jump (selected weeks named by their real dates) must jump by whole days (whole weeks for a
  multiple of 168), or midnight would not fall where the names say: otherwise the run stops with an error that names
  the step. A period's first window starts at
  its first time step and its last window ends at its end, so they may be shorter than W. A window of one time step
  (for example a period's last step after its last full window) has no balance row: the state may change in that
  step.
- A window boundary must fall on a time-step boundary, also with the solve's `new_stepduration` and with the
  `new_stepduration` of a group of the storage's node. Otherwise the run stops with an error that names the
  storage, the window and the time step.
- A gap in the timeline (between timeblocks) ends a window. With representative periods each representative block
  holds its own windows; a window longer than a block is the block.
- In a stochastic solve each forecast has its own windows along its path; a window that starts before the forecasts
  branch holds the steps before the branching and the forecast's steps after it.
- A rolling solve ends each window in the rolls whose horizon reaches its end, and a roll that starts inside a
  window ends it at the state the earlier rolls realised at the window's start. **Every roll must see the end of each
  window it realises a part of**: a roll has no row for a window that ends beyond its horizon, so it could use the
  window up (leave a storage where it cannot return in time, run a window limit to its limit early) and make a later
  roll infeasible. Such a roll stops the run with an error that names the entity, the window and the roll. A
  `rolling_solve_horizon` of at least `rolling_solve_jump` plus the longest window always does; windows that line up
  with the rolls need less (daily windows and a 24-h jump from midnight: any horizon of at least 24 h). The length
  that counts is the window as cut by the period's start and end (a `storage_balance_window` of 168 in a period of
  48 hours is 48 hours long). The rolls that hold the end of the rolling solve are exempt: the next solve of a chain
  continues their windows. A solve of a chain that starts inside a window
  continues it in the same way, from the state that the solve realised before it (at its nesting level or below)
  handed over. Without such a state (a solve that continues a solve with another window length, or the first solve
  of a nested level) the window is ended at the state the solve starts from (warning W-0660).

What the storage balance window compares:

- The state at the end of the window and the state before its first step, as the storage balance sees it: the
  start state with `fix_start`, the state an earlier roll or solve handed over, and for a cyclic
  `storage_binding_method` the state the cycle wraps to (the first window of a *bind_within_period* period starts
  from the state at the end of the period).
- The state as it is: `self_discharge_loss` within a window is made up within the window.
- *bind_intraperiod_blocks* (the state is constant within a block) with a window is an error. With a
  `*_blended_weights` method the windows lie inside the representative blocks, and the first window of a block
  starts from the block's start level.


## Max holding time

A load-shifting storage (demand response, a pre-heated building, a battery of electric vehicles that must be charged
again before the next drive) moves energy in time, but each moved unit must come back within a few hours.
`storage_max_advance_time` and `storage_max_delay_time` [hours] limit how long the storage may hold energy away
from its **baseline** b = `storage_state_reference_value` × the energy capacity (invested capacity included):

- `storage_max_advance_time` N_a: load moved earlier. The storage state above the baseline is at most what entered
  the storage in the last N_a hours: every unit stored above b is taken out within N_a hours.
- `storage_max_delay_time` N_d: load moved later. The state below the baseline is at most what left the storage in
  the last N_d hours: every unit taken out below b is put back within N_d hours.

Either may be given alone: the other direction is then limited only by the storage's capacity (with b at 0 the
storage moves load only one way). With hourly steps and N = 1 a unit moved in one hour returns in the next. The
rows of each step t (on the storage's state, MWh):

    state(t) − b ≤ Σ a·(what entered the state in the steps of the last N_a hours)
    b − state(t) ≤ Σ a·(what left the state in the steps of the last N_d hours)

What enters the state is the charge after its loss and a positive `inflow` of the storage; what leaves it is the
discharge before its loss and a negative `inflow` (for a *node_is_the_storage* storage: every flow into and out of
its node). A step only partly in the last N hours counts with the share of its hours inside (a 3-h step with N = 4:
the step itself and a third of the step before). The factor a is 1 without a loss; with `self_discharge_loss` it is
the part of the step's energy still in the storage at the end of t. When charging and discharging never happen in
the same step, the rows hold exactly when every moved unit returns within its time (first in, first out).

- **Start and end.** The storage starts at its baseline (it starts as with `fix_start` at the reference value) and
  ends at it wherever its state chain ends or jumps: at the end of each cycle of its `storage_binding_method`
  (*bind_within_timeblock*: each timeblock; *bind_within_period*: each period; *bind_within_solve* and
  *bind_forward_only*: the end of the solve), at a gap in the timeline and at the end of each period. A shift
  cannot cross these points.
- **The seam between periods.** With *bind_forward_only* or *bind_within_solve* in a model of several periods the
  state runs from the end of one period (at its baseline) into the next, whose baseline may differ (a per-period
  `storage_state_reference_value`, another existing capacity, storage invested or retired in between, also where
  the solve decides that investment). At the first step of the next period the state moves with the baseline: it
  starts from the end of the previous period plus (b of the next period − b of the previous one), the same change as
  the baselines (a group: each of its storages by the change of its own baseline). Nothing is bought or sold for it,
  since the baseline is the level at which nothing is shifted: a storage 40 MWh at its baseline in 2030 and with a
  baseline of 60 MWh in 2035 starts 2035 at 60 MWh. The periods of a model are years apart, so this small change of
  energy at the seam stands for how the consumers change in between; the holding times and the storage's capacity
  still bound every shift. The same holds where the seam falls between two rolls or two solves of a chain (the
  solve whose state is continued hands on its baseline; one without the holding time hands on none, and the carried
  distance from the baseline then counts as just moved, warning W-0668) and where *bind_within_solve* wraps from the
  last period to the first. A `storage_balance_window` that starts at the seam starts from the moved level. The
  state results show the step; the start level and the self-discharge result count from the moved level. With
  *bind_within_period* every period returns to its own baseline, so there is no seam.
- **Rolling solves.** A rolling solve ends at b only in the roll that reaches the end, and the next roll
  continues the shifts of the earlier one: each solve hands on what entered and left the storage in its last hours.
  As with the windows, each roll must see the shifts of its realised steps paid back: its horizon must reach the
  longest holding time of the storage (its own or a group's) beyond its last realised step, or a point where the
  storage is back at b (the end of a timeblock or period); otherwise the run stops with an error naming the storage,
  the holding time and the roll, since a later roll could not pay back in time what the realised steps shifted.
  A `rolling_solve_horizon` of at least `rolling_solve_jump` plus the holding time does. A solve that continues a
  storage without such a history (for example after a solve without the holding time) treats the carried distance
  from the baseline as just moved (warning W-0668). Each forecast of a stochastic solve
  holds its own windows along its path.
- **Charging and discharging in the same step** renews the window: shifted energy can then stay longer than N. With
  a built-in storage's `charge_discharge_method` *combined_limit* (the default: charge + discharge ≤ the flow
  capacity) a storage can hold at most N × the flow capacity / 2 this way (the rotation of a pool of consumers, a
  fair model of aggregated demand response); *exclusive_mip* (one direction per step, an integer variable per step)
  removes it; *simultaneous_allowed*, and a *node_is_the_storage* storage with more than one flow in and out, allow
  up to N × the flow capacity (warning W-0667). A built-in storage with a holding time keeps a charge and a discharge
  flow of its own (never the one signed flow of a lossless *simultaneous_allowed* storage).
- **Self-discharge with b > 0**: the loss acts on the whole state, so the leak of the baseline energy is a deficit
  that nothing moved explains: the storage charges it back as it leaks.
- **A group** (`group__storage`) with `storage_max_advance_time` / `storage_max_delay_time` limits the summed state of
  its storages against their summed baselines by what entered or left any of them (one pool of shifted load, for
  example a sector split into several storages). Its storages need the same `storage_binding_method` and timeline.
  Each starts at its own baseline. Where the chain ends or jumps the summed state returns to the summed baselines.
  A cyclic `storage_binding_method` (*bind_within_timeblock*, *bind_within_period*, *bind_within_solve*) also returns
  each storage to the level it started its cycle from, which is its own baseline in the first cycle: one storage may
  end higher and another lower only with *bind_forward_only* (or in a later cycle of *bind_within_timeblock* /
  *bind_within_period*, which a storage may start away from its own baseline). Energy moved
  from one storage of the group to another counts as leaving one and entering the other, which renews the windows
  as charging and discharging in one step does (warning W-0667): connect the storages to other nodes, not to each
  other.
- Errors: no `storage_state_reference_value`, one that changes within a period (constant or per period: a
  baseline changing with time would act as a hidden flow; for its other use, *use_reference_value*, it may still be
  a time series), a holding time shorter than the storage's time step, `storage_start_end_method` *fix_start*,
  *fix_end* or *fix_start_end* (the holding time sets the start and the end), *bind_intraperiod_blocks* and the
  *_blended_weights* methods (representative blocks are weighted, not consecutive time), a storage node balanced per
  coarse step (`new_stepduration` of a group) and a storage that is the start-up input of a unit.
- Size: two rows per step with about N_steps + 1 terms each (8760 hourly steps, N = 24: 17 520 rows and about
  440 000 nonzeros per storage).
- `storage_balance_window` (above) is the simpler, conservative alternative: the storage returns to its level at
  fixed hours (every midnight), so a shift cannot cross midnight even when it would return within N hours.
