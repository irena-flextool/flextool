# Trimming a database for a training

A suggested list of core items to take out of an input database for the simplest training database.  For the owner
to hand to an agent when preparing a training; not user documentation and not a supported database level.

**Start from a core-only database**: `flextool-extensions new input.sqlite --core-only` (in the GUI: **Add → empty database**,
**Core only**).  It has no extension (user constraints, reserves, transfer physics, complex
investments, stochastics, complex solves), so none of those items is listed here.  Build the training case in it
first, then trim a copy.

## Practical rules

- The trimmed copy is a **throw-away database**: never migrate it, never add an extension to it, never use it as
  the source of a later database.  A new FlexTool version means trimming a new core-only database again.
- **Freeze it** (`flextool-freeze trimmed.sqlite --label "Training <date>"`, or right-click → Freeze database… in
  the GUI).  Removing `fee_above` / `fee_below` on the profile classes, `fee_above_co2_max_*` or the storage window
  parameters makes the database look incomplete at the current data version, and the next migration (the GUI
  refresh, `flextool-run --migrate`) would add them back.  A frozen database at the current version is left
  unchanged.
- **Removing a definition removes its values** in every alternative, and removing a class removes its entities.
  List the values of the items first and decide whether the case still says what it should.
- **How**: with `spinedb_api`, build a `SchemaItems(classes, definitions, value_list_entries, parameter_groups)`
  and call `remove_schema_items(db, items)` (`flextool/update_flextool/extensions.py`) inside
  `open_database_mapping(url)` (`flextool/update_flextool/db_handle.py`), then `db.commit_session(...)`.  It removes
  definitions, classes with everything on them, list entries and the lists they empty.  In the Spine database
  editor: delete the definitions in the parameter definition table and the classes in the entity tree, then commit.
- **Afterwards**: run every training scenario.  The engine reader adds every class and definition of the shipped
  schema that the database lacks, with the shipped default (`SpineDbReader._add_shipped_fallback` in
  `flextool/engine/input/_spinedb_reader/`, core items included), so a removed item behaves as an unset one.  A
  scenario whose values were removed gives different results; compare them with the untrimmed copy where it
  matters.

## Suggested list (class: items)

Every item below is optional: its default is empty (the feature is off) or a method default, so none breaks a run
(checked by removing all of them from a core-only copy of the test database and running a plain, a two-period
investment, a rolling, a network, a nested and a CHP scenario).  The method defaults the reader then uses are given
in brackets; keep the item if the training needs another choice.

**Fees and price variants**
- `connection__profile`, `storage__profile`, `unit__node__profile`: `fee_above`, `fee_below`
- `group`: `fee_above_co2_max_annual`, `fee_above_co2_max_cumulative`
- `commodity`: `price_method` [price], `price_ladder_annual`, `price_ladder_cumulative`; list `price_method`
- `storage`: `other_operational_cost_method` [discharge_only]; list `other_operational_cost_methods`

**Ramps and start-ups** (the whole `tech_advanced` parameter group)
- `unit`: `startup_method` [no_startup], `startup_cost`, `min_uptime`, `min_downtime`, `minimum_time_method`, `delay`
- `connection`: `startup_method` [no_startup], `startup_cost`, `delay`
- `unit__inputNode`, `unit__outputNode`: `ramp_method` [none], `ramp_speed_up`, `ramp_speed_down`, `ramp_cost`
- `unit__inputNode`: `startup_energy`, `startup_input_method` [just_input]
- lists `startup_methods`, `minimum_time_methods`, `ramp_methods`, `startup_input_methods`

**Conversion detail**
- `unit`: `conversion_method` [constant_efficiency], `min_load`, `efficiency_at_min_load`,
  `piecewise_linear_efficiency`; list `conversion_methods`
- `unit__inputNode`: `input_share_max` [1], `input_share_min` [0], `conversion_flow_coeff` [1]
- `unit__outputNode`: `max_share_of_capacity` [1], `min_share_of_min_load` [0], `conversion_flow_coeff` [1]

**Storage detail**
- `storage` and `group`: `storage_max_advance_time`, `storage_max_delay_time`, `storage_balance_window`
- `storage`: `storage_state_reference_value`, `storage_state_reference_price`, `storage_solve_horizon_method`
  [free], `storage_binding_method` [bind_forward_only], `storage_nested_method` [fix_nothing],
  `storage_nested_shortfall_penalty`, `self_discharge_loss`, `unit_conversion`, `unit_of_measure`; lists
  `storage_solve_horizon_methods`, `storage_binding_methods`, `storage_nested_method`

**Node detail**
- `node`: `annual_flow`, `peak_inflow`, `inflow_method` [use_original], `penalty_method` [regular],
  `unit_of_measure` [MWh]; lists `inflow_methods`, `penalty_methods`

**Model and solve settings**
- `model`: `small_number_threshold` [0.0001], `max_flow_for_unconstrained_variables` [1e6],
  `discount_offset_investment` [0], `discount_offset_operations` [0.5]
- `solve`: `solver_arguments`, `solver_precommand`, `solver_mip_gap`, `scaling` [full]; list `scaling_modes`

**System and outputs**
- `group`: `has_inertia` [no], `inertia_limit`, `penalty_inertia`, `co2_max_nested_method` [evenly_over_time],
  `print_dispatch`, `print_indicators`; list `co2_max_nested_methods`
- `unit__inputNode`, `unit__outputNode`: `inertia_constant`
- `model`: `output_horizon` [no]
- the `output` parameter group once its items are gone

**Flow groups** (when the training uses neither the dispatch-plot grouping nor flow limits)
- classes `flowGroup`, `flowGroup__unit__node`, `flowGroup__connection__node`, `flowGroup__storage` (with them the
  flow limits, their fees and `flow_aggregator`); list `flow_aggregator_methods`; parameter group `flow_limit`

**Unused value lists**: `optional_output`, `results`, `has_invest` (no definition refers to them).

## Keep

- `storage_nested_method`, `co2_max_nested_method` and `solve.plans_to_lower_solve_periods` when the training has
  nested solves: without them no storage or CO2 plan is handed down.
- `storage_binding_method` when a storage must close its cycle (the default only binds forward).
- Value lists of definitions that stay (`yes_no` is shared by `is_DC`, `print_*` and others), and the list entry
  that is a remaining definition's default.
- `model.version` and the structural parameters with no default the scenario needs: `model.solves`,
  `solve.period_timeset`, `solve.realized_periods`, `timeset.timeline`, `timeset.timeset_duration`,
  `timeline.timestep_duration`, `node.inflow`, `profile.profile`, and the existing capacity and cost parameters the
  case uses.
