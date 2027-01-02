# The engine pipeline

`flextool/engine/` is FlexTool's in-memory optimization engine. It reads a
Spine input DB (or an in-memory test fixture) into one typed dataclass,
derives the per-solve sets and parameters, builds an LP feature by feature
on the `polar_high` eDSL, solves it with HiGHS via `highspy` and hands the
solution to the next solve of the cascade and to `process_outputs`. The
folder map is `flextool/engine/README.md`; the whole-system picture and the
cross-cutting invariants are in [architecture.md](architecture.md).

**Where to read**

| Task | Sections |
|---|---|
| Add a model parameter | [Where to start when…](#where-to-start-when), architecture [Parameter shapes](architecture.md#parameter-shapes-dt-broadcasting), [Solve-step aggregation](architecture.md#solve-step-aggregation-new_stepduration-of-a-solve), [autoscale registry](architecture.md#layers-bottom-up) |
| How the input reaches the engine | [Data sources](#data-sources), architecture [The input of a run](architecture.md#flextoolinput_data-the-input-of-a-run) |
| Add a constraint / variable / objective term | [LP build](#lp-build-modelcore-and-the-feature-modules), [Feature flags](#feature-flags-and-required-fields), [Equation headers](#equation-headers) |
| Add an optional model feature | [Where to start when…](#where-to-start-when), [Feature flags](#feature-flags-and-required-fields) |
| Change a preprocess emit / derive | [Emitters](#emitters), [Vectorized per-roll emit](#vectorized-per-roll-emit), [FlexDataProvider](#flexdataprovider-and-override-translator) |
| Change solve orchestration, warm start, Benders | [Per-solve pipeline](#per-solve-pipeline), [Solve modes](#solve-modes) |
| Prices of a solve with integers | [The second solve](#the-second-solve-of-a-problem-with-integers) |
| Change rolling / nested / stochastic handoff | [Solve-to-solve handoff](#solve-to-solve-handoff), [Realized timeline](#realized-timeline-running-totals-end-states), [Where a sub-solve's storage starts](#where-a-sub-solves-storage-starts), [Stochastic branches](#stochastic-branches) |
| Storage behaviour | [Worked example: storage](#worked-example-storage), [Where the storage chain ends](#where-the-storage-chain-ends), [RP coupling](#rp-blended-weights-inter-period-coupling) |
| `reduce_*_detail_method` | [Solve-level detail reduction](#solve-level-detail-reduction) |
| Axis dtypes and joins | [Enum-dtype axis convention](#enum-dtype-axis-convention), [Entity-union axis](#entity-union-axis) |
| Outputs | architecture [Output writers read only memory](architecture.md#output-writers-read-only-memory-one-run-per-work-folder), [Solution extraction](architecture.md#solution-extraction), [Output-writer shape adaptation](#output-writer-shape-adaptation) |
| Schema change & migration | CONTRIBUTING.md "Updating the Data Structure", architecture [update_flextool](architecture.md#flextoolupdate_flextool-migration-and-updates) |
| Numerical trouble | architecture [Numerical scaling](architecture.md#numerical-scaling), [Solve acceptance](architecture.md#solve-acceptance) |

!!! note "Two repositories"
    `polar_high` is the standalone LP eDSL — sets, parameters,
    variables, lazy constraint composition, warm-LP machinery, the
    autoscale range readout and Layer 3, and the Benders cut / recourse
    primitives. It knows nothing of FlexTool. `engine` is the
    FlexTool-side glue: the shape of FlexTool's data and model.

## Per-solve pipeline

```mermaid
flowchart TD
  src["InputData<br/>(the scenario's input)"] --> reader
  reader["SpineDbReader<br/>(tests: InMemoryReader)"] --> overlay
  overlay["_apply_db_overrides<br/>(direct + derived ports)"] --> emit
  emit["preprocess/emit/ + preprocess/params/<br/>(sets &amp; params, Provider-first)"] --> provider["FlexDataProvider<br/>(in-memory transport)"]
  provider --> flex["FlexData<br/>(polars frames + Params)"]
  flex --> build["build_flextool(m, d)<br/>feature-gated LP build"]
  build --> prob["polar_high.Problem<br/>(or WarmProblem)"]
  prob --> highs["HiGHS via highspy"]
  highs --> sol["Solution"]
  sol --> capture["build_handoff_from_solution<br/>→ SolveHandoff"]
  capture -->|next sub-solve| overlay
  sol --> outputs["process_outputs.write_outputs"]
```

The steps, with their modules, are listed in `flextool/engine/README.md`
("Pipeline"). Side-paths off this trunk:

- **Rolling-horizon / nested**: every iteration loops back through
  `overlay` carrying a `SolveHandoff`. An identical next sub-solve
  re-solves the live `WarmProblem`; any other is built cold
  ([Warm-start cascade](#warm-start-cascade-polar_highwarmproblem)).
- **Stochastic branches**: `solve/_stochastic.py` decorates per-solve
  active-time lists with branch-suffixed periods before `overlay`
  sees them ([Stochastic branches](#stochastic-branches)).
- **Spatial Benders**: `solve/_benders.solve_benders`
  ([Spatial Benders](#spatial-benders-master-multi-cut-loop)).

### Solve-level detail reduction

`solve.reduce_unit_detail_method` / `reduce_system_detail_method` / `reduce_network_detail_method` (user docs:
entities_and_time.md "Leaving out detail in a solve") are applied in one place:
`preprocess._reduce_detail.apply_reduce_detail(d, unit, system, network)`,
called by the cascade right after `load_flextool` for every sub-solve (`_orchestration._cascade._drive_cascade`). Every
consumer after it reads the reduced data: the online / ramp carry check (`check_online_ramp_carry`, outside
`load_flextool` so that it sees the reduced online set), the realization checks, the Benders split, the cold and
warm build, the handoff and the per-roll outputs. The per-roll emit and the input derivation are not changed.
Which `has_*` flags each level turns off is listed under [Feature flags](#feature-flags-and-required-fields).

- **Copy, not replace.** The transform returns a `copy.copy` of the FlexData with the changed fields set, not `dataclasses.replace`.

    A shallow copy keeps the extra attributes that the cascade and the emit hang on a FlexData (the axis
    vocabulary, `output_static_data`, `reduced_output_features`); `dataclasses.replace` would rebuild the object
    from its fields only and drop them. Unchanged frames are shared. A level that changes nothing returns the
    same object, so the LP is byte-identical.

- **Only clears, prunes, relaxes or folds to full load.** Each part sets its fields to `None` (the field lists `RAMP_FIELDS`, `ONLINE_FIELDS`, `RESERVE_FIELDS`, ... in `_reduce_detail.py`), except `relax_integrality` (integer online columns continuous), `relax_whole_units` (capacity of connections in any size), the full-load efficiency of `min_load_efficiency` and multi-line `piecewise_linear` units under `online*` (a constant_efficiency unit: `p_slope + p_section / W`, `p_section = 0`, `W` the weighted output one unit online gives at full output, `_unit_widths`; a multi-line unit leaves `process_piecewise` and its lines with `p_slope = 1/η(1)` (`W = 1`) or `max_g(α_g·W + β_g) / W`, `_full_load_piecewise`; the full model's fuel at full output and its input limits; module docstring "Full-load efficiency"; under `*_min_limits` the same fold for the `min_load_efficiency` units with a negative `p_section`, `_falling_min_load_eff`, which also leave `process_min_load_eff`) and the pruning of online variables without a use.

    Under the `integers*` levels, `online_uses` lists, on the data after the level's removals, the uses of each
    process's online variables (`ONLINE_USES`: start-up cost, min load / min_share_of_min_load floors, min up / down
    times, the min_load_efficiency section, a written user constraint with `constraint_online_coeff`, a reserve,
    inertia, ramp limits, the parent's commitment pin; non-anticipativity ties are no use). The processes
    without a use lose their online variables: `_prune_online` filters the rows of `PRUNE_FIELDS` (the online sets
    and their parameters, the carry and pin, the min-time sets, `p_startup_cost`) to the other processes, and
    clears `dt_online_carry` with the last carried commitment (`ReduceReport.removed["online_unused"]`). The
    reserve use is conservative: maxFlow and the connection reserve rows hold the same reserve terms without the
    units online, so a reserve-only unit could be pruned too; it keeps its online variables, as the user docs say.
    `test_reduce_detail_online_uses.py` classifies every model reader of the online sets / variables (a new
    reader must be added as a use or as no use) and checks that pruning gives the optimum of the same units
    authored as `no_startup`.

    `test_reduce_detail.py` and `test_reduce_system_detail.py` check that every FlexData field of a feature is in
    its list by name, and for the system and network features also by the columns the frames hold. A new field of a feature
    must be added there.

- **Warm start.** `relax_integrality` and `relax_whole_units` are FlexData fields in `_warm._STRUCTURAL_FIELDS`, so a warm LP built under one integrality is never reused under the other.

    The level strings are not fields: two sub-solves whose reduced data are identical may share a warm LP.

- **Run log and run status.** The cascade prints one info line per solve at its first roll (`_reduce_detail.summary_line`: what each level left out and the interaction notes, `ReduceReport.notes`), logs the dropped user constraints as warnings, and records `reduced = {unit, system, network, summary}` on the run-status entry of every roll (`RunRecorder.solve_reduced`); `summary` is the line on the solve's first roll and None on the later ones.
- **Outputs.** The static sets of the last sub-solve come from its pre-transform data (`output_static_view`), so a reduced last solve keeps the tables of earlier full solves.

    The cells of a left-out feature in a reduced solve's steps are emptied after the tables are built
    (`process_outputs.reduced_cells`): the cascade sets `reduced_output_features` on the reduced data, the per-roll
    writer writes it as the report `reduced_detail`, and `write_outputs` maps the markers onto
    the realised steps and periods (from the solve-keyed sets before `drop_levels`) and empties the rows of the
    feature tables (`FEATURE_TABLES`). Unreduced solves write no marker, so their tables are unchanged.

    A whole feature is one whose `OUTPUT_FEATURES` fields the transform cleared; `online` is keyed on the online
    sets alone (`process_online*`), since the carry and pin fields lose all their rows when every carried process
    is pruned while others keep their online variables. Online variables pruned for some processes only are
    per-entity markers (`output_entities` → `reduced_output_entities`): the marker's `entity` column holds the
    process (null for a whole feature), `read_reduced_markers` gives `(feature, entity)` keys, and
    `mask_reduced_cells` empties only that entity's column in the steps of the solves that pruned it. A period
    realised by both a keeping and a pruning solve keeps its average, with the pruning solve's steps in it as
    zeros (the same convention as whole features). The static online sets of the outputs keep every process that
    some solve so far kept (`output_static_view(…, online_gone_everywhere)`, `online_gone`).

- **Carry across levels.** The realized end records its producer's unit level (`RealizedEnd.unit_detail`) and the processes the producer left without online variables (`RealizedEnd.online_left_out`: all online processes under `online*`, those without a use under `integers*`).

    A solve that keeps online variables and continues the ramp flow of such a producer drops that flow for those
    processes only and starts their ramp and commitment cold (`cold_start_online_flow_carry`). Any other online
    process with a carried ramp flow but no online carry is a real inconsistency: `check_online_ramp_carry`
    raises for it.

## FlexData — the central data carrier

`FlexData` (`preprocess/flex_data/_container.py`) is a `@dataclass` of about 400
fields. Nine are positional and always present (the time / weighting / node
floor); every other field defaults to `None` and is filled in only when
the scenario exercises the corresponding feature.  The package
`preprocess/flex_data/` re-exports the public names; its modules are the
container, the shared readers (`_readers`), the feature loaders (`_load_*`,
`_coarse`), `load_flextool` (`_load`), the DB-direct passes (`_db_overrides`)
and `build_handoff_from_solution` with its helpers (`_handoff*`).

The naming convention is documented on the class:

- Sets — index frames, `pl.DataFrame`, no prefix. Example:
  `nodeBalance`, `process_source_sink`, `pss_dt`, `nodeState`,
  `cdt_eq`, `dtttdt`.
- Parameters — numeric `polar_high.Param`, `p_*` prefix. Example:
  `p_inflow`, `p_unitsize`, `p_commodity_price`, `p_step_duration`.
- Variables created later by `build_flextool` are `v_*` for primal
  and `vq_*` for slack.

The contract carried throughout the engine: **a field is either populated
with a frame / Param, or it is `None`**. An *empty* frame is legal — it
signals "this feature class is enabled, but no rows in this partition"
(e.g. `process_source_sink_noEff` empty because every process is in the
eff partition). `None` always means "loader didn't touch this field".

How a DB-authored parameter is mapped onto the Param's axes
(`_param_shapes/`, `PARAM_ALLOWED_SHAPES`, `resolve_param_shape`) is in
architecture.md [Parameter shapes & `(d,t)` broadcasting](architecture.md#parameter-shapes-dt-broadcasting).
The resolver reads each Map level's `index_name` from the DB because a
`Map[time, period]` and a `Map[period, time]` have the same polars column
names but opposite axis semantics.

### Data sources

The loaders are stacked on two protocols defined in `input/_input_source.py`:

| Source | Implementation | When used |
|---|---|---|
| `CsvSource` | `_input_source.py` | Path wrapper for a sub-solve's work folder (`input/` + `solve_data/`). `load_flextool(path_or_csv_source, provider=..., db_reader=...)` forms the provider keys from its directories and reads the provider, never the files. |
| `SpineDbReader` | `_spinedb_reader/` | The reader of the run's `InputData`; without one it loads the scenario of the database it is given. It opens nothing itself. Returns one polars frame per `(entity_class, parameter_name)` pair. Consumed by the override chain in `_apply_db_overrides` and by `run_chain_from_db`. |
| `InMemoryReader` | `_inmemory_reader.py` | Same `InputSource` protocol as `SpineDbReader`, driven by an in-memory dict-of-frames fixture. The vehicle for fast unit tests under `tests/engine/`. |

How a run's input is read, stored and changed on its way to the reader is in architecture.md,
[The input of a run](architecture.md#flextoolinput_data-the-input-of-a-run).

**Database extensions.**  `InputData` has the entity classes and
parameter definitions of the shipped schema that the database lacks (an extension it does not have installed,
`update_flextool/extensions.py`): a class without entities and a definition with its shipped default and no values.  A database without
an extension therefore reads as a full one in which that extension's parameters are unset (the same LP,
`tests/engine/test_extension_lp_identity.py`).

**The defaults.**  There is no single place where a parameter's default is applied, and the engine runs only a database
with FlexTool's defaults.  `input_data._database_checks.check_defaults` refuses another one where a scenario is loaded
(`input_data.load_input`); `InMemoryReader` gives the shipped defaults.  The readers rely on it:
- `SpineDbReader.parameter` fills the database's default in for a parameter whose stored values are all scalars;
- `_param_shapes/_source.py::_try_parameter_frame` drops the default once one entity of the class has a value, for the
  shape-resolved parameters that ship with one, and each reader fills it in itself;
- the frames of `input_derivation/_specs.py` hold explicit values, and the engine's own constants stand for the rest.

`tests/engine/test_engine_defaults.py` ties the constants, and what a whole model reads, to the shipped schema.  Do not
take a per-reader fill-in for support of changed defaults.

**The storage view** (`input/_storage_view.py`, data version 85).  The engine does not read the `storage` class: the step
`input/_storage_step.py::with_storages` gives an input with the storages in the node vocabulary that it has always used.  A
`node_is_the_storage` storage S on node X gives X `node_type` storage and S's parameters under their node names
(`unit_size_energy` → `virtual_unitsize`, `number_of_existing_storages` → `existing`, `invest_cost_energy` →
`invest_cost`, …), `storage__profile(S, p)` becomes `node__profile(X, p)` and `group__storage(g, S)` becomes
`group__storage_node(g, X)`, which only `group_entity` (investment, retirement and cumulative limits) reads.
Only a `unit_conversion` or the square root of an efficiency makes new numbers.  The representative-period tools
make their input with the same step (`representative_periods/_built_in_storages.py`).
`InMemoryReader` is below the view.  The input errors of storages (several nodes, a node that is not a
`balance` node, two storages on a node, no `unit_size_energy`) are raised there; W-0313 names a storage without
an active node.
The view also projects two internal classes that only the outputs read: `storage__state_node(S, n)` (the node that
holds S's state; for `node_is_the_storage`, its own node) and `storage__internal_entity(S, e)` (the internal
entities of a built-in storage; none for `node_is_the_storage`).  The projections fill the FlexData fields
`storage_state_node` and `storage_internal_entity` (both in the CSV dump), and `read_sets` turns them into
`s.storage_state_node` and `s.storage_internal`: the `storage_*` writers re-key their node-keyed calculations to the
storage through the first (`out_storage.by_storage`), and `out_storage.hide_internal_entities` drops the second
from every other result table.  The LP reads neither.
A built-in storage S on node X (`storage_method` `round_trip_combined_limit`, `round_trip_simultaneous_allowed`,
`round_trip_exclusive_mip`, `charge_only` or `discharge_only`; `_built_in` in the view; `with_storages`
writes it into the input object) becomes an internal node `S|state`
(node_type storage, S's parameters as above, its `inflow` and penalties, `penalty_method` `up_only` / `down_only` /
`regular` / `off` from the sign of the inflow) and an internal connection `S|flow` X → `S|state` (`S|state` → X for
`discharge_only`): efficiency √`efficiency` for the `round_trip_*` methods and `efficiency` for the one-way ones,
`virtual_unitsize` `unit_size_flow` (measured at the output of each arc), the storage's `availability` (the
same share as the state node's), `transfer_method` from the method (`_storage_view.TRANSFER_METHOD`;
`no_losses_no_variable_cost`, one signed flow, for a `round_trip_simultaneous_allowed` storage with `efficiency` 1
and no variable cost: `_signed_flow`), the `*_flow` costs, the lifecycle and an `invest_method` without limits.  The
outputs report the connection under S (`s.storage_flow`: `storage_flow_*`, `storage_flow_capacity_ed_p`, the flow
part of `cost_storage_*`, *From / To storages* in `node_dt_ep`, `from_storage` / `to_storage` in
`nodeGroup_flows_*`) and the state node's slack as `storage_slack_*`.
`BuiltInStorage` lists each storage's internal entities and values generically (`entities`, `values`), so
`with_storages` writes every method the same way.  Three more internal classes reach the model through
FlexData: `storage__tie` (`storage_tie`: the `storage*Tie` rows of `model/_storage_ties.py`, equal counts of energy
and the tied flow connection), `storage__combined_limit` (`storage_combined_limit`:
`combinedFlowLimit` in `core/_flows.py`, over the connection's two arcs) and
`connection__cost_sink` (`connection_cost_sink`: the arcs `apply_varcost_params` keeps for
`other_operational_cost_method`).  A `round_trip_exclusive_mip` storage's connection has `transfer_method`
`exclusive_mip` (one `v_exact_forward` binary per step, `model/_exact.py`).  The one-sided slack reaches
`_declare_variables` as `nodeBalance_penalty_up_off` / `_down_off`.  `group__follow_node` (`group_follow_node`)
puts a built-in storage's state node in every group of its node; only the structural group roles read it, through
`flex_data.structural_group_node` (stochastic nodes: `_non_anticipativity`, `coarse_tie_straddles`; region nodes:
`_region_filter.load_region_membership`) and, on the emit route, `STRUCTURAL_GROUP_NODE_CLASSES` (the coarse blocks
in `emit/_blocks`, the stochastic members of `_pdt_lookup.stochastic_members`, the
directory region filter).  Every other role reads `group_node` and sees only the storage's node.
A storage in its own `unit_of_measure` with `unit_conversion` c is converted in the view only
(`to_state_unit`, `ROUND_TRIP_CONVERTED`), and its state node takes
the unit it is in.  The model sees c in one place: `storage_group_scale` (1/c of a built-in storage's state node)
scales the state node's capacity terms in every group capacity row (`model/_common.group_scale`).  The outputs
divide the state side back (`out_storage.state_conversions`, `to_storage_unit`).
A built-in storage's charge and discharge take profiles, user-constraint coefficients and reserves on its internal
parts.  A built-in storage's one connection needs two internal classes to keep a profile or a coefficient
to one arc: `connection__profile_sink` (connection, node, profile; read on the emit route by `emit/_arc_unions` and in
the projection by `params/_projection/_process._profile_method_arc`) and `connection__coeff_sink` (connection; read by
`p_flow_constraint_coef_from_source`, which drops the source leg, and by `apply_derived_b`, which trims
`flow_constraint_idx`).  `StorageView.reserve_links` writes each `reserve__upDown__storage` on the
connection at the storage's node, and `StorageView.flow_group_links` each `flowGroup__storage` as the connection's
`flowGroup__connection__node` there (the connection-member code then counts it; the results name it by its storage,
`out_storage.STORAGE_NAMED_SETS`).  `profile_flow_{upper,lower}_limit_reserve` (`core/_profiles.py`)
hold a built-in storage's net reserve within its charge or discharge profile (its profile rows carry no reserve), any other
connection's reserve at the source of a profiled arc, and that of a unit whose input and output are one flow when both hold reserve
the same way.

`FlexInputSource` (work-folder shaped) and `InputSource` (per-parameter
frame) are deliberately two protocols: the first names the sub-solve's
directories (the paths the provider keys are formed from), the second
requests one parameter at a time. `load_flextool` takes both:
the work folder (`source`) and a required `db_reader`. The bulky
pre-computed sets come from the sub-solve's `FlexDataProvider`, the
parameters the override chain owns from the reader. The loader is
provider-only: it never reads `input/` or `solve_data/` on disk, so a dump
or stale CSVs in a reused work folder cannot change a run (Rule 4 of
`tests/engine/test_meta_provider_invariants.py`; architecture.md
[CSV dump](architecture.md#csv-dump)).

## LP build: `model/core/` and the feature modules

`build_flextool(m, d)` builds the LP into the `polar_high.Problem` `m`
from the `FlexData` `d`. Its body is a table of contents: a list of
steps run in order, each taking the `_Build` context `b` (the problem,
the data, the `has_*` feature flags, shared index sets, variables and a
few shared expressions):

1. `_prepare` — declares the dense axes, sets the `has_*` flags from the
   data, checks required fields and builds the shared index sets
   (`pss_dt`, `nodeBalance_dt`, `nodeState_dt`, …).
2. `_declare_variables` — the one place where the decision space is
   assembled: core variables are declared here and the feature modules'
   `add_variables(b)` are called from here. Declaration order is the LP
   column order.
3. `_shared_expressions` — expressions read by several families (reserve
   coupling sums, the capacity in service `b.cap` of `_capacity`,
   `op_factor`).
4. One `_eq_<family>(b)` per core equation family, in emit order,
   interleaved with the feature modules' `add_constraints(b)`.
5. `_obj_<family>(b)` and the modules' `objective_terms(b)` return their
   term (or `None`); `build_flextool` sums them in order and calls
   `m.set_objective`.

Every family function starts with an early-return guard on its flag
(`if not b.has_storage: return`), so a feature whose data is empty emits
nothing. The `model/core/__init__.py` docstring is the map: every variable with
its dims and unit, and every equation family in emit order with the
module it lives in. Each row, objective term and variable carries an
`EQ.` / `OBJ.` / `VAR.` header with its formula, so
`grep -rn "EQ. ─── maxFlow" flextool/engine` finds an equation.

**What lives where.** The package `model/core/` holds the core model that
every run uses, one module per equation family: `_prepare` (flags, data
checks, index sets), `_variables` (variables and shared expressions),
`_rp_storage`, `_node_balance`, `_flows` (maxFlow, maxOutputSum, fixed_flow_share;
`model/_fixed_shares` writes each limit of a unit that it splits in one row),
`_ramp`, `_invest` (investment maxima), `_conversion`, `_co2`,
`_user_constraints`, `_storage_state`, `_profiles` and `_objective`;
`_storage_links` holds the storage helpers several of them read,
`_context` the `_Build` context and the required-field tuples, `_build`
the table of contents.  `core/__init__.py` re-exports the public names
only: code that needs a private helper imports it from its module. An optional feature that brings its own variables or rows
lives in its own module, exposing the parts of the interface it needs —
`add_variables(b)`, `add_constraints(b)`, `objective_terms(b)`:
`_online` (unit commitment), `_unit_floors` (minimum load and
reserve headroom), `_reserve`, `_group_slack` (capacity margin, inertia,
non-synchronous share), `_cumulative_invest` (investment floors and
group / cumulative / flow-group limits), `_commodity_ladder`,
`_dc_power_flow`, `_n_1_security` (the flows after each outage; its
`rows_to_write` alone decides which rows are written: `FlexData.n_1_rows` when set, else all
`candidates`), `_n_1_injection` (outages of units, storages and links that leave the network: the
hypothetical deployment of the reserve; a unit that `fixed_flow_share` splits over several nodes fails and deploys at one *split node*, `FlexData.n_1_split_node`, which is not on the node axis: `at_split_nodes` maps a node of the unit to it; `_replacing` alone says who can provide it, for the rows, the reports and the verdict; `blocks_to_write` alone decides which outages and steps get one: `FlexData.n_1_injection_blocks` when set, with the rows of lines `n_1_injection_rows`, else all; its `plan` also makes the table of the switched lines after these
outages, because their bounds need the largest loss, which is known on the build only and is never more than the larger of what can leave the node and the capacity that exists, of an `existing` that stands for no limit what a profile forces (`flex_data/_node_power.py`);
`_n_1_flows` gives the flows after each outage and the losses that reserve does not cover from a solution (`_n_1_deployment`: the most that the lines can bring; `outages_not_covered`: the outages without a block for which a solution has no deployment), `_n_1_check` the rows and blocks that a
solution breaks), `_free_capacity` (new lines in whole units beside a line that splits the network: their free
capacity in its reserve requirement, with N-1 security or without it), `_exact` (direction switch of `exclusive_mip` connections),
`_n_1_switched` (the unknowns after an outage where the solve decides which AC lines are there: one transfer per such line, outage and step,
written with the first row of the outage that needs them, and for its own sake for an outage that a retirement can turn into a split, `n_1_switched_block`; the derivation is in
`flex_data/_n_1_switched.py`. `_n_1_flows.as_built` gives the reports and the check the data with the factors of the network that a solution built, and
`n_1_unchecked`, the lines that it knows nothing about: a pair without a factor is never read as one without an effect),
`_whole_units` (the capacity decisions of the processes in `process_whole_units` as whole units),
`_delay` (delayed inputs, used by `conversion_indirect`) and
`_non_anticipativity` (stochastic ties).
Small helpers shared by these live in `_common`. A term that asks what a process takes from or gives to a
node reads the flow from `_common.net_flow`, and code that evaluates a solution from
`engine/output/_coarse_flows.net_flow_values`: the reverse flow of a one-variable connection
(`v_flow_back`) has no arc of its own, so `v_flow` alone leaves it out. `_capacity` builds the
capacity in service once per solve (`b.cap`, below); every family that
reads an investment or a retirement takes its frames and sums from there.

**Emit order is part of the LP.** Row and column order decide which
alternate optimum the solver returns, so moving a step in the table of
contents (or a variable in `_declare_variables`) changes results on
degenerate models. Check the effect with `tools/lp_snapshot.py`
(CONTRIBUTING.md "LP snapshot gate").

### Feature flags and required fields

`_prepare` sets one `has_*` flag per feature on the `_Build` context from
its switch field on `FlexData`. The data each feature needs is a
module-level tuple in `model/core/_context.py`:

```python
ALWAYS = ("dt", "nodeBalance",
          "p_step_duration", "p_timestep_weight", "p_inflation_op", "p_period_share",
          "p_inflow", "p_penalty_up", "p_penalty_down")
PROCESSES = ("process_source_sink", "process_source_sink_eff", "process_source_sink_noEff",
             "flow_to_n", "flow_from_commodity_eff", "flow_from_commodity_noEff",
             "p_unitsize", "p_flow_upper", "p_slope", "p_commodity_price")
STORAGE = ("nodeState", "dtttdt", "p_state_upper", "p_state_unitsize")
ONLINE = ("process_online", "p_online_dt", "p_min_load",
          "dtttdt", "p_process_existing_count")
# ... INDIRECT, CO2_CAP, CO2_CAP_CUMULATIVE, USER_CSTR, PROFILES, MINLOAD_EFF,
#     STARTUP_COST_LINEAR, STARTUP_COST_INTEGER, RAMP, INVEST, DIVEST
```

`_prepare` runs `_check(d, ALWAYS, "always")` and `_check(d, TUPLE, "name")`
for every active flag. The check is **fail-fast**: a set switch with a
required field at `None` raises `ValueError`, never a silent degrade.

| Flag | Switch field | Required tuple | Adds |
|---|---|---|---|
| (always) | — | `ALWAYS` | `vq_state_up/down`, `nodeBalance_eq`, balance slack penalty. |
| `has_proc` | `process_source_sink` | `PROCESSES` | `v_flow`, flow terms of `nodeBalance_eq`, `maxFlow`, `maxOutputSum` (indirect units), `fixed_flow_share` (`p_arc_fixed_flow_share`), commodity cost. |
| `has_indirect` | `process_indirect` | `INDIRECT` | `conversion_indirect`, `minInputShare`. |
| `has_co2_price` | `flow_from_co2_priced` | — (warns and skips without price / content) | CO2 price term in the objective. |
| `has_co2_cap` / `has_co2_cap_cumulative` | `flow_from_co2_capped[_noEff]` / `flow_from_co2_capped_cumulative[_noEff]` | `CO2_CAP` / `CO2_CAP_CUMULATIVE` | `co2_max_annual` / `co2_max_cumulative`. |
| `has_user_cstr` | `cdt_eq` / `cdt_le` / `cdt_ge` | `USER_CSTR` | `process_constraint_{equal,less_than,greater_than}[_period\|_period_total]` (`_period`: one row per period for constraints without flow or state terms; `_period_total`: one annualised row per period for `constraint_period_method` *period_total*, `constraint_period_total`). |
| `has_profile` | `process_profile_{upper,lower,fixed}` | `PROFILES` | `profile_flow_*` bounds on `v_flow`. |
| `has_storage` | `nodeState` | `STORAGE` | `v_state`, state change in `nodeBalance_eq`, `maxState`, start binding, state profiles, reference value. |
| `has_rp` | `nodeState_rp` | — | Representative-period inter-period state coupling (`_eq_rp_storage_chain`). |
| `has_nsb` | `nodeStateBlock` | — | `bind_intraperiod_blocks` nodes: `stateConstantWithinBlock_eq`, `nodeBalanceBlock_eq`. |
| `has_coarse` | `nodeCoarse` + `node_coarse_step` | — | Nodes of coarse `new_stepduration` groups: `nodeBalanceCoarse_eq` (the summed `nodeBalance_eq` terms per coarse step), `stateConstantCoarse_eq`. |
| `has_online_{lin,int}` | `process_online_{linear,integer}` | `ONLINE` | `_online`: `v_online`, startup / shutdown, uptime / downtime; `_unit_floors`: min-load floors. |
| `has_minload_eff` | `process_min_load_eff` | `MINLOAD_EFF` | min_load_efficiency section terms. |
| `has_piecewise` | `process_piecewise` | `PIECEWISE` | `conversion_piecewise` (multi-line `piecewise_linear` units; `conversion_indirect` skips them). |
| `has_startup_cost_{lin,int}` | `pdt_online_{linear,integer}` | `STARTUP_COST_*` | Startup-cost objective term. |
| `has_ramp` | any `process_source_sink_ramp_limit_*` | `RAMP` | Ramp-up / ramp-down constraints. |
| `has_{invest,divest}_{p,n}` | `pd_{invest,divest}_set` / `nd_{invest,divest}_set` | `INVEST` / `DIVEST` | `v_invest` / `v_divest`, investment maxima, annuities. |
| `has_reserve` | `reserve_upDown_group` | checked in `_reserve` | `_reserve`. |
| `has_capacity_margin` / `has_inertia` / `has_non_sync` | `_group_slack.has_*` | — | `_group_slack`. |
| `has_cumulative_invest` | `_cumulative_invest.has_feature` | — | `_cumulative_invest`. |
| `has_ladder` | `_commodity_ladder.has_feature` | — | `_commodity_ladder`. |

The DC power-flow, exact-connection, delay and non-anticipativity modules
gate on their own data (`_dc_power_flow.has_feature`, `_n_1_security.has_feature`, `_exact.has_feature`
(`process_exact`), `_delay.has_feature`, `period_branch_full` /
`pd_non_anticipativity`).

A solve's `reduce_unit_detail_method` / `reduce_system_detail_method` / `reduce_network_detail_method` turns flags
off by clearing their switch fields before the build ([Solve-level detail reduction](#solve-level-detail-reduction)): `online*` clears the
`has_online_*`, `has_minload_eff` and `has_startup_cost_*` switches, `*ramps` the `has_ramp` switch and the
ramp-cost set, `*min_limits` the min-load and min-time sets, `reserves` the `has_reserve` gate, `inertia` /
`non_synchronous` the group sets behind `has_inertia` / `has_non_sync`, `n_1` (network) the N-1 fields, and `dc_power_flow` (network) those and the DC sets.
`integers*` keeps the online flags and sets `relax_integrality`, which `_online` and `_exact` read as
`integer=not d.relax_integrality`. `whole_units` (network) sets `relax_whole_units`, which `_dc_power_flow` reads for `v_line_in_service`, and
with which `_whole_units` adds nothing. The capacity margin is never cleared.

**Dense axes.** `_prepare` also declares FlexTool's dense trailing axes,
`m.declare_dense_axes(("d", "t"))` — `(period, timestep)`. polar-high then
builds the canonical matrix by the block-COO slice path: the pre-sorted
dense axis is sliced as contiguous numpy blocks and the coefficient factors
are multiplied with ufuncs, instead of wide relational joins; `Sum`-wrapped
chains (the `Sum`-heavy nodeBalance / reserves / co2 families) evaluate in
one pass via a captured `SumBlockMeta` recipe. The output is bit-identical
to the plain polars path; the gain is the build's peak memory and wall time.

### Equation headers

Every row family, variable and objective term carries a header comment
directly above its `add_cstr` / `add_var` call (or the term it returns),
and the generated [formulation page](../formulation.md) is built from these
headers (`flextool/docs_build/formulation.py`, the one reader of this
grammar; `tests/docs/test_header_grammar.py` checks it):

```python
        # ─── EQ. ─── maxOnline_{linear,integer} ──────────────────────────────
        # ─────────────────────────────────────────────────────────────────────
        # v_online[p,d,t] − Σ v_invest_p[p,d′] + Σ v_divest_p[p,d′]  ≤ existing_count[p,d]
        #   ∀ (p,d,t) ∈ p_idx
        # Units online cannot exceed the units built.
```

- **First line:** `# ─── KIND. ─── names ───`, `KIND` one of `EQ`, `VAR`,
  `OBJ`. When the names do not fit, continuation lines follow: `#` and 13
  spaces, then more names, until a line that ends in `─`.
- **Names** are separated by ` / `, `, ` or `;`. A `(…)` part is a
  qualifier and is dropped (`v_flow (coarse processes)` is `v_flow`); a
  `label:` before a name is dropped (`<family>_coarse: maxFlow_coarse`).
  `{a,b}` expands to each alternative, `[_x]` is optional
  (`co2_max_cumulative[_path]` is `co2_max_cumulative` and `co2_max_cumulative_path`).
  `{sfx}` is the one declared placeholder (`_linear`, `_integer`);
  `<family>` appears only in a label. Each expanded name is an identifier:
  the row or column name the LP carries (OBJ: the term's name).
- **Free-text header:** a header whose names are words
  (`# ─── OBJ. ─── reserve shortfall ───`) carries the names on the next
  line, `# names: a, b`.
- **Body:** the comment lines that follow, up to the first line that is not
  a comment or the next header; a line of `─` is a rule and is skipped. The
  body starts with the **formula** (the row, `∀` its domain, then the
  symbols it uses, indented) and continues with the **prose** from the
  first unindented line that starts with a capitalised word (`Forces …`,
  `Row rule …`). An indented line in the prose is a formula fragment.
- **One header per family.** A generic row helper carries no header; its
  callers do (`ROW_HELPERS` in the test: `_coarse_flows.add_cstr` /
  `add_twin` / `add_row_rule_cstr`, `_lead_time.period_limit`,
  `core._ramp._ramp_family`, `_cumulative_invest._group_period_limit_online`,
  `_online._add_max_input_flow_online`, `_storage_ties._tie`).
- **Ratchets** (`tests/docs/test_header_grammar.py`): every `add_cstr` /
  `add_var` in `engine/model/` has a header earlier in its function or sits
  in a row helper whose callers have one; every autoscale
  `CONSTRAINT_FAMILIES` / `VARIABLE_FAMILIES` key is a header name, its
  `_coarse` twin, or a key `lookup_cstr` reaches by suffix
  (`PREFIX_REGISTERED`); every `_obj_*` step and `objective_terms` has an
  `OBJ.` header.

### Capacity symbols used in the headers

For a unit, connection or storage node `e` in period `d`:

- `capacity[e,d] = existing[e,d] × virtual_unitsize[e]` when
  `virtual_unitsize` is set, else `existing[e,d]` (MW, or MWh for storage).
  With `virtual_unitsize`, `existing` is the number of units.
- `unitsize[e] = virtual_unitsize[e]`, else `existing` (the largest period
  value), else 1000.
- `existing_count[e,d] = capacity[e,d] / unitsize[e]`: equal to `existing`
  when `virtual_unitsize` is set; otherwise 1 (less in a period whose
  `existing` is below the largest, 0 without existing capacity).
- `invest_*`, `retire_*`, `cumulative_*` and the capacity a construction
  lead time carries are MW (MWh) in every case. `v_invest` and
  `v_divest` are continuous, in units of `unitsize`.
- The capacity in service (`model/_capacity.py`, built once per solve from
  the cohort table `preprocess/params/_cohorts.py`), in units of `unitsize`
  (`state_unitsize` for a storage node):
  - `invested[e,d] = Σ_{d′ : (e,d′,d) ∈ alive} v_invest[e,d′]`: the
    investments in service in `d` — the investment cohort `(e,d′)` is alive
    in `d` when `y_on ≤ y[d] < y_eol`, along the scenario lineage of a fan.
    `y_on` is the start of operation (existing capacity:
    `y_on = y[d0] − age`, `d0` the first period of the run, `age` from
    `age_at_model_start` or `model.start_year − build_year`) and
    `y_eol = round_end_of_life(y_on + lifetime_technical, end_of_life_method)`,
    the `lifetime_technical` of the period the capacity comes online (`d0`
    for existing capacity)
    (`_run_calendar.round_end_of_life`: the nearer period start for
    `closest_seam`, the default, a tie to the later one; the one at or after
    it for `next_seam`, at or before it for `previous_seam`; within
    `YEAR_TOL`; `+inf` for `reinvest_automatic`).  The existing cohort of an
    entity whose `existing` is a period map (`_cohorts.scheduled_existing`;
    a storage's `number_of_existing_storages` map reaches its node or parts
    through the storage view) is the schedule: `age = 0`, `y_on = y[d0]`,
    `y_eol = +inf`, no replacement chain, no salvage
    (`_existing_salvage`); its age is ignored (W-0596) and every period of a
    solve must be in the map (`_existing.check_existing_period_coverage`).
    The `lifetime_method` of an entity is its own, else `reinvest_choice`
    (`_lifetime_roles.LIFETIME_METHOD_DEFAULT`); without a
    `lifetime_technical` it is `reinvest_automatic`, the capacity never ends
    (`_lifetime_roles.resolve_lifetime_method`, applied per entity by
    `_lifetime_inputs._lifetime_method_with_default_lf` and the validators);
  - `prebuilt[e,d]`: the same over the cohorts in service from the start of
    `d` (`y[d] > y_on`), not starting to operate in `d`;
  - `retired[e,d] = Σ_{d′ : (e,d′,d) ∈ retired} v_divest[e,d′] + v_divested_built[e,d]`: a retirement
    of existing capacity decided in `d′` counts in `d` when `y[d′] ≤ y[d]`
    and the existing cohort of `e` is still in service in `d` (none for
    `reinvest_automatic`, which has no end of life); `v_divested_built[e,d]`
    is the model-built capacity retired so far that still counts in `d`
    (`model/_retire_built.py`, `divestedBuilt`: the retirements
    `v_divest_built[e,c,d′]` of each model-built cohort `c` of a
    `reinvest_choice` / `no_reinvestment` entity, `(d′,d) ∈ dd_forward`, while
    `c` is in service in `d`; one column per (entity, period) whatever the
    number of cohorts; absent without such a cohort, so existing-only rows
    keep their terms).  A cohort retires at most what it has
    (`maxDivest_cohort`: the investment of this solve, or the carried size less
    the carried retirements); a chain carries each retirement with its cohort
    (handoff `realized_retire`), so the existing capacity's limit
    (`maxRetired_existing`) counts only the existing cohort's;
  - `retired[e,d]` also subtracts `v_extended[e,d]`, the capacity extended beyond its end of life that is in
    service in `d` (`model/_extend.py`, `extendedCapacity`: each extension `v_extend[e,c,d′]` of a cohort `c`
    reaching its end of life at the start of an investment period `d′`, `(d′,d) ∈ dd_forward`, while
    `y[d] < y_eol(x)` of the extension cohort `x = extend:<d′>:<c>`).  It is a capacity term, never an
    investment: the investment limits and `constraint_invested_capacity_coeff` do not count it.  A cohort
    extends at most what it has in service at its end of life (`maxExtend_cohort`), once;
  - with `capacity_integrality_method` *integer* (`process_whole_units`) each decision column of the process (`v_invest`,
    `v_divest`, `v_divest_built`, `v_extend`) equals an integer column of its own (`model/_whole_units.py`, `wholeInvest_p`
    and the like).  An AC line of the DC power flow whose `cap` the solve can bring to 0 or up from 0 (`dc_line_switched`) also has
    the binary `v_line_in_service` = 1 exactly when `cap` ≥ 1 (at most N, `p_dc_line_most_units`), and `dc_flow_switched_{max,min}` with a bound M
    (`p_dc_line_big_m`, `flex_data/_dc_network.py`) in place of `dc_flow_eq`.  N and M must hold every plan of the solve: both start from
    `_line_capacity.most_capacity`.  A new line has one unit at most (`p_new_line_one_unit`), also without the power flow.  The decisions are whole, `cap` need not be: `existing` can hold a part of a unit, which an `existing` per
    period can change from period to period, and an earlier solve that leaves out whole units hands on any size;
  - `cap[e,d] = existing[e,d] + invested[e,d] − retired[e,d]`.
- `existing_mw[e,d]` (`p_entity_all_existing`, MW or MWh; the `existing` of
  `cap` is `existing_mw / unitsize`) — the capacity a solve starts from, from
  the cohorts (`_cohort_handoff.existing_capacity`, emitted per solve by
  `_chain_params.emit_existing_capacity`):
  `existing_mw[e,d] = pre[e,d] + carried[e,d] − retired_carried[e,d]`, with
  `pre[e,d] = capacity[e,d]` while the existing cohort (counted from the start
  of the run) is in service in `d`, `carried[e,d]` the cohorts earlier solves
  of the run realised (handoff `realized_cohort`) in service in `d`, and
  `retired_carried[e,d]` their realised retirements still counting in `d`
  (handoff `realized_retire`).  The same formula in every solve: the first,
  a chained, a roll, a nested sub-solve; the user's `existing` is read for
  each period of each solve.
- The price of an investment cohort per year in service (`a_cap`, CUR/MW a
  year, MWh for storage; column `a_cap` of the cohort table, carried by
  `realized_cohort`; `_npv._per_method_annuity_lf`, `_annuity.level_factor`),
  all values read at the period `c` the capacity comes online:
  `A = invest_cost[e,c]·1000·r/(1 − (1+r)^−n)·(1+r)^(off_inv − 1)`
  (`c·1000/n` for `r = 0`), `r = discount_rate[e,c]`, `n = payback_time[e,c]`
  (else `lifetime_technical[e,c]`), `off_inv =
  model.discount_offset_investment`;
  `a_cap = A·G(n)/G(L)` with `L = lifetime_technical[e,c]`,
  `G(x) = Σ_{k<⌈x⌉} min(1, x−k)·(1+i)^−k`, `i = model.social_discount_rate`
  (the investment payments are weighed by `inflation_inv[d]`, the social
  discount factor of investment payments, at `discount_offset_investment`)
  (`G(x) = x` for `i = 0`); `a_cap = A` when `n = L`.  The loan's present value spread evenly over the real
  lifetime: one price for every build period, rounding and period length.
  The timing factor `(1+r)^(off_inv − 1)` (`_annuity.annuity_factor`) makes
  the loan worth `invest_cost` at `r` for every `discount_offset_investment`.
  The salvage credit `a_salv = S·(1+r)^−L·af(r, L)` (`af` the annual factor
  `annuity_factor`, `_annuity.salvage_credit`) with `S =
  1000·net_salvage_value[e,d_eol]` (`_npv._level_prices_lf`) lowers the price: the
  objective charges `a_cap − a_salv` over the cohort's periods in service
  (`invest_cost_p` OBJ header).  A `reinvest_automatic` cohort is priced by its
  `generation` rows: each plant of the chain at the values of the period it comes
  online (`_npv.generation_prices`, `chain_lumps`; one price for the whole chain
  with constant values, the annuity bit for bit); the replacement of existing
  capacity as one plant (`existing_replacement_prices`), a constant that is
  reported and not in the objective, and its retirement settled by
  `chain_retirement_costs`.  The cohort
  also carries the loan (`pay = A`, `n_pay = n`, `r_loan = r`) and `nsv_eol = S`.
  A life extension (kind `extend`, `parent` the cohort it extends) is priced as
  one plant of its own (`_extend.extension_prices`): capital `E + S_c` (the
  `life_extension_cost` and the parent's salvage value it gives up), loan over
  `life_extension_years` at its `discount_rate`, its own salvage at the extended
  end of life; its option costs `(a_cap − a_salv)·S̄` and its fixed cost over its
  periods in service (`extend_cost` OBJ header), and its retirement is one of
  model-built capacity.
  The existing cohort carries `r_loan = r_x`, `a_salv = a_x` and `nsv_eol = S_x`
  of its salvage credit (`_existing_salvage.existing_salvage`, `divest_cost_p`
  OBJ header).

### Worked example: storage

1. Flag and fields: `b.has_storage` is set when `nodeState` has rows;
   `STORAGE` lists `nodeState`, `dtttdt`, `p_state_upper`,
   `p_state_unitsize`.
2. Variable: `v_state[n, d, t]` over `nodeState_dt`
   (`_declare_variables`), in units of the state unitsize. Its upper
   bound depends on invest/divest, so it is the `maxState` row
   (`_eq_max_state`), not a variable bound.
3. Constraints: the state change enters `nodeBalance_eq` through
   `_state_change_terms`, one term per `storage_binding_method`, using
   the predecessor lookup `dtttdt` from `_active_time.py` (`make_step_jump`). Start binding,
   cyclic period binding, state profiles and the solve-horizon reference
   value are `_eq_storage_start_binding`,
   `_eq_storage_start_binding_cyclic`, `_eq_state_profiles` and
   `_eq_storage_reference_value`.
4. Objective: `_obj_storage_reference_price` when a reference price is
   set; otherwise only the balance slack penalties.

A bug report like "storage transition wrong at the period boundary"
walks straight back to `_state_change_terms` and the frames it reads:
most often `dtttdt` or `storage_bind_forward_only`, both populated by
the loader.

### Part-load curves (`piecewise_linear`)

User docs: units.md "Part-load efficiency curve". A unit with `conversion_method` *piecewise_linear* has a curve
`piecewise_linear_efficiency` (load share ℓ → efficiency η; one curve, or one per period; no time level). Its
fuel use per unit of capacity is `F(ℓ) = ℓ/η(ℓ)`, linear between the points; convexity (non-falling incremental
heat rate) is checked before the solve, so the curve is the upper envelope of its segment lines.

- **Curve → lines** (`engine/input/_piecewise_curve.py`, no FlexData dependency, shared by the input derivation's
  classifier, the engine's piecewise flags and the load boundary so they cannot drift): segment `k` has intercept `β_k = ℓ_{k−1}ℓ_k(1/η_{k−1} − 1/η_k)/(ℓ_k −
  ℓ_{k−1})` (input per unit of capacity at zero output) and slope `α_k = 1/η_k − β_k/ℓ_k`; collinear points
  merge. *Online form* (the unit has online variables): the segments, plus an origin line `(1/η₀, 0)` when the
  efficiency falls from the first point. *Capacity form* (no online variables): the origin line through the best
  point `(1/max η, 0)` plus the segments with `β < 0`, exact for a capacity used as a fleet (`min_U U·f(x/U)` with
  `U ≤ built`). Both forms give the same full-load fuel `F(1)`.
- **Classes** (whole authored curve): one flat line → constant efficiency (`p_slope = 1/η`); one rising line →
  a `process_min_load_eff` member (`p_slope = α`, `p_section = β`; byte-identical to *min_load_efficiency*);
  two or more lines in some period → `process_piecewise` (fork forced, so the input has its own `v_flow`).
  A rising first segment gives automatic *linear* start-ups (in the input derivation's classification, which the
  engine reads from `input/process_method`).
- **Load boundary** (`preprocess/params/_piecewise.apply_piecewise_curves`, in `load_flextool` after the DB
  overrides, on every path: single, rolling, synthetic, nested, stochastic): reads the points through
  `_param_shapes` (`MAP_LOAD` / `MAP_PERIOD_LOAD`; branch periods inherit the anchor's curve; a solve period without
  a curve raises), writes `p_piecewise_slope` / `p_piecewise_intercept` `(p, seg, d)` and `p_piecewise_points`,
  overwrites the seeded `p_slope` / `p_section` in place and recomputes the input capacity Params derived from them.
  One-input, one-output multi-line units (`process_piecewise_remap`) keep their input-side items on the output
  (`_projection.single_input_curve_arc_remap`); reserves, operating cost, start-up input, commodity / CO2,
  flowGroup membership and inertia stay on the input.
- **Model** (`core._conversion._eq_conversion_piecewise`, rows `conversion_piecewise` and the coarse twin): weighted input ≥
  `pw_slope·x + pw_intercept·unitsize·U` for every line, `U` = units online, or the units built (existing count +
  invested − divested) without online variables; `conversion_indirect` skips these units. The rows are `≥`, so the
  input can exceed the curve where that costs nothing or pays (the over-burn cases, units.md "Input above the
  curve"). Part-load measures of the reserve sizing use the lines (`_online._fuel_share`).
- **Detail reduction** (`_reduce_detail._full_load_piecewise`): `online*` runs the unit as a constant_efficiency
  unit at its full-load efficiency (it leaves `process_piecewise` and the line fields; `p_slope` is the full-load
  fuel per weighted output, `1/η(1)` at `W = 1`; the input limits stay; `process_piecewise_remap` stays, so a
  one-input unit keeps its reserve pairing at `p_slope`). Under `integers*` the curve is an online use when its
  efficiency rises from the first point (`process_piecewise_needs_online`); a unit without that use gets the
  capacity-form lines (`_fold_piecewise`, the same least fuel).
- **Checks.** Before the solve: `input_derivation/_validators.validate_piecewise_linear_inputs` (E1–E10, E12; E11 in the reader; the
  warnings W1–W7, W7 = setups that invite input above the curve). After the solve:
  `process_outputs/calc_piecewise` measures per solve, in `read_parameters`, the weighted input and its part above
  the curve (`process_piecewise_input_dt` / `process_piecewise_excess_dt`, solve-keyed, persisted per roll and
  unioned like the other parameters) and `write_outputs` logs W5 per unit (steps with
  `excess > 1e-5·max(1, q)`, the largest and the total). No result table.

### RP-blended-weights inter-period coupling

Representative-period storage (`b.has_rp`, set when `d.nodeState_rp`
has rows — the union of nodes whose `storage_binding_method` selects one
of the blended-weights variants) adds the variables and constraints that
close representative-period storage state across base periods. It
extends ordinary storage and shares the `v_state` declaration; on top it
adds:

| Element | Where | Role |
|---|---|---|
| `v_state_inter[n, d, b]` | `model._declare_variables` | Long-run state at the end of base period `b` of period `d`, free per `(n, d, b)`. Every period has its own base periods, also when two periods share a timeset or a timeline (the same base-period names). |
| `v_state_rp_start[n, d, t]` | `model._declare_variables` | Free starting state at the first step of each RP block. |
| `nodeState_rp_block_first_dt` | `_pdt_join.compute_nodeState_rp_block_first_dt` | Index set for `v_state_rp_start` — RP-block-first `(d, t)` tuples per RP node. |
| `state_change_rp_interior` / `state_change_rp_start` | `model._state_change_terms` (`nodeBalance_eq` terms) | Intra-period state-change. Interior steps use the ordinary within-timeset lag; the first step of each RP block replaces the lag with `v_state_rp_start` so each block starts free. |
| `rp_inter_period_balance` | `model._eq_rp_storage_chain` | Inter-period balance over `(n, d, b, d′, b′)`: the within-period edges `(d, b, b′) ∈ rp_base_chain` (`d′ = d`) for every `nodeState_rp` node, and for the within-solve / forward-only variants the period-to-period edges `(d, d′) ∈ rp_period_previous` from the last base period of `d′` to the first of `d` (solve order, the predecessor the `bind_within_solve` state lag uses). The drift sums the per-RP-block state change weighted by `rp_base__rep[d, b, r]`. |
| `rp_inter_period_cyclic` | `model._eq_rp_storage_chain` | End-to-start closure: within-period — every rp period's first base period ← its own last; within-solve — every rp period without a predecessor ← every rp period that is no period's predecessor (`d_first × d_last`: deterministic one pair; a stochastic fan after the trunk period one pair per branch path; a fan in the first period N × N, the path loops plus equal chain starts). The forward-only variant skips this constraint. |
| `rp_inter_period_fan_start` | `model._eq_rp_storage_chain` | Forward-only blended nodes in a fan that opens in the solve's first period: the chain start `v_state_inter − drift` of the first base period is equal in every root (`period_first_of_solve`), fix_start nodes included (fix_start pins the first block, not the chain start). |
| `v_state_rp_max` / `v_state_rp_min[n, d, t, k]` | `model._declare_variables` | The envelope of each block (t = its first step): its highest and lowest state in window k. Windows (`_rp_storage.rp_block_steps`, `rp_block_windows`) cut the block into consecutive pieces of the solve's window duration from its start, aligned by position across blocks; without a window the whole block is window 1. |
| `rp_block_state_max` / `_min` | `model._eq_rp_envelope` | Every block state (the state at the end of each step) lies within its window's envelope. The block's start is the end of the base period before and is bounded there (`rp_inter_period_max_state` of the predecessor, `rp_inter_period_start_max_state` / `_min_state` at a forward chain's start). |
| `rp_block_max_state` | `model._eq_rp_envelope` | Capacity bound on `v_state_rp_max` with the invest/divest terms of `maxState`; replaces `maxState` on the steps of representative blocks of `nodeState_rp` nodes. |
| `maxState_rp_start` | `model._eq_rp_envelope` | Capacity bound on `v_state_rp_start[n, d, t]` over `rp_block_first` (the block's own path is physical). |
| `rp_inter_period_max_state` / `rp_inter_period_min_state` | `model._eq_rp_envelope` | The stored level at a step of base period `b`, `v_state_inter[b] + Σ_r w·(v_state[r,t] − v_state[r,last])` (deviation from the block end, so it is the chain level at the end of `b` and the chain start at its start, with or without a predecessor), bounded with the envelopes per window: `v_state_inter + Σ_r w·(v_state_rp_max − v_state[last]) ≤ upper` (invest/divest terms) and `v_state_inter − Σ_r w·(v_state[last] − v_state_rp_min) ≥ 0`, over `(n, d, b, k)`, `d ∈` the periods of `dt`. Exact for a base period one block stands for (weight 1), conservative for blends whose blocks peak at different times within a window (Kotzur et al. 2018; Tulipa `inter_and_intra_rep_period`). A base period without blocks keeps the plain bound of `v_state_inter`. |
| `non_anticipativity_rp_block_start` | `model._non_anticipativity.add_dispatch_constraints` | `v_state_rp_start` equal across the forecast star at the block starts inside the tie window, for `include_stochastics` nodes in `nodeState_rp`; a block already tied by a `non_anticipativity_storage_state_first` row is left out. |

In a stochastic solve every forecast branch period is an rp period with the timeset of the period it branches from (`_solve_writers._with_branch_period_timesets`); `rp_period_previous` is then a tree (a branch's first period ← the trunk period, later periods ← the same branch). A rolling_window solve on representative periods is a configuration error (`_run_model._rp_methods._reject_rolling_rp`), and so is a plain bind_forward_only node in a solve on representative periods (`_run_model._rp_methods._reject_plain_forward_in_rp_solve`). A plain bind_within_solve / bind_within_period / bind_intraperiod_blocks node there is a warning (`_run_model._rp_methods._warn_plain_cyclic_in_rp_solve`: the plain cycle moves the level between the representative periods unweighted while their flows are weighted, which is reasonable with equal weights or storage whose inflow timing does not matter; the weights are the user's to use).

The three blended-weights methods that activate the block —
`bind_within_solve_blended_weights`, `bind_within_period_blended_weights`,
and `bind_forward_only_blended_weights` — are read from the per-solve
`solve_data/node__storage_binding_method` frame (after the downgrades of
`_run_model._rp_methods`) by `flex_data._load_storage._load_storage`,
which populates the `storage_bind_within_solve_blended_weights` /
`storage_bind_within_period_blended_weights` /
`storage_bind_forward_only_blended_weights` `FlexData` fields. `nodeState_rp` is
the union (the inter-period constraints all share it); the cyclic
constraint further filters back to the within-solve / within-period
subset because the forward-only variant deliberately leaves the chain
open.

The on-disk `rp_weights` carrier is authored as a flat triple
`(base_start, rep_start, weight)` and decoded by
`_timeline._decode_rp_weights`, which accepts both the nested Map
shape and the flattened list-of-Maps shape Spine produces depending on
import path. Both decode to the same nested
`{base: {rep: weight}}` dict that
`_solve_writers._compute_rp_frames` converts into the per-solve
`rp_weights` frame and from which it derives the `rp_base_chain`,
`rp_base_first`, `rp_base_last`, `rp_block_*` and `rp_base_period_set`
companion sets, one set of rows per period of the solve (every frame has a
`period` column), plus `rp_period_previous` (the rp periods in solve
order).  `solve/_run_model/_native_run_model.py` emits them for every period whose timeset
has `representative_period_weights`; periods without keep their
`timeset_weights` rows in the same `timestep_weight` frame.  The forecast
branch periods of a stochastic solve are rp periods with the timeset of the
period they branch from (`tests/engine/test_invest_branching_rp.py`).  A
rolling solve on representative periods (`_reject_rolling_rp`) and a solve
that mixes rp and other periods while it has blended-weights nodes
(`_check_rp_solve`) stop with an error.

## Emitters

The per-solve sets and calculated parameters are produced in Python by the
modules in `preprocess/emit/` and `preprocess/params/`. The split between
the two folders is not semantic (`emit/` holds what writes `solve_data/`
frames, `params/` what computes parameters in-process); both are Python
functions writing into the Provider, with a common shape:

- Input: a `FlexData` populated with the prior phases' fields, plus a
  source plugin (`InputSource` or `FlexDataProvider`).
- Output: one or more frames published to `FlexDataProvider` under the
  canonical key declared in `_provider_keys.py`; downstream consumers
  read by key. The signature is `emit_X(provider, ...)`; a CSV mirror is
  only a `csv_dump=True` side effect.
- Purity: every helper either fully populates its target keys or
  leaves them absent — no half-populated state.

Representative entries:

| Module | Produces |
|---|---|
| `_block.py` | `BlockBundle` over the loaded `BlockLayout` (`_block_layout.py`): the node → block frame, the arc frames, `nodeState_last_dt`. |
| `_branch/` | Stochastic branches: `_readers` (the solve's branch inputs, `fan_period_labels`), `_weights` (`pdt_branch_weight`, `pd_branch_weight`, `dt_non_anticipativity`, `period_branch_full`), `_anchors` (branch periods inherit their anchor period's values), `_lineage` (scenario-lineage frames, `pd_non_anticipativity`), `_recourse` (recourse NPV preconditions), `_apply`. |
| `_cohorts.py` | The cohort table (`cohort`, `cohort_alive`, `dd_forward`): the start of operation and end of life of the existing capacity and of each investment, the periods each is in service, the reach of a retirement; the `generation` rows of a `reinvest_automatic` chain (`chain_rows`: each plant that holds the root's capacity in turn, from its start of operation to its rounded end of life, at least one period each, to the end of the horizon; no capacity of their own); its views are the only lifetime gate (end of life, expired periods, investment alive / pre-built, retirement reach); `in_service` gives the model (`model/_capacity.py`) and the output readers the periods each investment and retirement counts in. |
| `_cohort_handoff.py` | The cohorts carried between the solves of a run: `realized_cohorts` writes the handoff `realized_cohort` / `realized_retire` (the realized investments, their chains and life extensions, and the retirements per cohort, chain-cumulative); `existing_capacity` sums the existing and the carried cohorts into the capacity a solve starts from. |
| `_extend.py` | The life extensions (`cd_extend`, `cdd_extend`, `cohort_extend`): each cohort that ends its life at the start of an investment period can be extended by `life_extension_years`; the extension cohort (`extend:<period>:<parent>`) and its periods in service join the cohort table; its prices and costs (`extension_prices`, `extension_costs`, `apply_extension_costs`), the one cost point. |
| `_existing.py` | `p_entity_all_existing`, `p_entity_previously_invested_capacity` — cross-solve existing-capacity composition. |
| `_npv.py` | The investment price: the per-method annuity, the level prices, the chain and generation prices of `reinvest_automatic`, the investment lump `ed_entity_annual_discounted` (`apply_invest_lumps`) and the cohort prices. |
| `_fixed_costs.py` | The lifetime fixed costs: `ed_lifetime_fixed_cost`, the side a retirement saves `ed_lifetime_fixed_cost_divest` (`apply_retirement_fixed_cost`), `p_ed_fixed_cost`. |
| `_retire_settlement.py` | The retirement settlement of model-built cohorts and of `reinvest_automatic` chains (`cd_divest_built_cost` / `cd_divest_built_fixed`, `apply_built_retirement_costs`). |
| `_existing_salvage.py` | The salvage and replacement prices of existing capacity (`ed_divest_salvage`, `edl_existing_credit_lines`; `apply_retirement_salvage`, `apply_existing_replacement`). |
| `_lifetime_inputs.py` | The per-entity readers and the per-decision lifetime inputs the lifetime costs share: entity class, `invest_method` / `lifetime_method`, the lifetime at the period a decision comes online, the raw fixed cost, the per-period walk (`period_walk_iterator`) and its window to the end of life, the registration of the lumps set as values. |
| `_discount.py` | Discount factors: the inflation scalars, the year rows, the per-period investment and operations factors (`p_inflation_op`), the solve's discount base from the run start (`solve_year_rows`), the run years (`run_years`). |
| `_report_lines.py` | Placing a reported cost event in a period (`report_years`, `event_period`, `stack_lines`). |
| `_run_costs.py` | The run-level fields of the reported costs (no model term reads them): the run's investment lump `ed_entity_annual_discounted_run` and cost lines, the run's discount factors `p_inflation_op_run` / `p_inflation_inv_run`, `p_entity_pre_existing`. |
| `_lifetime_costs.py` | The apply boundary: `apply_npv` (a Spine solve) and `apply_run_fields_of_synthetic_solve` (a roll or nested sub-solve) set the lifetime costs on `flex_data`. |
| `_profiles.py` | `p_profile_value` and the `p_process_existing_count` factor used by profile-bound constraints. |
| `_walks.py` | Backward / forward step lookups (`dtttdt`, `dtttdt_forward_only`, the block-interior variant). |
| `emit/_arc_unions/` | The process-arc sets and parameters (`_arcs`), the param-in-use sets (`_param_in_use`) and the `nodeGroupDispatch` sets (`_node_group_dispatch`). |
| `_calc_params.py` | The `pdtX` / `pdX` per-step parameter cascade. |
| `_co2_accumulators.py` | Cumulative-CO2 ladder feeding the CO2-cap constraint. |
| `_commodity_node_draw.py` | `commodity_node_draw`: the net draw of each solved step from commodity nodes (the `commodity_ladder_balance` right-hand side per step), weighted per commodity; the realized CO2 (weight: CO2 content) and the realized ladder purchase share (weight 1) read it. |
| `_pdt_params.py` | The full `pdt_*` family (online indices, varCost frames, …). |
| `_period_calc.py` | `p_period_share`, `complete_period_share_of_year`, `p_timeline_duration_in_years`. |
| `_reserve_sets.py` | Reserve-up / reserve-down set machinery for `_reserve.py`. |
| `_provider_io.py` (in `preprocess/`) | The shared Provider helpers every emitter routes through: `_emit` (register a frame), `_provider_key` (path → key), `_provider_get` (frame or None; `nonempty=True` also treats an empty frame as missing) / `_provider_has_key` / `_provider_frame` (provider-only frame reads), `_provider_column` (one renamed column, None when missing or empty), `_provider_lookup_positional` (provider-only read with positional column rename), the frame-cell helper `_cell_str`, `_read_csv` (positional frame, empty all-Utf8 on a miss), `_drop_blank_rows`, the readers that keep the frame's cells as they are (`_read_raw_singles`, `_read_raw_pairs`) and the native-frame row readers (`_read_singles`, `_read_pairs`, `_read_triples`, `_read_n_col`, `_read_pairs_to_dict`, `_read_keyed_float` … `_read_keyed5_float`).  An emitter imports these; it does not keep a private copy. |
| `_vectorize.py` | Shared per-roll vectorize helpers: the entity × dt and entity × period grids (carrying `__eo` / `__to` / `__po` order keys), the dict→lookup lift, `_value_lookup` (a lookup straight from a long frame: last value per key), the stochastic / parent-period fold, the `repr()`-based value rendering and the all-Utf8 output frames (`_to_utf8_frame`, `_rows_to_frame`, `_empty_value_frame`, `_ordered_value_frame`). |

### Vectorized per-roll emit

The heavy per-step parameter families — `pdtProcess`, `pdtNode`, the
`pdtProcess_{source,sink}` per-side variants, `pdtCommodity`,
`pdtGroup`, and friends — each produce a dense `(entity × dt)` (or
`(entity × period)`) frame. They are derived with vectorized polars,
once per roll, over that roll's own window: there is no cache and no
full-domain frame.

The recipe is the same for every family. First build the dense grid
for the roll with `build_entity_dt_grid` (or `build_entity_period_grid`
for the period-only families) from `_vectorize.py`. The grid is the
cross-product of the entity list and the roll's `(period, time)` list,
and it carries integer order keys (`__eo` for the entity position,
`__to` / `__po` for the time or period position) so that a final
`.sort` on those keys reproduces the intended entity-major,
time-within-entity row order. Next, lift each parameter source into a
small polars lookup frame with `lift_dict_to_lookup` and left-join it
onto the grid. Where a family also has stochastic or parent-period
terms, `build_fold_frame` computes those as a group-by-sum and joins
the result in as one more candidate column. Then `coalesce_value`
picks the first non-null candidate across the cascade branches in
priority order, and `collect_value_frame` collects the graph to a
single Float64 value column, sorts by the order keys, and renders each
value to a string. `derive_pdtProcess` in
`_pdt_params.py` is a representative example, and `emit_pdtProcess`
simply publishes its output to the Provider.

Rules that keep the rendered output exact:

- **Render values with the `repr()` loop, never `.cast(Utf8)`.**
  `_render_value_column` walks the value column and emits `repr(v)`
  per cell. A polars `.cast(Utf8)` diverges from `repr` on
  scientific-notation exponent padding and on `NaN`/`nan`, which would
  silently corrupt the emitted text.
- **Lift lookups from the de-duplicated parameter dict, not raw CSV.**
  The parameter dicts the family already builds are last-wins-deduped.
  Lifting a lookup frame straight from the raw CSV would re-introduce
  duplicate join keys and explode the left-join (one grid row matching
  many lookup rows). Always lift from the dict.
- **Preserve order.** Keep the domain / period order of the source lists
  (don't `.unique()` them) and sort on the `__eo` / `__to` keys.
- **Guards.** Each derive has one implementation.  A refactor proves a
  byte-identical LP with `tools/lp_snapshot.py`; behaviour is pinned by
  the scenario goldens (`tests/expected/`) and by the hand-derived tests
  of each family (`tests/engine/test_emit_<family>.py`: small in-memory
  Providers, expected values written in the test).

The time-series sources of the folds (`pt_*`, `pbt_*`, `pdt_process`,
`pdt_node`, `pdt_energy_margin_adder`, and `pd_energy_margin_adder`, passed
through verbatim) are read from `solve_data/`, never from `input/`:
`create_averaged_timeseries` writes them there, combined to the solve's
steps when the solve has `new_stepduration` (architecture.md
[Solve-step aggregation](architecture.md#solve-step-aggregation-new_stepduration-of-a-solve))
and verbatim otherwise; the hand-derived tests of a family seed the
`solve_data/` key. The `input/pt_node_inflow` reads of the peak scaling
stay on `input/`: `peak_inflow` is per original step; so does the
`input/pbt_node_inflow` read of the inflow-scaling checks, which takes
only the node names (the same in both folders).

### Topological ordering

Emitters have dependencies — `_chain_params.emit_existing_capacity` reads
`realized_cohort` from prior solves' handoffs, `_existing` reads `pd_invest_set`
from `_period_params`; `_fixed_costs` reads
`ed_lifetime_fixed_cost` which depends on `p_entity_all_existing`;
`_block`'s overlap sets feed the arc-side block aggregation
in `_arc_unions`.

The runner does not compute the order. It is encoded in the call
order of `_apply_db_overrides` (in `flex_data/_db_overrides.py`) and the load sequence
in `load_flextool`. Adding a new derived field typically means appending
one call to the right phase.

## FlexDataProvider and override translator

`FlexDataProvider` (`preprocess/_flex_data_provider.py`, not re-exported)
is the in-memory dict-of-frames that every cascade module reads from and
writes to; **all cross-phase data moves through it, there is no disk-side
hand-off inside the cascade.** Keys are declared in `_provider_keys.py`
(no `.csv` suffix); the convention is `<parent>/<basename>` (e.g.
`solve_data/foo`, `input/bar`, `handoff/realized_cohort`). Bare-basename
consumer lookups are resolved against the parent-qualified key, so a
single `put` registers the frame under one canonical name.

| Prefix | Purpose |
|---|---|
| `INPUT_*` | Backend-derived rows the cascade re-reads each iteration (CSV-shaped, populated from the input DB). |
| `SOLVE_DATA_*` | Per-solve sets and parameters that the derivation layer produces (the bulk of the `preprocess/emit/` output). |
| `HANDOFF_*` / `OVERRIDE_*` | Cross-solve handoff carriers ([Solve-to-solve handoff](#solve-to-solve-handoff)) and their override siblings; see below. |

The `input/` + `solve_data/` CSV mirrors on disk exist only under
`csv_dump=True` (one folder shared by every sub-solve; a Benders solve
dumps its undecomposed FlexData) and nothing reads them.
`tests/engine/test_meta_provider_invariants.py` forbids CSV reads in
cascade modules and any disk read in `preprocess/` and `model/`.

### Override translator

`_provider_translators.py` carries two small layers that let the
orchestrator inject external state into the live Provider without
re-running the emit pipeline (user guide:
[Injecting parameters between solves](inject_between_solves.md)):

- `translate_handoff_to_provider(handoff, provider)` writes one
  `HANDOFF_*` key per field of a `SolveHandoff`. Empty fields land as
  header-only frames (`_HANDOFF_EMPTY_SCHEMAS`) so consumers can use a
  single `provider.get(K.HANDOFF_X).height > 0` check.
- `translate_overrides_to_provider(overrides, provider)` takes a
  caller-supplied `{K.HANDOFF_X: pl.DataFrame, ...}` dict and writes
  each frame under the corresponding `OVERRIDE_X` key. Unknown keys
  are rejected with `ValueError` so the override surface stays
  explicit.

Consumers go through `read_handoff_frame(provider, K.HANDOFF_X)`,
which checks the `OVERRIDE_X` slot first and falls back to the natural
`HANDOFF_X` carrier. A non-empty override shadows the cascade-produced
handoff for that key; an empty override frame falls through cleanly,
so the override layer is opt-in per key.

### Source-tagging and audit dump

`FlexDataProvider.put(key, frame, *, source=None)` accepts an optional
free-form `source` tag retained alongside the frame and surfaced via
`get_source(key)`. Natural-cascade emits leave `source` at the default
`None`; only the override translator tags its writes
(`source="external_override"`).

`dump_provider_sources(provider, path, solve_name)` appends one
tab-separated line per tagged `(solve_name, key, source)` to the dump
path. The orchestrator invokes it at the end of per-iteration
preprocessing when `FLEXTOOL_AUDIT_SOURCES=1` is set; the log lands at
`<work_folder>/audit_sources.log` and accumulates across sub-solves —
the trail for "who set this value?" on override-driven cascades.

## Enum-dtype axis convention

**Axis-Enum mode is EXPERIMENTAL and off in production**: production
runs keep every axis column `pl.Utf8`. `FLEXTOOL_AXIS_ENUMS=1` (exactly
`"1"`) turns it on for a whole `run_chain_from_db` run and logs a
warning once; tests switch it on per load with
`load_scenario(axis_enums=True)`. In this mode identity columns in
`FlexData` (entity, source, sink, period, time, group, commodity, …)
carry the `pl.Enum` dtype rather than `pl.Utf8`. The vocabulary is
built by `spinedb_backend._axis_enums.build_scenario_axis_enums`
(lexically sorted categories, so an Enum run builds the byte-identical
LP of the Utf8 run; rules in `flextool/schemas/AXIS_CONTRACT.md`) from the
run's `InputData` with the storages as nodes (`with_storages`), attached at
the `SpineDbReader` emit boundary, inherited by
every sub-solve provider, and propagated through the cascade by
`_axis_enums.cast_flexdata_axes` / `cast_value_axes`. The guard is the
LP parity of the two modes: the opt-in
`pytest -m axis_enums tests/engine/axis_enums -n 8` (every fixed site
family among its fixtures; nightly, non-gating CI job `enum-mode`), and by hand `tools/lp_snapshot.py snapshot A`,
`snapshot B --axis-enums`, `compare A B`.

Known gaps (not exercised, or not Enum, in this mode):

- Writing results (`process_outputs`) is not covered by the opt-in
  run. It runs after the run's vocabulary is reset, so its axis columns
  come out as `Categorical` instead of `String`; a manual `base` check
  found the output values equal to the Utf8 run's.
- Providers built without a vocabulary stay Utf8 even with the switch
  on: the staged input loader (`engine/input/_db_loader.py`), and the sub-solve provider that
  `_run_model.native_run_model` builds when the run state carries none.
- Engine Benders inherits the vocabulary through `FlexData`
  (`_region_filter.split` widens it per region); the lp_snapshot fixture
  `lh2_three_region_invest` captures its region and master builds, but
  only the Benders / master-hosted region tests that load with
  `axis_enums=True` run it in axis-Enum mode.
- Intended narrowing casts null labels outside the scenario's
  vocabulary: `d` casts of periods outside the solve (`_retire_settlement.py`,
  `params/_derived/`) and the `constraint` cast in `_spinedb_reader/_unroll.py`. No
  LP effect in the fixtures; a site that needs such a label must not
  read it through the cast.

The column-axis helpers in `engine/input/_axis_enums.py` make the Enum
preservation mechanical at the call sites where polars would otherwise
drop back to `Utf8`:

- `rename_to_axis(frame, mapping)` — rename columns AND cast to the
  matching axis Enum in one call. Any rename that introduces a
  canonical axis column (`"n"`, `"p"`, `"e"`, `"source"`, `"sink"`,
  `"period"`, …) takes ownership of the dim-column dtype at the rename
  target.
- `alias_to_axis(source, target_axis)` — the sibling for
  `select()`/`with_columns()` projections that rename via alias instead
  of `.rename(...)`. Accepts either a string column name or an
  arbitrary `pl.Expr`.
- `lit_axis(value, axis)` — `pl.lit(value)` that emits the canonical
  axis Enum dtype, so literal tokens injected into axis-aware columns
  don't `SchemaError` against neighbouring Enum frames.
- `join_aligned(left, right, ...)` / `filter_isin(frame, col, values)` —
  join and membership across axis columns of different vocabularies
  (see "Entity-union axis" below).
- `schema_dtype(enums, axis)` — for empty-frame fallbacks: the Enum dtype
  when a live vocabulary is set, `pl.Utf8` otherwise. Never hard-code
  `schema={"e": pl.Utf8, ...}`.
- `frame_of(x, nonempty=False)` — the rows of a Param or of a frame (None
  stays None; with `nonempty` an empty frame is None too).  The Utf8 key
  helpers beside it: `keys_utf8`, `non_value_utf8`, `utf8_select`.

### Entity-union axis

Mixed-vocab dimension columns (`"source"`, `"sink"`, and anywhere a
join needs to land both sides of a heterogeneous arc) resolve through
the axis-synonym table to the canonical axis `"e"`, a union enum that
covers every entity vocabulary. When joining frames whose dim columns
hold different vocabulary subsets, use the union axis named `"entity"`
and cast against the union enum. Never mix `Enum` and `Utf8` columns in
the same join — the polars caster nulls out the mismatched side
silently. `_axis_enums.align_join_dtypes` normalises both sides before
the join where the call site cannot use one of the rename helpers.

A column named for an axis (`"p"`, `"n"`, `"d"`, …) carries that
axis's Enum: narrow an entity-union frame onto the axis by renaming
and casting it to the axis dtype (`rename_to_axis`, or
`_cumulative_invest._on_var_axis` against a variable's own column).
Period labels carry the `d` Enum wherever they are joined to a
period-keyed frame, also in a column named `b` (the forecast star of
`_non_anticipativity`). Only an entity-union **role** column
(`source` / `sink` / `attr_node`) is matched against a narrower axis
column, through `join_aligned(left, right, on=… | left_on=…,
right_on=…)` or, for membership, `filter_isin(frame, col, values)`.
Both act only on `pl.Enum` keys: the right key (the values) is cast to
the left key's Enum, so `inner` / `left` / `semi` / `anti` keep every
left row and dtype; an Enum against a Utf8 key raises `TypeError` (type
the Utf8 side where it is built — a Utf8 cast "bridge" is not a fix);
`how="full"` / `"cross"` raise. Utf8 keys (production) are the plain
join / `is_in`.
The rule: never `.join`, `.is_in` or `pl.concat` axis columns that may
hold different vocabularies without `join_aligned` / `filter_isin` or
first casting both to one target dtype.

The parameter shapes in `_param_shapes/` and the `dims=` tuple each
loader passes to `polar_high.Param` are together the schema contract that
the emitters obey and the meta-tests verify.

## Per-solve sets and PDT lookup

A FlexTool scenario may have several solves with overlapping but
distinct time / entity scopes. The per-solve scoping machinery lives
in two places:

- `preprocess/params/_per_solve_sets.py` — produces per-active-solve
  aggregates directly from `InputSource`: `period_in_use`, `dt_complete`,
  `period__timeline`, `p_timeline_duration_in_years`,
  `complete_period_share_of_year`. These are the sets that decide
  *which* timesteps and periods the next LP build will see. They are
  computed once per `load_flextool` / per orchestration step and
  reused throughout.
- `preprocess/emit/_pdt_lookup.py` — the period × time-instant parameter
  family (`pdtProcess`, `pdtNode`, the per-side variants, …). For each
  parameter there is a priority cascade: a period+time default falls
  back to a period default, then a time default, then a class-level
  default, with stochastic and parent-period folds layered on top. The
  derive is vectorized and runs per roll over the roll's own window
  ([Vectorized per-roll emit](#vectorized-per-roll-emit)).

Together these two modules resolve "logical model time" (period
identifiers like `y2025`, branch suffixes like `y2025_low`) against the
"physical timeline" — the ordered-by-step timeline that HiGHS sees
through `polar_high`.

## Output-writer shape adaptation

`broadcast_to_period_time` returns Params whose dims match the *authored*
Spine shape — `SCALAR` → `(entity,)`, `MAP_PERIOD` → `(entity, d)`,
`MAP_PERIOD_TIME` → `(entity, d, t)`. `polar_high` broadcasts lower-dim
Params lazily in the LP, but a parquet writer that pivots a Param must not
assume `(entity, d, t)`: every pivot of
`solve_parameters` (`flextool/process_outputs/_solve_parameters.py`) checks `param.dims` for `"d"`
and `"t"` and, when either is missing, promotes the Param against
`flex_data.dt` with `_param_shapes.promote_param_to_dt` before the pivot.
Empty Params take the empty-frame fallback.

Where outputs are allowed to read from (memory only, never the work
folder) is architecture.md
[Output writers read only memory](architecture.md#output-writers-read-only-memory-one-run-per-work-folder).

## Solve modes

The same `build_flextool` body backs three solver wrappers exported by
`polar_high`. They differ only in what they do *between* solves.

The loop that drives them is the `solve/_orchestration/` package: `_entry`
(`run_chain_from_db`, `run_orchestration`), `_cascade` (`_drive_cascade` and its
per-sub-solve `_run_one`: load, solve, outputs, handoff), `_lp_solver` (`LpSolver.solve(data, settings)`: build or
warm reuse, scale, solve, unscale, accept or reject; it can be called again for the same sub-solve with other data),
`_repeated_solves` (`solve_until_done`, the driver that solves a problem without a part of its rows, again until its solution breaks
none of them; for a problem with integers its module text says which solves relax them, stop at the first solution, fix them or
start from them), `_n_1_rounds` (`N1Rounds`, the rows of N-1 security for it: `solve.n_1_solve_method`),
`_highs_options` (the HiGHS option set of a sub-solve), `_autoscale_hooks` (the
autoscale steps around a solve), `_guards` (solve-chain guards and the realization
solves of stochastic solves), `_steps` (`OrchestrationStep`) and `_memory` (the
memory / phase diagnostics).  `_drive_cascade` hands each sub-solve to it from the
`solve/_run_model/` package: `_native_run_model` (`native_run_model`: the solve-tree
expansion, stochastic branching and the per-solve setup), `_rolling_storage` /
`_nested_storage` (the storage carry of rolling and nested solves), `_rp_methods`
(storage-binding methods on representative periods, the fix_start_end forward chain),
`_storage_frames` (the shared method readers and `_RollingStorage`) and
`_run_timelines` (realization-roll plans, run time steps).

### Monolithic — `polar_high.Problem`

The default. One LP, one HiGHS run. Used for every single-shot solve
and for the cold rebuild path inside a cascade. The fixed cost, the
replacements and the salvage credits of existing capacity are constants: no
decision changes them, so the objective leaves them out and the cost tables
report them.

### Warm-start cascade — `polar_high.WarmProblem`

With `warm=True` (the default of the CLI, the GUI and `run_chain_from_db`)
each sub-solve is solved in-process through a `WarmProblem`. The built LP
is reused for the next sub-solve only when that sub-solve would build
exactly the same LP with the same labels; the warm path pushes no
updates. `solve/_warm.py` carries the decision:

- `_fingerprint(data)` — a cheap pre-filter: the heights of the
  `_STRUCTURAL_FIELDS` sets plus the time-axis structure
  (`_time_axis_signature`). A mismatch means "build a new LP".
- `_reuse_blocker(prior, next)` — the decision. Every `FlexData` field is
  compared by content (`_values_equal`: frames by schema and rows,
  `Param`s by dims and frame, containers element by element), `dt`
  first; it returns the first differing field or `None`.
- `_apply_warm_updates(warm, prior, next)` — raises `_IncompatibleUpdate`
  naming that field, or returns 0.

The orchestrator (`_drive_cascade`) additionally requires the same solver
configuration: HiGHS options, autoscale mode, `user_bound_scale` and the
objective scale (`solver_key`). A reused LP keeps the options and the
Layer-2 plan of its build, which is exact because the LP is identical.

Why labels: a reused `WarmProblem` keeps the `Var` frames and the HiGHS
column / row names of the sub-solve it was built for. The output writer
(`write_all_variables`) and `build_handoff_from_solution` select the
realized `(d, t)` of the current sub-solve by those labels, so an LP built
for another window reports other hours (or zeros) and loses the storage /
online / invest carry-over. Rolls shift `dt` on every roll and are
therefore always rebuilt; the per-shape autoscale cache still skips the
range walks. Reuse happens between consecutive identical non-last solves
(only the last solve of a model that realizes a period gets
`realized_dispatch` / `dt_non_anticipativity`).

The in-process basis cache (`FLEXTOOL_WARM_START`, `NamedBasis`, policy
`"exact"`) is keyed on the exact column / row name set, so a roll is
warm-started only from the same roll of an earlier run, never from the
previous roll. Roll-to-roll LP reuse (adopting the new labels on the live
LP) and roll-to-roll basis transfer are not implemented. A problem with
integers neither takes nor leaves a basis here: the last solve of its HiGHS
model is another problem with the same names (next section).

`--save-memory` disables the reuse of the LP (note W-0551), not `--warm-start`:
its child has a basis cache of its own in the same folder (`<fingerprint>.bas`, keyed on the names too,
with a timing test at the first transfer; `_subprocess_solve/_highs_subprocess.py`).
Problems with integers and the relaxations of `_repeated_solves` use neither cache.

The `OrchestrationStep.warm_used` boolean reports whether each
sub-solve re-solved the previous LP or was built cold.

### The second solve of a problem with integers

HiGHS gives no duals for a problem with integers. `LpSolver.solve` therefore
solves it once more with the integers fixed, and the LP's solution is the
result (`_orchestration/_fixed_integers.py`; the changes to the HiGHS model are in
`flextool/_highs_fixed_integers.py`).

- **When**: after an integer solve by HiGHS that `classify_acceptance` accepts,
  before the unscaling, which writes unscaled values into the live model. Not after a relaxation or a
  first solution that is not optimal (`_repeated_solves`). Each full or fixed N-1 round
  has its own, and the LP's solution is the one that is checked for broken rows.
- **In the same HiGHS model**, so no LP is built again and there is never a second one in
  memory: every integer column gets its rounded value as both bounds and becomes
  continuous; `objective_bound` and `objective_target` are switched off; the time limit
  becomes the time used so far plus the limit, because HiGHS counts over all runs of a model;
  `clearSolver` drops the basis that the search left, which would keep presolve out.
- **Freed**: the rows of capacity decisions (`FREED`: `line_in_service_*`, limits on investment and
  retirement, ...) in which every column is fixed. They cannot bind any more, but the solver could put a part of the value of more
  capacity on them. With them free, the dual of `wholeInvest_p` has all of it, and
  `invest_marginal` reads it there (`out_ancillary._synthesize_invest_dual`).
- **Kept of the integer solve**: the acceptance, the gap and the cost bound (`SolveOutcome.acceptance`, `.bound`). `SolveOutcome.prices` is
  the verdict on the LP. The variables of the result have no integer flag, so `_duals_valid` and the writers of
  duals need no special case; ask `integer_variables(sol)` which ones were integer, never `Var.integer`.
- **When the whole numbers leave no solution**, it runs once more with the values as HiGHS gave them and the row tolerance of the search
  (`mip_feasibility_tolerance`, 1e-6; an LP has 1e-7): 2.9999994 units can have 3 online.
- **Not when the values are not whole numbers** (`why_not_whole`: the user's `solve_relaxation`, or values further off than `mip_feasibility_tolerance`).
  The solution stands without duals, and `Solution.why_no_prices` is the reason in the log.
- **When it fails**, or costs more than the integer solution by more than `DEARER`, the integer solution is the result, its duals are empty and W-0670 says why.
  It never stops a run.
- **`invest_marginal`** is empty for an entity with integers of its own (`_no_duals.OWN_INTEGERS`: `v_online_integer`, `v_exact_forward`, `v_full_unit_fails`): fixed, they
  limit what more of its capacity could do. A new integer variable of that kind belongs in that list. The solve notes the entities in the report `own_integers`.
- **Afterwards** the HiGHS model is that of the LP: it is not reused for an identical sub-solve. No solve with integers takes or leaves a basis for `--warm-start`, in process or in the child.
- **With `--save-memory`** the child does it in its own model (`cmd_solve_mps --second-solve`). The run sends the columns to fix and the rows that
  may be freed (`for_the_child`) and reads a second solution file. The child first completes the files of the integer solve and says so
  (`first_end`): from then on that result stands, also when the child is killed.
- **Commercial solvers** have no second solve.

`timings.csv` has its time as `solve_for_prices`, a part of `solve`.

### Spatial Benders — master + multi-cut loop

`solve/_benders.solve_benders` slices `FlexData` by region using
`_region_filter.split`, which returns a list of `RegionSplit` (one per
region) plus the `HalfFlow` / `Coupling` metadata that describes
cross-region arcs. A coordinating **master** is built by `build_flextool`
over a network-only reduced `FlexData`
(`_region_filter.master_network_data`) and wrapped in a
`polar_high.WarmProblem`; it holds the trade flows `f`, the
trade-connection invest `C`, and one recourse var `η_r` per region
(`WarmProblem.add_recourse_col`). Each iteration pins every region's
forward trade columns to the master's chosen `f̄`, solves the region as
an operational sub-problem, reads the pinned columns' reduced costs, and
appends one optimality cut per region (`WarmProblem.add_cut_row`). The
loop converges on the optimality gap; the master objective is a **valid
lower bound**.

The FlexTool wrapper handles the FlexTool-side concerns: regional
unitsize, regional profiles, regional handoff state, and the RP-weight
consistency that follows from building the master with the same emit as
the monolith. After the loop the solve's results come from the **final
solve**: the orchestrator falls through to the monolithic path with the
investment decisions pinned to the Benders incumbent
(`_benders_final.pin_invest_decisions`); with `--benders-final-solve off`
a chained Benders solve writes only its investment slice
(`output/_benders_slice.py`). See [decomposition.md](decomposition.md)
(§2.9 for the outputs) for the user-facing story and the parameters that
gate this path.

## Solve-to-solve handoff

When a solve is part of a cascade (rolling-window, nested, or stochastic
sub-solves), each completed solve produces a `SolveHandoff`
(`solve/_handoff.py`) that seeds the next solve's preprocessing. Its
carriers (`SolveHandoff._FIELDS`: the investment chain and the nested storage plans) are all
`pl.DataFrame | None`; the columns are those of the module docstring.  A sub-solve takes one handoff whole
(`native_run_model`, `translate_handoff_to_provider`): a nested sub-solve its nesting parent's (the investments the
parent realized, its storage plan), any other sub-solve its sequential predecessor's (`last_captured_solve`; a
realization solve: the solve it realizes, which runs right before it).

| Field | Columns | Meaning |
|---|---|---|
| `realized_cohort` | `_cohort_handoff.realized_cohort_schema` (`entity, cohort, kind, method, eol_method, period_decided, period_online, y_on, …, y_eol, period_eol, a_cap, pay, n_pay, r_loan, a_salv, nsv_eol, root, parent, size`) | The investments realised by the run so far, one row per cohort (investment decision), chain-cumulative: the cohort-table row of the deciding solve, in run years (a later solve compares its periods' run years with `y_on` / `y_eol`, no rounding repeated), its prices and loan ([Capacity symbols](#capacity-symbols-used-in-the-headers)) and its size (MW, MWh). A `reinvest_automatic` cohort is followed by its `generation` rows (`root` the cohort, size empty). A realized life extension is a row of its own (kind `extend`, `parent` the cohort it extends): a later solve counts it as capacity (`p_entity_all_existing`) but not as previously invested capacity or investment (`p_entity_invested`, the investment limits), retires it as model-built capacity, and offers its parent no other extension. |
| `realized_retire` | `[entity, cohort, period, value]` | Retired capacity per cohort and realised decision period, chain-cumulative; counts while the cohort is in service. |
| `realized_commission` | `[entity, period, commission_period, value]` | Realised investments with a construction lead time (coming online / in construction in a later solve). |
| `divest_cumulative` | `[entity, value]` | Cumulative divest per entity. |
| `fix_storage_quantity` | `[node, period, step, p_fix_storage_quantity]` | Parent-imposed storage quota (hard equality). |
| `fix_storage_price` | `[node, period, step, p_fix_storage_price]` | Parent's storage dual fed into `p_storage_state_reference_price`. |
| `fix_storage_usage` | `[node, period, step, p_fix_storage_usage]` | Parent's realized-usage allowance bound on the child via `node_storage_usage_fix_le`. |

**A period split across the solves of a chain** (each solve's `period_timeset` holds a part of it) has one set of
`timeset_weights` (a step has the weight of the first of the solves that holds it, `_step_weights.StepWeights.share`; a
solve that only plans the period keeps its own, times one factor that makes its counted hours those of the time that it holds or that
the solves below it realize, so its limits are what is left of the period's and the factor cancels in its costs; a market stage with
`fixes` takes the weights of its steps) and one length:
the hours the run realizes of it (`_realized_overlap.split_period_hours`, after the last-wins overlap resolution;
`solve_data/split_period_hours`).  In every sub-solve whose complete solve realizes a part of such a period,
`complete_period_share_of_year` and `p_period_share` are those hours / 8760 and `p_window_fraction` the sub-solve's
own part of them, so the objective, the carries above (`f_d_k`, the `represented` and `weight` columns) and the
outputs weigh every hour of the period alike, as the rolls of one rolling solve do.  The forecasts of such a sub-solve have the
length of the period they branch from, so the jump and the look-ahead of a realization roll weigh alike.  A stochastic solve that
only plans the period (its realization solve realizes it) keeps its own hours: all its steps weigh the same, and in its limits the length
cancels (`f_d_k` = (realized + planned hours) / own hours can then be above 1).  A period realized by one
complete solve keeps the solve's own share; `complete_hours_in_period` stays the solve's own hours (the inflow
scaling sums its own complete steps).  A period that earlier solves realized and a later solve only sees is not split.  A limit
that is a total over the run (the cumulative price ladder, `co2_max_cumulative`: `model/_run_totals`) counts what was
realized in full and the later solve's plan in hours that are realized not at all: `_period_reach.share_reached` gives
per period of the run the part reached and the weight of the solve's own hours, from `_realized_overlap.period_hours`
(`solve_data/period_hours`, the schedule of the run) and the realized hours carried.  A solve that realizes
what another one planned (`_realization.plans_realized`) has reached at least what that plan had.  `co2_max_cumulative` has a second
row family, `co2_max_cumulative_realized`, over the steps that the solve realizes itself (all but `look_ahead_steps`): it does not
count on CO2 removal that another solve would realize, so no solve owes for another one.  The warning W-0408
takes its shares from the same function.  A solve that holds only a part of a split period writes its `period_total` user-constraint rows for the part reached, less what was realized (the
`user_constraint` total below), as a roll does.

The other attributes are not carriers: `cycle_start_state`, `storage_level`, `scope_start_state`, which the cascade
(the `solve/_run_model/` package) reads for cyclic scopes and nested starts.  The end states a later sub-solve
continues from (storage level, units online, ramp flows, the online history), the window and holding series and the
running totals are not in the handoff: the run's realized timeline holds them (below).

### Realized timeline (running totals, end states)

The run's realized history lives in one run-scoped store, `solve/_realized_timeline.RealizedTimeline`
(`state.realized_timeline`, built by `native_run_model`), keyed by clock time on the base timeline: a step is a
`Cell` (base period, the period's rank in the run order, start and duration in the step clock's hours,
`_run_model/_step_clock.py`).  `resample` is the run's one resolution mapper (a power maps to the duration-weighted
mean — a cell wholly inside a step by its duration, a wholly covered step divided by its own, a step one cell covers
alone that cell's value, `whole` none for a step not wholly covered —, an energy pro rata — a cell wholly inside a step
whole —, events to the sum of the starts inside a step, a level to the value at the step's end); series (`write_series` / `history`) are read through it, a later write replacing
the hours it covers of earlier ones (`cells`; `latest` for a value of a key rather than of hours; `seqs` restricts a
read to given writes, e.g. the ends a sub-solve continues from).  The fixes of the market designs live there too
(`FIXES`, `write_fixes` / `fixes` / `lower` / `release` / `expire`, on the cells of each design's steps; see
[Market stages](#market-stages-the-stage-clock)).

The running totals are held there (`TOTALS`):

| Total | Columns | Read as | Meaning |
|---|---|---|---|
| `co2` | `[group, period, value, represented]` | `handoff/cumulative_co2` | Realized CO2 of the capped groups (`value` tonnes; `represented` the tonnes × years represented / period share of the realizing solve). |
| `own_co2` | `[group, period, represented]` | `handoff/own_co2` | The represented tonnes of `co2` again, per solve instance: what the earlier rolls of the reading solve emitted.  `co2_max_cumulative` keeps a solve to the CO2 debt of its own rolls (removal planned for later), not to that of other solves. |
| `co2_rounding` | `[group, period, value, represented]` | `handoff/co2_rounding` | What the solvers' tolerance leaves open in `co2`: the feasibility tolerance × the gross tonnes (emissions and removal added up; `emit/_co2_accumulators.rounding_of`).  A right side of `co2_max_annual` / `co2_max_cumulative` that asks for removal is that much looser, and W-0655 starts from it. |
| `commodity` | `[commodity, tier, period, p_ladder_cum_realized_mwh, represented]` | `handoff/cumulative_commodity` | Commodity bought per finite ladder tier: each tier of the solve's purchase × the part of it its realized steps draw (`_handoff_commodity.ladder_realized_shares`), in MWh of the solved hours (annual ladder) and × `years_represented` / `period_share` of the realizing solve (cumulative ladder). |
| `sim_hours` | `[period, p_ladder_cum_sim_hours]` | `handoff/cum_sim_hours` | Realized (simulated) hours per period (ladder and CO2 cap), weighted by unequal `timeset_weights` so that they add up to the period's hours (`_period_reach.counted_hours`, `solve._run_model._step_weights`). |
| `flowgroup` | `[group, period, flow, hours, weight]` | `handoff/cumulative_flowgroup` | Realized net flow and hours (Σ step_duration · timestep_weight) per flow group with a cumulative flow limit; `weight` the years represented / period share of the latest solve that realized steps of the period.  Read as `flowgroup_realized` into the carry of `{max,min}Cumulative_flow_{period,solve}`. |
| `storage_usage` | `[node, period, value]` | the cascade (`_nested_end_rows`, per solve instance) | Energy drawn from a storage an upper solve caps by fix_usage: a roll's cap is the upper usage from the start of the period less what the instance's earlier rolls drew, themselves or through the solves contained in them (`TotalSpec.nested`). |
| `user_constraint` | `[constraint, period, value, hours]` | `handoff/cumulative_user_constraint` | Realized flow and online terms (Σ step_duration · timestep_weight · terms) and hours of each `period_total` user constraint (`emit/_user_constraint_accumulators`).  Read as `user_constraint_realized` into the carry of the `process_constraint_*_period_total` rows of a solve that holds a period in part: constant × f_d_k − R / period_share, the capacity terms × (H + Hr / period_share), a fee's deviation × f_d_k. |

After each sub-solve the cascade writes its realized part (`flex_data/_realized_totals.write_realized_totals`: one
increment per total, the sum per key and period over `flex_data.realized_dispatch`;
the parent of a realization sibling writes nothing, its sibling realizes the same window; nor does a roll of a
market design's planning stage, which realizes nothing).  At the start of a
sub-solve `native_run_model` puts the totals into the `handoff/*` keys (`translate_totals_to_provider`): the
increments written by the sub-solves that started before it, folded in write order (sums add, a null stays null,
`weight` takes the latest write).  A realization sibling reads what its parent could: every realization roll,
also the first, counts what earlier solves realized.  Run order, not the sub-solve's first step, bounds a total: a
solve may hold periods that earlier solves realized, and the realized
cells of a run are disjoint (`_realized_overlap`, last wins).  A contained roll that loses all its steps to a
later run would count nothing and hand on no level, so its next roll would use the plan twice: it is not solved, nor is a storage roll
that contains only such rolls (`_realized_overlap.replaced_rolls`).  The outputs' "realized so far" (the CO2 fee
settlement, the flow-group fee report) add the solve's own part to what it read with the same fold (`add_totals`).

**End states** (`RealizedEnd`): after each sub-solve the cascade builds its realized end
(`flex_data/_realized_end.realized_end`, `_cascade._write_realized_end`; also after a Benders investment solve, which
a final solve of the same sub-solve replaces) with the producer's `unit_detail` / `online_left_out`
([Solve-level detail reduction](#solve-level-detail-reduction)) and writes it (`write_end`), placed at the start of
its last realized step (not a roll of a market design's planning stage).  At the start of a sub-solve `native_run_model` reads `state_at(solve, first step)` once
([Where a sub-solve's storage starts](#where-a-sub-solves-storage-starts)) and puts it into the `handoff/*` keys
(`translate_end_to_provider`; the storage level into both `handoff/roll_end_state` and
`handoff/upward_roll_end_state`); after the solve its own end goes to `produced_handoff/*`.  The step
(`OrchestrationStep.realized_end`) exposes it to tests.

| Field | Columns | Meaning |
|---|---|---|
| `roll_end_state` | `[node, value]` | `v_state` × unitsize at the last realised step; the start of the sub-solves that continue from it ([Where a sub-solve's storage starts](#where-a-sub-solves-storage-starts)). |
| `roll_end_online` | `[process, value]` | Committed jump-end `v_online` (unit count) per online process; the next roll's `online_change` first step (`dt_online_carry`) sees the prior commitment instead of a free start, so a unit that stays committed pays no start-up across the boundary and one that was offline does. |
| `roll_end_flow` | `[process, source, sink, period, step, duration, value]` | `v_flow` of every ramp-limited arc at the last realized step: the ramp carry-in (`p_roll_continue_flow`, `dt_ramp_carry`). Keyed on `roll_end_step`: an override without it is ignored, one with another step raises. |
| `roll_end_step` | `[period, step, duration]` (+ `end_rank, end_root, end_index, end_branch` when read) | The last realized step, the one the next solve's first step continues from; `_carry_routing.with_end_position` adds its position on the base timeline when it is read. |
| `online_history` | `[process, period, step, startup, shutdown, duration, hours_to_end]` | The realized `v_startup` / `v_shutdown` that a minimum up / down time still covers after the solve: the last realized step and its predecessors along `dt_ramp_link`, each with `hours_to_end` (hours from its start to the end of the last realized step); inside a forecasts-only fan under the tied forecast's steps. Rebuilt into `uptime_carry` / `downtime_carry` at the next solve's steps that follow its `dt_ramp_carry` and injected on the `minimum_uptime` RHS / `minimum_downtime` LHS. |
| `holding_end` | `[node, period, from_hour, baseline, continues, first_hour]` | Per storage node a max holding time acts on (its own `storage_max_advance_time` / `storage_max_delay_time` or a group's): where its longest holding window back from the end of the last realized step starts (hours on the base period's clock) and its baseline energy (MWh) in that period, which a solve that starts in another period moves its carried state from (the seam, `seam_terms`); `continues` / `first_hour`: whether its holding history goes on in the end it read, before the solve's first hour. |

**Window and holding series** (`solve/_realized_windows.py`; `RealizedEnd.series`, placed on the clock by
`write_end` under the end's write, so a sub-solve reads them through the same ends as its end state:
`RealizedTimeline.ends_read`).  The producers write only what the solve itself realized; the parts earlier solves
realized are their own series:

| Series | Keys | Written | Read as |
|---|---|---|---|
| `window_start` | `(kind, entity, period, w_key)` | The state (MWh) at the start of a storage balance window open at the end (`kind` node / group: the summed state), a point at the window's first step in that solve, by the solve that resolved it (it holds the window's start, or no earlier start was visible to it; `model/core/_storage_windows_handoff.py`). | `handoff/window_start_state` `[kind, entity, period, start, value]`: per (kind, entity, period) the latest window, its latest point.  A solve that starts inside the window ends it at this state (`model/core/_storage_windows.py`). |
| `window_flow`, `window_hours`, `window_limit` | `(kind, entity, period, w_key)` | Per realized step of a window limit's window open at the end (flow groups with `max_window_flow` / `min_window_flow`: the net flow, MWh; window_total user constraints: their flow and online terms) Δ·X and Δ; the limit at the window's first step by the solve that had none handed over (`model/_window_rows_handoff.py`). | `handoff/window_realized` `[kind, entity, period, start, value, hours, limit]`: `history(window_flow / window_hours, …, [(w_key, end − w_key)], "energy")` over the visible writes since the one that resolved the latest limit (a window started anew, W-0663, does not continue the part before it; a later write replaces the hours it covers: a nested dispatch replaces its upper solve's plan), that limit.  The solve that ends the window counts it (`model/_window_rows.py`). |
| `holding_in`, `holding_out`, `holding_lnk` | `(node, period)` | Per step on a holding-time storage's state chain back from the last realized step that ends inside its longest holding time: what entered / left the state, as in the state at the end of the step (× μ; NaN where no flow term reaches the node), and the step's log decay; a storage continued without history (W-0668) its carried deviation from the baseline as a step of no duration at the solve's first hour (`model/core/_storage_holding_handoff.py`). | `handoff/holding_history` `[node, period, start, duration, q_in, q_out, baseline]`: per node from the latest visible end holding its level (none when that end has no `holding_end` row for it), that end's steps after its `from_hour` and, where that end continued the history it read (`holding_end.continues`: its walk reached its first step, which continues a carried state), the steps before its `first_hour` of the end it read, and so on back; each × e^{Σ lnk of the later steps}.  A later solve adds the share of each row inside a step's window to its holding rows (H_in / H_out, `model/core/_storage_holding.py`). |

`native_run_model` puts the three frames into the `handoff/*` keys after `state_at`
(`translate_windows_to_provider`); `produced_handoff/*` holds what a solve continuing the sub-solve's own end would
read.

**Delay series** (`solve/_realized_delay.py`, R5).  With its end, a sub-solve writes `delay_flow` `(process, source)`:
the realized input flow (MW, `v_flow · unitsize`) of each delayed unit's input arc per realized cell (not the parent
of a realization sibling).  At the start of a sub-solve `translate_delay_history_to_provider` reads, through the ends
it continues from, the cells of each base period before its first step there, laid back to back so the last one ends
at that step (the delay's clock counts the modelled steps, not gaps between time blocks), the last max-delay hours:
`handoff/delay_history` `[process, source, period, lag, duration, value]`.  The load turns it into
`p_delay_history_input` `(p, d, t)` and the time shift `dtt__delay_duration` `(d_source, t_source, d, t_sink, td,
share)` (`preprocess/params/_derived/_delay.apply_delay_shifts`, after the window fractions): a source step delivers
over its own length `td` hours later, each sink step taking `overlap / duration` of it; a period held and realized
whole (or held whole only as look-ahead) wraps, a period held or realized in part does not (past its end dropped, its start from the history); a split realization roll's branch
period continues the label's jump (`d_source` = the label).

**Producer and transport.** `build_handoff_from_solution` (`flex_data/_handoff.py`)
populates one `SolveHandoff` from the just-completed solve's `polar_high`
Solution and the sub-solve's provider (which it requires). The cascade
transports the carriers through the Provider's `HANDOFF_*` keys
(`_provider_translators._FIELD_TO_KEY`) — zero disk round-trips — and the
override translator + `_apply_db_overrides` chain in `flex_data/_db_overrides.py`
translates each carrier into the next `FlexData`'s `p_entity_*` parameters
and the corresponding `n_*` / `ndt_*` / `p_*` sets
(`p_fix_storage_quantity`, `p_fix_storage_usage`,
`p_storage_state_reference_price`, …). Under `csv_dump=True` the four
`solve_data/` mirrors `p_entity_divested`, `fix_storage_quantity`,
`fix_storage_usage`, `p_roll_continue_state`
(`process_outputs/handoff_writers.py`) and the provider keys are written
for inspection; nothing reads them.

After a solve the `handoff/*` keys keep what that solve **consumed** (the
translated carriers and the carried end states and totals), so `load_flextool(work_folder,
provider=<post-solve provider>, db_reader=<the run's reader>)`
(`tests._support.load.load_scenario`) rebuilds the LP that
was solved.  The solve's own (**produced**)
`SolveHandoff` and realized end are written beside them under `produced_handoff/*`
(`translate_produced_handoff_to_provider`, `translate_end_to_provider(produced=True)`), with the running totals after the solve
(`translate_totals_to_provider(produced=True)`; e.g. the final
`produced_handoff/cumulative_commodity.csv` of a rolling ladder); nothing
in the cascade reads those keys.

**Unit-commitment continuity** across a solve boundary is hard-enforced
and timeline-aware: a `min_uptime` / `min_downtime` obligation opened near
a solve's last realized step carries exactly where `dt_ramp_carry` does —
into the first steps of the next solve that continue that step on the
timeline (`jump == 1`): the same period, a period that continues the
previous one, and the forecast branches that start with such a step. It
does not carry into a period that does not continue the previous one
(investment years that reuse one timeset, e.g. 2020 → 2025), across a gap
or into a representative-block start. The first step of a solve also names a
predecessor, the last step of the solve (the wrap of cyclic storages); its
`jump` is at most 0, also where that step stands just before the first one on
the timeline (a roll from inside one year into the next). The consumer counts elapsed time
from the `dt_ramp_carry` roots along `dt_ramp_link` and adds each history
step's `hours_to_end` (`params/_mintime.py`); it raises when the history
does not end at the carried step (history and step handed over from
different solves). Time-keyed carries (ramp, online, min up / down) reach
forecast branches through the `dt_*_carry` roots
(`_ramp_links._with_fan_members`); the period-keyed
`branch_periods_inherit_carry` (`params/_branch/_anchors.py`) is deliberately not
applied to them — `hours_to_end` plus the roots is its timeline
counterpart, and a copy per branch would count twice. A solve whose first
step continues a step of another time resolution (a 6 h storage roll
after an hourly dispatch) has no `dt_ramp_carry` there: it takes neither
the ramp nor the min up / down carry, and the cut-short look-back warning
names the step. A node with the default `penalty_method` (`regular`)
absorbs any forced-on generation through its downward penalty
(`vq_state_down`, a feasible spill); a hard-balance node
(`penalty_method = off`) can instead become infeasible when a
myopically-committed unit's forced generation cannot be absorbed — the
model correctly refusing an un-absorbable commitment, resolved by allowing
slack.

**Realization-solve carriers.** A realization solve (the deterministic
solve after a stochastic one) takes the handoff of its parent, which runs
right before it: the investments. The rolls of an author-declared rolling
realization solve run each right after the roll it realizes, with that
roll's realized window as their solve window
(`_realization.interleave_realization_rolls`, `native_run_model` step 1b):
stochastic roll k+1 continues from what realization roll k realized, as
the realized timeline answers in run order. The engine adds a realization
solve only to a single solve (a rolling `within_solve` solve is solved as
[realization rolls](#realization-rolls)). It decides the
units online and the reserve again with its own data. A commitment that a
later solve keeps is a market design's (`solve/_fix_ledger.py`: the fixes
of a planning stage, held in the later stages as `p_fix_online`,
`p_fix_flow`, `p_fix_reserve`), not a handoff carrier: the realized
timeline keeps the fixes over their validity window, which outlives the
next sub-solve. A
per-unit reserve pin as a handoff carrier was tried and removed (reserve
provision has no cost, so the stochastic solve's per-unit allocation is
degenerate; an `==` pin is infeasible against the profile, storage-reserve
and ramp rows when the realized data is lower); market stages fix reserve
awards with their lowering rules and slack instead (`m3/spec.md`). A new
pin carrier needs:

- one row in `SolveHandoff._FIELDS`, `_FIELD_TO_KEY` and
  `_HANDOFF_EMPTY_SCHEMAS`, and a `handoff/...` key constant in
  `preprocess/_provider_keys.py`;
- a producer in `flex_data._handoff.build_handoff_from_solution`;
- a FlexData field and its loader from the handoff key;
- one entry in `flex_data.coarse_pin_varies` when it pins a variable of a
  coarse process;
- its constraint, with an `EQ.` header and a `CONSTRAINT_FAMILIES` entry in
  `autoscale/_layer2_types.py`;
- the field in the `_reduce_detail` field list of the detail level that
  leaves its variable out (a reserve carrier goes in `RESERVE_FIELDS`).

### How the fix_storage carriers enter the child solve

The three `fix_storage_*` carriers translate into distinct LP wirings
on the child solve:

- `fix_storage_quantity` pins
  `v_state[n, d_upper, t_upper] * p_state_unitsize[n]` to the parent's
  realized state — a hard equality at the boundary timesteps. The
  `node_storage_fix` constraint family is gated on
  `p_fix_storage_quantity` being populated; the supporting sets
  `n_fix_storage_quantity` and `ndt_fix_storage_quantity` are derived
  from the Param frame at load time.
- `fix_storage_price` arrives on the child as a dual carrier folded
  into `p_storage_state_reference_price`. The objective term added by
  `use_reference_price` (`model._obj_storage_reference_price`) values `v_state` at the last
  step of each `period_last` period (and of a chained block tail, `model._horizon_end_steps`) by that reference price, so the parent's
  shadow price on storage at the boundary becomes the child's
  end-of-period valuation:

      − Σ_{n ∈ nodeState, (d, t) ∈ period__time_last : d ∈ period_last}
            p_storage_state_reference_price[n, d]
            · v_state[n, d, t] · unitsize[n]
            · rp_cost_weight[d, t] · inflation_op[d] / period_share[d]
            · pdt_branch_weight[d, t]

  with `inflation_op[d]` (`p_inflation_op`, the social discount factor of
  operating costs) = Σ over the years of `d` of the years' length ·
  `(1 + social_discount_rate)^−(years from the run start + discount_offset_operations)`.

  A representative-period node is valued on the end of its base-period
  chain instead (`_rp_storage.rp_chain_end_value`): `v_state_inter[n, d, b]`
  at each chain leaf `(d, b)`, weighted by `inflation_op[d] / period_share[d]`
  and the branch weight at the node's last step of `d` (no
  `rp_cost_weight`: the chain end is one chronological level), for a
  `bind_forward_only_blended_weights` node; a cyclic blended node takes
  no term (its chain closes on itself).

  The same parameter is also populated for any node whose
  `storage_binding_method` is `use_reference_price`, so the routing is
  unified and the dual carrier merely supplies values for the existing
  term.
- `fix_storage_usage` adds the `node_storage_usage_fix_le` constraint
  (`model._eq_storage_usage_fix`, gated on `n_fix_storage_usage` / `ndt_fix_storage_usage`
  / `p_fix_storage_usage` all being populated). The constraint pins
  cumulative realized usage at `nodeState_last_dt` to be at most the
  parent's allowance, indexed over the n_fix_storage_usage subset of
  nodes.

A parent on representative periods hands none of these from its block
states (relative to each block): `build_handoff_from_solution` leaves
`fix_storage_quantity` and `storage_level` None and builds
`SolveHandoff.storage_level_plan` (`[node, period, step, start, value]`,
`_handoff_storage._storage_level_plan`, from `model._rp_level`) for the
blended-weight nodes with a plan method.  The cascade reads it by
position on the base timeline (`_nested_storage._plan_points` /
`_plan_level`, `_carry_routing._TimeIndex.timeline_position`): each
horizon end gets a `storage_roll_end` row `plan_fix_quantity`, which
`_storage_links._plan_target` turns into a
`node_balance_fix_quantity_eq_lower` target clipped to
`p_state_upper · p_state_unitsize`; the start a lower level borrows, and
the start of every roll that begins a `bind_within_period` period, come
from the plan too.  The same restart holds below any upper solve
(`_nested_storage._upper_restart_level`): a node the upper fixes by
quantity or usage starts, also over a carried level, where the upper's
plan restarts — the first step of a period for `bind_within_period`
(the upper's `scope_start_state`), the upper's first step for
`bind_within_solve` in a rolling solve (`cycle_start_state`); the nodes go
to `_RollingStorage.restarted`, so `_rolling_storage._scope_rows` gives
the roll `scope_carry`, and a step in the level is noted (W-0651).
A period that begins later in a roll (not its first period) and whose
last step the roll does not hold starts from the same restart level:
`_nested_storage._later_period_starts` writes `storage_roll_end` kind
`period_start` (node, MWh, period), and the model drops that period's
wrap (`_self_discharge.period_start_first` / `state_links`) and adds the
start term (`_node_balance._period_start_terms`); its end is the horizon
end the upper solve fixes.
`SolveConfig.hands_plans(upper, period, lower)` says
whether a solve hands its plans for a period to a solve it contains.
`_run_model._rp_methods._check_nested_storage_plan` checks a solve that
hands plans before it is solved: from representative periods, the storages
the plan cannot carry (`_rp_hand_off_problems`: fix_usage / fix_price, a
plan method without `*_blended_weights`) and a contained solve on another
base timeline; from any solve, a follow_quantity node without an upward
balance slack.
A `follow_quantity` node (plan or `storage_level`) gets `follow_quantity`
(the horizon-end target), `follow_floor` (with its period: the model end,
and each period end of a storage bound over periods) and `follow_price`
rows (`_nested_storage._follow_rows`); the model writes
`storage_follow_quantity_ge` with `vq_follow_quantity_short`, priced by
`_obj_storage_follow_shortfall`, and `storage_follow_quantity_floor`
(`_storage_links._follow_target` / `_follow_floor` / `_follow_price`).

On the producer side `build_handoff_from_solution` sources each metric
independently — quantity from `v_state` at fix-storage timesteps, price
from the `fix_storage_*` row duals, usage from the realised flow integrals
— so a fixture exercising one metric doesn't force the others to be
populated. The `OVERRIDE_*` siblings of `HANDOFF_FIX_STORAGE_QUANTITY` /
`_PRICE` / `_USAGE` let the orchestrator inject parent-imposed values
without re-solving the parent.

### Where a sub-solve's storage starts

`roll_end_state` is the state (MWh) at the last *realised* step of a
sub-solve.  Which sub-solve's end a later sub-solve continues from is
decided in one place, `RealizedTimeline.state_at`
(`solve/_realized_timeline.py`, run-scoped, created in
`_run_model.native_run_model`):

- every realised end (`write_end`) is kept with the sub-solve's
  nesting level (`nesting_level`: 0 at the top, +1 per `contains_solve`;
  an auto-spawned realised-dispatch sibling takes its parent's level) and
  the clock point where its last realised step starts;
- a sub-solve continues, per node, from the latest end written before
  it started at its own level or deeper that lies before its first
  step (W-0502 names an end that does not).  That gives the next roll,
  the next solve of a sequence, the upward feedback (a storage roll
  continues from the dispatch below it), and the first dispatch roll
  under a later storage roll.  A sibling's cut-off is its parent's
  start, so it never takes its parent's end-of-window state, unless that
  end lies before the sibling's first step (the realization of an
  investment solve that starts at the reveal);
- a level's first appearance has no end: the node is "first" and
  starts from `fix_start` (or free); W-0503 names it when a shallower
  level realised a state before it.

At iteration start `_run_model` writes the carried frame into both
`HANDOFF_ROLL_END_STATE` and `HANDOFF_UPWARD_ROLL_END_STATE` (after
the handoff translate, before the external override
translate, so an override still wins).  In the model
(`model/_self_discharge.py`) the carried nodes are the nodes of
`p_roll_continue_state`: they get the carry terms (except cyclic and
representative-period nodes) and no `fix_start` pin; the others get
`fix_start` (or the open first step).  `p_nested_solve_first` is not
read by storage (it gates the divest history).

`window_start_state` / `window_realized` are read through the same ends (the window and holding series of the
realized timeline, `solve/_realized_windows.py`): the window a sub-solve continues began in a solve whose state it
may continue; `holding_history` per node, from the end its level comes from and back through the ends before it.

**Time windows** (`model/_windows.py`): `solve/_run_model/_step_clock.py` writes the step clock of every sub-solve
(`solve_data/step_clock`: each step's start and length in hours from the first step of its base timeline, on a
date-time timeline the step's date-time minus that hour, and the gap-free piece of the complete solve that holds it).
The window API places windows of W hours on it (`step_windows`; a day / week aligned W needs one calendar phase per
period).  Each window has a key, `w_key`: its start before the cut by a piece, the same in every solve and roll that
holds part of it; the carries (`window_start_state`, `window_realized`) match on (entity, period, `w_key`) through
`with_carry`.  Within a solve a window is its (period, `w_start`): pieces of one W window cut by a gap share the key.
A roll of a rolling solve that realises a part of a window whose end it does not see stops the run
(`unseen_windows`, `check_rolls_see_windows`; the rolls that hold the end of their solve instance,
`FlexData.roll_closes_solve`, are exempt).  The API walks back along each step's path in time (`time_path`: the
`dtttdt` predecessor where it is adjacent in time, so a window follows a forecast across a realization roll's seam
and never wraps) and returns the members of each window that closes in the solve (`fixed_windows`) or holds a given
step (`window_through`).  `model/_window_rows.py` maps a term of each step onto its window's last step
(`on_window_rows`: weights = step durations) for the window flow limits and the window_total user constraints.
The max holding time (`model/core/_storage_holding.py`) walks back from every step of a storage along its own state
chain (`walk_back` with a path per storage: the state links of its binding method that are also adjacent in time),
so a wrap, a gap or a period start ends its windows; the storage is at its baseline there (`storage_holding_baseline`)
and starts at it (it joins `storage_fix_start` with its `storage_state_reference_value`, `flex_data._load`).  The
flow terms are `_balance_terms.balance_flow_terms(step_as=("d_back", "t_back"))`: the node balance's own terms
indexed by the window member's step and weighted per (anchor, member) by the share and the self-discharge decay.

The step group of an end (`STEP_GROUP`: `roll_end_online`,
`roll_end_flow`, `roll_end_step`, `online_history`, with `unit_detail` /
`online_left_out`) is carried by the same rule, taken whole from the
latest end with a realised step: the next dispatch roll continues the
commitment, the ramp and the min up / down history from the dispatch
realised last, also across a storage or investment solve in between.
The producer extends the min up / down history the sub-solve read from
the store (`RealizedTimeline.read`) when its realized chain reaches the
step that continued from it (its `dt_ramp_carry`), adding that step's
`hours_to_end`.  The handoff (investment chain, storage plans) is
another matter: a nested sub-solve takes its parent's whole
([Solve-to-solve handoff](#solve-to-solve-handoff)).  The running totals come from the same store
([Realized timeline](#realized-timeline-running-totals-end-states)), at
any level.

### Where the storage chain ends

`period_last` (`solve_data/period_last`,
`_solve_writers._compute_first_and_last_periods`) is the solve's last
period and its stochastic branch siblings (the `period__branch` rows of
its anchor that end on the same timestep).  An earlier period of a
multi-period solve is not last even when it ends on the same timestep
name (periods sharing one timeset).  The horizon-end conditions
of `storage_solve_horizon_method` (`model._horizon_end_steps`) apply at
`nodeState_last_dt ∩ period_last` and, in a rolling solve, at the end
of a chained `bind_intraperiod_blocks` tail that a looping period
follows (`_self_discharge.block_tail_ends`: a period the roll holds in
part, not last, from whose last step no block state link continues).

`fix_end` / `fix_start_end` (`storage_fix_end`) pin the state at
`nodeState_last_dt ∩ period_last` to `storage_state_end` of the built
capacity (`storage_state_end_binding`, `model._eq_storage_end_binding`),
in every sub-solve whose horizon holds the last step of the entire
model.  `_run_model` computes that flag per
sub-solve (`_carry_routing.reaches_model_end`: the sub-solve's end — the
base-timeline position after the last step of its periods, so an
aggregated `new_stepduration` step covering the last hour counts and a
stochastic solve ends with its terminal branches — equals the latest end
over all sub-solves of the run; a sub-solve that cannot be placed in
time does not reach it) and emits it as
`solve_data/storage_solve_at_model_end`
(`FlexData.storage_solve_at_model_end`, default True for a single solve
or a FlexData built without the cascade).  So an investment solve and
the last dispatch roll that both run to the end are both pinned, also
a roll whose look-ahead reaches it; each realised-dispatch sibling is
judged on its own steps.

Precedence at a step where several end conditions meet
(`model._nested_fixed_end`): an upper-level nested fix wins over the
end pin for `fix_quantity` (`node_balance_fix_quantity_eq_lower`, a
second equality on the same state) and `fix_usage`
(`node_storage_usage_fix_le`, which the pin could make infeasible), not
for `fix_price` (an objective term).  The horizon-end reference value
(`storage_state_solve_horizon_reference_value`) yields to all three,
`fix_price` included (`ndt_fix_storage_price`, the steps of
`handoff/fix_storage_price`).

A `fix_start_end` node ignores its `storage_binding_method` (reference/nodes.md,
exception `bind_forward_only`): `_run_model._rp_methods._fix_start_end_chains_forward`
rewrites the per-solve `input/node__storage_binding_method` frame right
after `_downgrade_rp_methods_for_non_rp_solve` (so a blended node of a
solve without representative periods goes blended → plain →
forward-only), mapping `bind_within_timeblock` / `_period` / `_solve` to
`bind_forward_only` and the `*_blended_weights` cycles to
`bind_forward_only_blended_weights`.  Every `storage_bind_*` set of the
solve and `nodeStateBlock` come from that frame, never from the database
method, and every sub-solve (rolling, nested, stochastic, the Benders
region subproblems built from the solve's FlexData) passes that site.  `bind_intraperiod_blocks` stays (it is an
aggregation, not a cycle scope): `model._self_discharge.block_forward_nodes`
(`nodeStateBlock ∩ storage_fix_start ∩ storage_fix_end`) chain their
blocks forward in every period on `block_forward_lag` (the
`bind_forward_only` lag on the block steps, the construction a rolling
roll uses in a period it holds in part), with the start in the first
block's balance, the end pin on the last block and the matching end of
`bind_forward_only` (`storage_state_end_match_share`; both are
`_self_discharge.forward_nodes`).  So the start pin and
the end pin never sit on one state: a cyclic node is pinned at its wrap
target by `fix_start` only, and at its end by `fix_end` only.  In a solve
on representative periods the mapping is `_FIX_START_END_FORWARD_RP`: every
cyclic method and `bind_intraperiod_blocks` become
`bind_forward_only_blended_weights`; in a solve that also has periods
without representative periods they become `bind_within_timeblock`
(`_FIX_START_END_MIXED_RP`).  Plain `bind_forward_only` is a configuration
error in both (`_reject_plain_forward_in_rp_solve`, checked on the
database methods before this mapping).

Then `_run_model._rolling_storage._timeblock_binds_within_period_in_roll` rewrites
`bind_within_timeblock` to `bind_within_period` in a rolling solve
(`_reject_rolling_with_gaps` has made sure each period is one timeblock),
so the per-period rolling rule (`_scope_rows`, `scope_*` rows) applies to
it.  Order per sub-solve: non-RP downgrade → `_reject_rolling_rp` /
`_reject_rolling_with_gaps` / `_warn_plain_cyclic_in_rp_solve` /
`_reject_plain_forward_in_rp_solve` → fix_start_end → rolling timeblock.
`_restore_methods` captures the frame after these rewrites.

Storage warnings and notices print one line per code and complete solve,
naming how many nodes and the first (`run_warnings.warn_grouped(code, names,
solve=...)`: W-0534..W-0539, W-0580..W-0583; `notice(..., solve=...)`); the
values per node go to the `flextool.warnings` logger at debug level.

## Flex-temporal decomposition

A node of a `group` whose `new_stepduration` is longer than the solve's
step is a *coarse node*.  A coarse node is balanced once per coarse
step by `nodeBalanceCoarse_eq` — `nodeBalance_eq` summed over the fine
steps of the coarse step — and a coarse storage node keeps one state per
coarse step (`stateConstantCoarse_eq`).  No arc is filtered or weighted by
block: every arc enters the balance of both its nodes.  A unit or
connection whose every balance node is coarse (`processCoarse`) has one
flow, units online, start-up / shut-down, reserve and exact direction per
coarse step (`model/_coarse_flows`: aliased levels, events at `b_first`,
averaged `<family>_coarse` twins of its arc-local rows); rows coupling
several entities follow the row rule (averaged per coarse step when every
member is coarse, else per solve step with the coarse terms constant).
Only a delay keeps a process at the solve's step.  Readers expand coarse
variables through `engine/output/_coarse_flows` (`COARSE_VARS`).

- `model/_coarse_flows` — `alias`, `domain`, `add_cstr` (twins),
  `add_row_rule_cstr` / `row_partition` (row rule), `ramp_rows`.
- `params/_coarse.coarse_process_frames` + `flex_data.coarse_process_*`,
  `coarse_tie_straddles`, `coarse_pin_varies` — which processes are coarse,
  which keep the solve's step and why (info line), and the notice reasons.
- `emit/_blocks.py` / `_block_layout.BlockLayout` — per-solve node blocks
  (`entity_block`) and block step durations; the default block's period
  boundaries give `nodeState_last_dt`.
- `params/_coarse.coarse_node_frames` — the one source of the coarse
  steps (`nodeCoarse`, `node_coarse_step`, `node_coarse_interior`), cut
  from the solve's own steps at gaps, timeset-block / period / roll
  starts, representative-block starts and a roll's realized end; called
  at the end of `load_flextool` for every (sub-)solve.
- `bind_intraperiod_blocks` storage nodes (`nodeStateBlock`) are balanced
  per timeset block by `nodeBalanceBlock_eq`: `nodeBalance_eq` summed over
  the block, the state change through `dtttdt_block_lag` (state constant
  within the block, `v_state` of a block = its end state).  The blocks of a
  period loop; in a rolling sub-solve the blocks are also cut at the
  realized end, and the periods the roll holds only in part
  (`period_block_chain`, from `solve_data/roll_period_whole`, written by
  `_run_model`) take the `bind_forward_only` lag instead, so the node is an
  open-start node there (`_self_discharge.block_open_nodes`).

See [decomposition.md § 3](decomposition.md#3-flex-temporal-decomposition).

## Stochastic branches

`solve/_stochastic.StochasticSolver` reads `solve.stochastic_branches` from
the source DB and decorates each affected period with branch-suffixed
clones (`y2025` becomes `y2025`, `y2025_low`, `y2025_high`, …).
Branches enter the active-time lists and get LP variables; only the
realized branch contributes to `realized_time_lists`,
`plan_time_lists` and the handoff carriers.

Behaviours to know:

- **Stochastic nodes** are the nodes of the `include_stochastics` groups plus the built-in storages' state nodes
  that follow their node there (`group_follow_node`, read through `flex_data.structural_group_node`; see the
  storage view above): their storage use, first state and fan start are tied across forecasts.
- **Zero-weight branches**: excluded from `new_active_time_list` but
  still appear in `solve_branch__time_branch_lists` under certain
  three-way conditions on `branch != period` and the realized flag.
- **Sticky branch suffixes across periods**: when a roll's jump
  exceeds a period length, branches continue into subsequent periods
  reusing the same `period + "_" + branch` naming.
- **Single realized branch per period** (otherwise loud failure).
- **Investments of the branch copies** follow `solve.invest_solve_branching_method`
  (investment solves only; `SolveConfig.invest_branching_method_for`, refused
  elsewhere by `check_invest_branching`).  The resolver feeds the internal
  switches the model reads: `recourse_invest` (written as
  `solve_data/stochastic_invest_method.csv`), the invest tie periods
  (`invest_tie_periods_for` → `pd_non_anticipativity_invest_periods`: the reveal
  period under `investments_after_reveal_period`, tied by
  `add_invest_constraints`) and the operational window
  (`operational_window_for`: empty for an investment solve, so nothing
  operational is tied; unset for a dispatch solve, which ties its committed
  window).  Under `operations_only` the investments stay on the period labels.
  A per-branch investment is never realized; the handoff realizes the tied
  reveal-period copy under its label (`flex_data._handoff_inputs._label_tied_cohorts`), and the
  realization solve of an investment solve starts at the reveal
  (`SolveConfig.realization_window`).

The non-anticipativity constraints (`add_dispatch_constraints`
in `_non_anticipativity.py`) close the LP back together at the anchor period across
sibling branches — the storage use (`v_flow` into a stochastic node), the first state and block
starts (`v_state`), `v_online` and `v_reserve`; which of them a solve has is its role (`na_role`: `full`, or
`market` for a roll of a stochastic planning stage, which ties only what its stage fixes and adds
`non_anticipativity_flow`). The implementation pins the
sibling-branch variables via Var renaming (`d → b`) so the engine's
join routes the same Var through two key columns at once.

### Realization rolls

A top-level rolling solve (or the realization stage of a market design) with `stochastic_branches` and an explicit
`dispatch_realization_method` `within_solve`
(`_realization_tail.realization_roll_method`; not with an
author-declared realization solve or nested solves) is
solved as realization rolls R_k (`roll_tail_plan` → `RollTail`, keyed on the
sub-solve). R_k dispatches its jump once with the `realized: yes` branch's
data, read as one timeline (`RealizedTimes`), under the period's
own name (the label), and after the jump looks ahead with every forecast
made at the end of the jump (`roll_branch_rows`): each forecast copy `p_f`
holds the steps after the jump, so the path of forecast f is the jump plus
`p_f` (the trunk). A roll whose horizon ends with its jump is
`deterministic` (realized data only). R_k is the only solve of the roll. A
commitment against the forecasts that a separate realization keeps is a
market design (a stochastic planning stage fixing `online` of a group, and
a `within_solve` realization stage whose rolls are R_k on the stage clock;
the data version 88 upgrade writes it for `separate_dispatch`, and for a
`within_solve` solve whose added realization solve kept the units online of
`_fix_in_uc` units: a single solve with a `realized: yes` branch, a rolling
one in a model with delayed units). Single solves keep the realization solve
over their realized periods.  A market design runs from `model.solves`
(`check_market_designs`: one inside an investment solve is an input error
naming both; any other nesting is refused too — the stage clock and the
fixes are the realized timeline's of a top-level design).

A split roll (a jump that ends inside a period) gives the base period both
the jump steps and forecast copies after them, so per-period rows and
step-pair relations must be path-aware. Four checks turn a missed case into
an internal error, not a different LP: G1 (period-level rows,
`PERIOD_ROW_KINDS` / `REVIEWED_STEP_LEVEL` in `model/_period_rows.py`), G2
(every `(d, t)` cell has a branch weight), G3 (no self-wrap) and G4 (the
tail links to the jump end; both over `STEP_RELATIONS` in
`preprocess/_step_relations.py`). They do nothing without a period label
with steps. A new period-level constraint family and a new FlexData frame
that links two steps must be registered there; the coverage tests refuse
an unregistered one.

### Market stages: the stage clock

A `market_design` solve (design: `specs/market_simulation/design.md`) is expanded by
`solve/_run_model/_market_clock.py` instead of `_process_rolling_solve`: the steps of the design solve's own
`period_timeset` are the clock (`DesignClock`: hours from its first step, gaps not counted — the hours of the stage
parameters, mapped onto the run's step clock in that one class); each stage (`market_stages`, a
`rolling_window` solve) rolls at `decision_offset + k · jump` with the window a rolling roll has
(`create_rolling_solves`: the steps that start in [T, T + horizon)); the rolls of all stages are merged by (decision
time, rank).  Roll names are `<stage>_roll_<k>` and each stage is a complete solve (its own `new_stepduration`,
solver, scaling).  Each roll's `StageRoll` (decision time, delivery window from `lead_time` and `fixing_duration`) is
in `SolveConfig.market_rolls`.

The last stage is the realization: it realizes its jumps.  A **planning stage** (any other,
`_market_config.is_planning_stage`) realizes nothing, writes no outputs (`_cascade` skips
`write_outputs_for_solve`) and is never a predecessor: `native_run_model` does not make it `last_captured_solve` and
does not record the model-start storage level from it, and `_cascade` writes neither its end state nor its running
totals to the realized timeline, so every roll starts from what the realization rolls realized.  Its rolling-storage
instance bookkeeping (`_RollingStorage`, keyed by its own (stage, parent)) is kept.  A planning roll that no realization roll could use (delivery from the clock end, or
after the last realization roll) is not made, so a design run ends with a realization roll.  The interleave of an
author-declared rolling realization solve with its stochastic solve's rolls
(`_realization.interleave_realization_rolls`) is independent of the stage clock: a stage has no realization solve, so
a market design never reaches it; the stage clock interleaves the stochastic and the realizing rolls at their own
cadences instead.  A stage with `solve_mode` `single_solve` decides once (jump = horizon
= `_market_config.ONCE`, infinity, set by `resolve_stage_modes`): one roll from the first start of its steps at or
after its `decision_offset` to the clock end; its decision interval (`StageRoll.jump_end`) ends with its last
`realized_periods` (the clock end without them), and so its fixes without `fixing_duration` and its tie: the periods
after it are its look-ahead.  It is left out of the nesting check.  The design solve's `rolling_duration` ends the
clock (`plan_stage_rolls(duration=)`, the steps that start before it, as `create_rolling_solves`).

**Stochastic stages** (`m4/spec.md`).  A stage with `stochastic_branches` reads them by its
`dispatch_realization_method` (deterministic: its realized branch).  A planning stage with `within_solve` fans out at
each decision time (the plain rolling fan); `native_run_model` 3.1 puts its tie cells — the fan labels' steps from the
decision to `_market_clock.tie_end` (the later of `StageRoll.jump_end` and the delivery end) — in
`solve_data/market_tie_cells` (they join `dt_non_anticipativity`, `_per_solve`; not `committed_in_fan`, which feeds the
committed-window check and the online carry of a predecessor) and the stage's `fixes` in `solve_data/market_ties`
(`emit_market_ties`; FlexData `na_market_ties` (kind, p), p null for `all`).  Its role is `market`
(`_non_anticipativity.na_role`): only the fixed decisions of the fixed processes are tied (online, reserve, and the new
`non_anticipativity_flow` over `fixed_arcs` without the arcs whose profile asks for flow, `_arcs_with_a_floor`), never a cell an earlier fix already holds (`_without_fixed`: a fix
lowered per forecast would contradict a tie).  The realization stage with `within_solve` gets realization rolls R_k
(`_realization_tail.realization_roll_method` counts it as top level).  The fixes are kept on the realized timeline:
a forecast copy's step is placed on its fan's period (`Cell.base`), so a stochastic roll reads each fix at every period
with the step (the fan's period and each forecast copy); a planning roll writes the values of one forecast (the
first by name; the forecasts hold the same values over the delivery window: `_fix_ledger.reference_schedule`),
which the store places on the fan's period; lowerings and releases at a
forecast copy's step are not written back (`RealizedTimeline.lower` / `release` skip a row whose period is not its
cell's base).  The realized-switch check and W-0508 skip planning stages (they realize nothing and decide
with the forecasts made at their decision times).

**The fixes** (the fix ledger: `RealizedTimeline` *Fixes*, `write_fixes` / `fixes` / `lower` / `release` /
`expire`; the market side in `solve/_fix_ledger.py`) carry what the planning stages fix.  They are not a handoff
carrier: fixes outlive many rolls of faster stages, and planning rolls stay out of `last_captured_solve` and the
realized end states and totals.  The stage parameters keep their own hours (`_market_clock.DesignClock`: hours over the
design solve's steps, a gap not counted — `StageRoll`, the tie window); `DesignClock` is the one adapter to the step
clock: `native_run_model` places the design's steps on it (`state.market_clocks`), `window` gives the design steps of
a delivery window, `point` an hour as a `TimePoint`.  The store keeps per (design, decision type, key, cell of a design
step) the fix (`value`, lowered; None once released), the value as written (`decided`) and the writer's window end
(`until`).  At the start of a market roll `native_run_model` expires the fixes of the cells that end by its decision
(`expire`, next to `state_at` / `total`) and reads its steps (`fixes`: each step every cell inside which holds a fix,
the `resample` `power` mean with `whole`; kept as what the roll read, `fixes_read`, with its steps).  The market keys
are put on the provider of every sub-solve of a run with a design (`put_market_fixes`: `solve_data/market_fix_online`,
`solve_data/market_fix_flow`, `solve_data/market_fix_reserve`; empty for a sub-solve that holds none, since the level
provider is reused).  After the roll solves, `_cascade` calls `_fix_ledger.close_market_roll`: `lower` / `release` the
roll's `current_fix_lowered`, then `stage_schedule(sol, data, fixes)` — the units online (snapped as the realization
pins) and the flows in MW (`(v_flow − v_flow_back) · unitsize`) of the processes the stage's `fixes` select
(`input/group__process`; `fixed_arcs`: the arcs into a node, or a unit's arcs from a node when it has none) — goes to
the market report and, of a planning roll, to `write_fixes` over the cells of its delivery window (`resample` `power`:
a step's value on each cell inside it; a later write replaces the same key and cell).  The market report
(`output/_market_report.MarketReport`, `state.market_report`) writes the schedule (what the roll wrote), the prices and
the imbalance against the fixes as decided (`fixes(decided=True)`): one ledger for the run and the report.  The loaders add the online
fixes to `p_fix_online` (`online_fix_eq_*`, which rounds to the nearest whole unit unless integers are relaxed) and read `p_fix_flow`
(`flow_fix_eq`; a coarse process whose fix varies within a coarse step keeps the solve's step,
`coarse_pin_varies`).

**Lowering** (`preprocess/flex_data/_fix_caps.py`, design §4 rules 1–2).  The cascade, on a market roll
(`SolveState.current_market_roll`, set by `native_run_model`), after `apply_reduce_detail` and the coarse frames:
`market_fixes_yield_to_stage_data` lowers `p_fix_flow` / `p_fix_online` in place to the roll's own data in one pass
(flow: |F| ≤ the `maxFlow` RHS × unitsize, ≤ an upper / fixed profile (a fee side counts as a limit; a reverse flow F < 0 of a
one-variable connection ≥ a lower / fixed one), an indirect unit's fixed output sum ≤ `maxOutputSum`, released below a lower /
fixed profile (on such a connection also above a negative upper / fixed one); online: ≤ the units built and `online_limit_cells`, whole
units unless relaxed; min load: n′ = min(n, Σ_{A_p} F / (min_load · unitsize)), then the fixed flows ≤ what n′
units hold; a coarse process on its coarse-step means), notes W-0599 and leaves the lowered cells in
`SolveState.current_fix_lowered`; `carried_obligations_yield_to_outages` follows (it cuts the carried up-time only; a
market fix is capped already); then
`market_min_time_rows_between_fixes` trims the min up / down look-backs whose start-ups or shut-downs follow from
fixed values only.  `core._ramp._without_rows_between_fixes` drops the ramp link rows with a `p_fix_flow` cell at both
steps.  After the roll solves `close_market_roll` calls `RealizedTimeline.lower` (each cell inside a lowered step ×
after / before), so later rolls read the lowered value (one-way).  The min-load coupling also holds the per-output floor of a
multi-output unit (`min_share_of_min_load`).

**Storages and the last resort** (design §4 rules 3–4).  After the min-load coupling
`flex_data._fix_storage.storage_forward_check` follows each forward-chained storage state node from its carried
(`roll_continue_state`) or `fix_start` level with the recursion of `nodeBalance_eq`
(`S_t = (S⁻·(1 − β) + inflow + Σ c·x·Δt) / (1 + α)`, free arcs as ranges, bounds from `maxState` and the hard state
profiles; the input of a one-input indirect unit derived from its fixed outputs): one fixed discharge (charge) and
nothing free → lowered to keep the level in bounds; otherwise the flow and online fixes of every process with an arc at
the node are released from that step (in the roll to its horizon end) and `RealizedTimeline.release` drops them up to
the end of their window (each fix keeps `until`, the writer's delivery end; the `decided` value stays for the report); nodes are followed again until a pass changes
nothing; the min-load coupling then runs again.  The cascade's
`current_fix_lowered` is `{"lowered": …, "released": …}`.  `flow_fix_eq` carries `vq_flow_fix` ∈ [0, |F| / unitsize]
(sign of F), priced in `_obj_flow_fix_slack` at the penalty of the node the arc feeds (`penalty_up` of the sink, of
the source for a negative 2-way fix; `penalty_down` of the source of a unit with no output; none where that side is
off); after the roll solves `report_fix_slack` notes each use (W-0700).  Coarse nodes, blocks, representative and
cyclic storages and the storage end rows are left to the slack.

**Reserves** (design §4 "Reserve", `m3/spec.md`).  The fixes' third decision type `reserve` keys
(process, reserve, upDown, node) in MW (`stage_schedule`: `v_reserve · unitsize`); it reaches a roll as
`solve_data/market_fix_reserve` → `p_fix_reserve` (`model/_reserve_market.load_fix`, from `_reserve.load_data`).  A
roll whose own data demand no reserve of (r, ud) has no `v_reserve` columns for it (`demanded_reserves` prunes
`prundt`): `_reserve_market.keep_fixed_providers` (end of the load) adds the fixed relationships × dt back.  The
lowering caps an award to `max_share · c · existing_count · availability · unitsize` (`_fix_caps._reserve_caps`;
`lowered["reserve"]`); `reserve_fix_eq` holds `v_reserve + vq_reserve_fix = R / unitsize`, the slack priced at the
largest `penalty_reserve` of the reserve's groups at the node (`report_fix_slack` → W-0701).  The requirement rows are
the roll's own.  A realization roll gets its realized steps in `solve_data/market_reserve_release`
(`put_market_fixes`); with `input/reserve__release_method` (`reserve.realization_release_method`) the loader makes
`reserve_released_dt` (r, d, t): `_reserve_market.requirement_over` drops those cells from the requirement rows (and
the requirement report), and `reserve_fix_eq` holds every award there at 0.  `_ramp._without_rows_between_fixes`
keeps a dropped link row of a fine arc that holds reserve in the row's direction as a reserve-only row (`__kind`
`reserve`, the link's ρ̄; the fixed flow change left out).  The storage forward check is unchanged: a free flow is
already a range up to its full capacity, and an award's storage energy is left to the slack.

## Public API

`flextool.engine`'s public surface (`__init__.py` `__all__`; the package-level
API of the other packages is in architecture.md
[Public API surface](architecture.md#public-api-surface)):

| Symbol | Notes |
|---|---|
| `FlexData` | The single input dataclass. Everything else either produces it, consumes it, or transforms it. Sets unprefixed, parameters `p_*`. |
| `load_flextool(source, *, provider, db_reader, handoff=None)` | Builds `FlexData` for one sub-solve from its `FlexDataProvider` + `SpineDbReader`. `source` (a `Path`, a `str`, or a `CsvSource`) is the work folder; it only forms the provider keys and is never read. Without `provider` or `db_reader` it raises `FlexToolConfigError`. In the live cascade `_drive_cascade` passes both. |
| `build_flextool(m, d, *, scale_the_objective=1.0, solve_name=None)` | The model build. `m` is a fresh `Problem` / `WarmProblem`; `d` is the populated `FlexData`. Returns `None`; mutates `m` in place. |
| `run_chain_from_db(input_db_url, scenario_name, work_folder, ...)` | The usual entry point: a DB scenario end to end. Fills the Provider and the `RunnerState` from the DB, then calls `run_orchestration`. |
| `run_orchestration(state, work_folder, ...)` | One layer below: takes a pre-built `RunnerState` (with `SolveConfig` and `TimelineConfig` resolved), drives the rolling / nested / stochastic cascade and returns one `OrchestrationStep` per solve. |
| `OrchestrationStep` | Per-solve result: `solve_name`, `solution`, `handoff`, `warm_used`, `obj`, `optimal`. |
| `SolveHandoff` | The cross-solve carrier ([Solve-to-solve handoff](#solve-to-solve-handoff)); `is_empty()` is True when no carrier is set. |
| `FlexInputSource` / `CsvSource` | The work-folder source protocol family ([Data sources](#data-sources)). |
| `InputSource` / `SpineDbReader` / `InMemoryReader` | The per-parameter-frame source protocol family. |

`FlexDataProvider` is not re-exported (`preprocess/_flex_data_provider.py`).
`flextool.engine_polars` is the old package name, an alias of this API and
`_provider_keys` only.

## Where to start when…

| You want to… | Start at | Then read |
|---|---|---|
| Add a constraint that uses only existing parameters | `model/core/_build.py` table of contents in `build_flextool` | Write an `_eq_<family>(b)` function: an early-return guard on its flag (`if not b.has_<x>: return`), then an `EQ. ─── <name>` header (formula, one to three lines on what it does) above the `m.add_cstr` call. Add it to the table of contents next to related families. A constraint of an optional feature goes into that feature's module (`add_constraints(b)`). Placement sets the LP row order: check the effect with `tools/lp_snapshot.py`. Register the constraint name in autoscale `CONSTRAINT_FAMILIES` (architecture.md [Layers](architecture.md#layers-bottom-up)), a period-level family also in `PERIOD_ROW_KINDS` / `REVIEWED_STEP_LEVEL` ([Realization rolls](#realization-rolls)), and list it in the `model/core/_build.py` module docstring. |
| Add a new input parameter | `_param_shapes/_table.py` `PARAM_ALLOWED_SHAPES` | Add the parameter's entry, then populate it in the `_direct/` submodule of its topic (trivial DB read) or a new module in `preprocess/params/` (computed). Add the field to `FlexData` and to the relevant feature's required-field tuple in `model/core/`. Register it in `PARAMETER_TYPES` (the docs build and the assistant read it; `test_parameter_registry_covers_schema`); a time series also needs its `TIME_AGGREGATION` kind (architecture.md [Solve-step aggregation](architecture.md#solve-step-aggregation-new_stepduration-of-a-solve)). A parameter that takes several shapes needs a constant-vs-equivalent-map test (CONTRIBUTING.md "Shape-equivalence tests"). |
| Add a new pre-solve set / index | `_per_solve_sets.py` if it's per-active-solve; a new module in `preprocess/emit/` otherwise | Wire the new function into `_apply_db_overrides` in `flex_data/_db_overrides.py`. A frame that links two steps goes in `STEP_RELATIONS`. |
| Add a new optional feature | A new module next to `_reserve.py` / `_group_slack.py` | Give it `add_variables(b)` (variables with `VAR.` headers, set on `b`), `add_constraints(b)` and `objective_terms(b) -> Expr \| None`, each with an early-return guard on the feature's flag. Add the flag (and any variable fields) to `_Build`; set the flag in `_prepare`, with a `MY_FEATURE = (...)` required-field tuple and a `_check(d, MY_FEATURE, "my_feature")` call if it needs one. Call `add_variables` from `_declare_variables` and put `add_constraints` / `objective_terms` in the `build_flextool` table of contents. Register every new variable and constraint in autoscale `VARIABLE_FAMILIES` / `CONSTRAINT_FAMILIES`, add them to the `model/core/` module docstring, and check the LP with `tools/lp_snapshot.py`. |
| Trace a numerical issue | `solve_data/autoscale_<solve>.yaml` | The Layer 1 ranges + Layer 2/3 plans show which families are wide and which scalers fired. [scaling.md](scaling.md), architecture.md [Numerical scaling](architecture.md#numerical-scaling). |
| Trace a feasibility issue | `vq_*` outputs in `output_parquet/` | Slack activity localises the infeasibility to a row family. [slack_convention.md](slack_convention.md). |
| Add a new decomposition mode | `_benders/` (+ `_region_filter/`) for spatial, `_warm.py` + `_orchestration/_cascade.py` `_drive_cascade` for temporal | Each carries the FlexTool-side glue around a `polar_high` driver. Read [decomposition.md](decomposition.md) first. |
| Trace a wrong-period bug in rolling horizon | `_apply_db_overrides` in `flex_data/_db_overrides.py` | The handoff translation site. Cross-check against the `SolveHandoff` fields populated by `build_handoff_from_solution`, the end states of `flex_data/_realized_end.realized_end` and what `RealizedTimeline.state_at` (`solve/_realized_timeline.py`) carries. |
| Trace a warm-LP divergence | `_warm._reuse_blocker`, `_orchestration/_lp_solver.py` `solver_key` | A reuse requires every `FlexData` field and the solver configuration to be identical; the INFO line "warm reuse fell back to COLD REBUILD" names the blocker. A warm/cold divergence on a reused sub-solve means something that shapes the LP lives outside `FlexData` and the solver key: add it to the comparison. |
| Add a new variable / dual to the parquet output | `flextool/process_outputs/read_highs_solution/_specs.py` `VARIABLE_SPECS` | Append one `VariableSpec` (architecture.md [Solution extraction](architecture.md#solution-extraction)). |

## Conventions worth knowing

- **Lazy at the rim, eager at the boundary.** Internal frames are
  `pl.LazyFrame`; helpers `.collect()` once at the function boundary.
  This is the pattern documented in `params/_derived/__init__.py`
  and `_per_solve_sets.py`.
- **None-skip is canonical.** A field at `None` means "feature not
  active" and is the recommended way to opt out. Empty frames mean
  "active but no rows". Helpers should never silently coerce `None`
  into an empty frame.
- **Provider is authoritative; CSVs are debug-only**
  ([FlexDataProvider](#flexdataprovider-and-override-translator)).
- **One funnel per source.** All Provider reads inside emitter
  modules go through `_provider_io._provider_key` /
  `_provider_lookup_positional`. All parameters of the input go through
  `SpineDbReader.parameter()`. Adding a new reader site is a smell;
  route through the existing funnel. Readers fetch only what the model
  instance uses.
- **Fail loud on schema surprises.** Prefer `FlexToolConfigError` /
  `ValueError` / `NotImplementedError` over silent fallbacks: the engine
  walks back to the input the moment a shape doesn't match.
- **LP determinism.** `flextool/engine/__init__.py::_install_polar_high_determinism`
  makes `add_var` / `add_cstr` sort their domains before assigning column /
  row ids; a script that builds an LP with `polar_high` directly must call
  it first. Axis vocabularies are lexically sorted; never let an order come
  from a Python `set` (it changes with `PYTHONHASHSEED`, and with it the
  simplex path and the alternate optimum). Check a suspected flake in
  separate processes.
