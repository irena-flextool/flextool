# Main entities to define a power/energy system

Elemental entities (one dimensional):

- [`node`](nodes.md): maintain a balance between generation, consumption, transfers and storage state changes
- [`storage`](storages.md): stores energy on a balance node (`storage__node`); with *node_is_the_storage* the node holds the storage state
- [`unit`](units.md): power plants or other conversion devices that take one or more inputs and turn them into one or more outputs
- [`connection`](connections.md): transmission lines or other transfer connections between nodes
- [`commodity`](commodities.md): fuels or other commodities that are either purchased or sold at a price outside of the model scope
- [`profile`](units.md#units-constrained-by-profiles): timeseries that can be used to constraint the behaviour of units, connections or storages
- [`reserve`](reserves.md): reserve categories to withhold capacity to cope with issues outside of model scope

Entities with two or more dimensions:

- `unit__inputNode` and `unit__outputNode`: defines the inputs, outputs and their properties for the conversion units
- `connection__node__node`: defines which nodes a connection will connect
- `unit__node__profile` and `connection__profile`: defines a profile limit (upper, lower or fixed) for an energy flow
- `storage__node`: links a storage to its balance node (see [Storages](storages.md))
- `storage__profile`: defines a profile limit (upper, lower, or fixed) for the state of a storage
- `group__storage`: puts a storage in a group's investment, retirement and cumulative capacity limits
- `commodity__node`: defines if a node is a source or sink for a commodity
- `reserve__upDown__unit__node`, `reserve__upDown__connection__node` and `reserve__upDown__storage`: reserve capacity from a source to the target node (a storage's node is its `storage__node`)

See the other pages of this section for more detailed explanations.

Names: a one-dimensional entity's name must not hold a comma or start or end with a single quote (`'`): the
variables and constraints of the model are named after them, and such a name would make those names ambiguous.  A `solve` name is
also part of the names of the files of its runs, so it must not hold `/`, `\`, `< > : " | ? *` or a control
character, end with a dot or a space, or be a device name of Windows (`CON`, `NUL`, `COM1`, ...), and it must not end
with `_roll_<number>`, the names FlexTool gives the rolls of a rolling solve.  Period and time step names are
indices too, so the same comma and quote rules hold for them; a period name is also the end of the name of a nested
solve that runs one period of its parent (`<solve>_<period>`), so it must not hold `/`, `\`, `< > : " | ? *` or a
control character, nor end with `_roll_<number>`.  A time step name may hold a colon (`2030-01-01T00:00`).  A
`unit` and a `connection` cannot share a name (both are processes of the model), and neither can have the name of a
`node` (the model keeps the capacities of units, connections and nodes under their names).  Only entities that are active
in the scenario count.  A `storage` may have the name of a node, unit or connection, such as the node it is on.  A run
with a name that breaks these rules stops when it reads its input, naming every one.

![Simple example grid](../img/tutorial/simple_grid.png)


## How to define the temporal properties of the model

### Timesteps and periods

FlexTool has two different kinds of time varying parameters. The first one represents a regular timeline based on timesteps. The duration of each timestep can be defined by the user. There can be multiple timelines in the database - the user needs to define which timeline to use (and what parts of the timeline should be used, as will be explained later). The timestep names in the timeline are defined by the user - they can be abstract like 't0001' or follow a datetime format of choice. The order of the timestep_duration map is the order of time, so the names need not sort in that order as text ('t1', 't2', ..., 't10' works as well as 't0001', 't0002', ...); the same holds for period names, whose order is the order a solve lists them in (see [The order of the periods](#the-order-of-the-periods)). However, the timestep names between different timelines must remain unique (usually there should be only one timeline in a database and therefore no issues).

The second time varying dimension is `period`, which is typically used to depict assumptions about the future. One model can include multiple `solves` that the model will solve in sequence (to allow multi-stage modelling). Each solve can include multiple `periods` (so that the user can change parameter values for different parts of the future).

A parameter of particular type can be either constant/time-varying or constant/period-based. For example `inflow` is either a constant or time-varying, but it cannot be period-based (a period-keyed `inflow` is rejected; use `annual_flow` for demand that varies by period).

The time steps of a time series must be time steps of a timeline (the names are case sensitive). A time series may be longer than what the model uses (a full year with a timeset that picks two weeks is fine), but a key that is not a step of any timeline in the database is an error, also a stray word such as `time` or `period`: the message names the entity, the parameter, the alternative and the first such keys. A time series with none of its steps on a timeline of the scenario is an error too (for example the stamps of another year). The branch names of a stochastic time series and the periods of a period+time map are not time steps and are not checked; neither is a map keyed by the periods of another scenario (that entity gets no value in this scenario). Date-time stamps are compared as dates, so `2050-01-01 00:00` matches the step `2050-01-01T00:00:00`. Steps of a timeline of another scenario (its `timestep_duration` is in an alternative this scenario does not include) are neither used nor reported, for example hourly data when this scenario has a 3-hour timeline.

The keys of a period map must be periods named somewhere in the database: in the `period_timeset`, the period lists or `years_represented` of some solve (of any scenario), the first level of `stochastic_branches`, a stochastic branch period (the period, an underscore and the branch name, such as `p2035_high`), or `model.periods_available`. A key that is none of these (a typing mistake such as `y2020` for `p2020`, or `2020`) stops the run with an error that names the entity, the parameter, the key and the closest period. When the data covers more years than the solves use (a 2020-2050 trajectory for a model that solves 2030), list the extra periods in `model.periods_available`.

Each parameter takes the value types its description lists (a constant, a map with a given number of index levels, an array). Spine Toolbox does not enforce that list, so FlexTool checks every value before the run: a value of another type (an array where a time map is expected, a map for a parameter that takes only a constant, a map whose branches have different numbers of index levels, a map that holds an array) stops the run with an error that names the entity, the parameter, the alternative and the types the parameter takes.

A time-varying value can also be stored as a Spine Toolbox *time series* (fixed or variable resolution, also inside a map such as a stochastic branch). FlexTool reads it as the time map of its time stamps, each written as `2050-01-01T00:00:00`, so its stamps must be the time steps of a timeline named by date and time in that form; on a timeline with steps such as `t0001` none of its keys is a time step and the run stops, saying the value is a time series. A time series that repeats or ignores the year has no single time stamp per value and is refused.

**Recommendation — name the Map index for parameters that accept both `period` and `time`.** A few parameters accept *either* a period map or a time series (for example the flowGroup `min_instant_flow` / `max_instant_flow` limits, which accept "Constant, period, time or period+time"). Period and time Maps look structurally identical in Spine Toolbox — both are 1-dimensional Maps — so FlexTool tells them apart from the Map's `index_name`. Set it explicitly to **`period`** or **`time`** when authoring such a Map. A one-level Map whose name contradicts its keys (named `period` with time steps for keys, or `time` with periods) stops the run with a message. If you leave the default (Spine stores it as `x`), FlexTool reads the axis from the Map's index *values*: a map with a timestep of a timeline among its keys is over time, any other over periods. It then reads the map as if you had named it `time` or `period`. Each entity's map is judged by its own keys, whatever maps the other entities have, and in the same way in every solve and roll. So a map whose keys are periods of another solve only gives that entity no value in this solve (the parameter's own default applies), and a limit such as `max_instant_flow` that lacks a period of the solve stops the run, as with a named map. A map whose keys are periods of no solve in the database and no timesteps stops the run: keys that look like timesteps (`t0099`, `T0001`, a date-time stamp) with the time-series error, other keys (`p2050`) with the period-key error. Keys that match *both* a period and a timestep name are an error, whatever maps the other entities have. Setting `index_name` removes the guesswork. (Parameters that accept only one of the two — e.g. `inflow` is time-only — are never ambiguous and need no `index_name`.)

### Timesets

Timesets pick one or more sections from the `timeline` to form a `timeset`. Each timeset defines a start and a duration. The aim of timesets is to allow the modeller to create models with representative periods often used in the investment planning.

![Time structure](../img/tutorial/time_structure.png)

### Definitions

- `model`: model defines the sequence of solves to be performed (e.g. first an investment solve and then a dispatch solve)

  - *solves*: sequence of solves in the model represented with an array of solve names.
  - *social_discount_rate*: [e.g. 0.03 for 3%] The model's time discount rate: a cost or income is weighed by 1 / (1 + social_discount_rate)^t, t the years from the start of the run to the moment it falls. In the same terms as the cost inputs. 0 (default): no time preference (with real inputs, inflation is already in the prices). With nominal inputs, use (1 + inflation) × (1 + social rate) − 1. Not the per-entity `discount_rate` (the investor's WACC).
  - *discount_offset_investment*: [years] Where in each year the yearly investment payments and the yearly salvage credits fall, between 0 (default, the start of the year; the first payment on the day the capacity comes online) and 1 (the end). The annual payment is sized for that moment, so the payments are worth `invest_cost` at the `discount_rate` whatever the offset; the offset moves what `social_discount_rate` weighs.
  - *discount_offset_operations*: [years] Where in each year operating and fixed costs are weighed by `social_discount_rate`, between 0 (the start of the year) and 1 (the end): 0.5 (default) the middle of the year, standing for costs spread over the year.
  - *periods_available*: (Optional) Array of periods available for the model. Use this for periods that are in the data, but are not in period_timeset.
  - *max_flow_for_unconstrained_variables*: [MW] Upper bound for capacities and flows that have no other limit: how much capacity an entity with `invest_method` `invest_no_limit` or `invest_retire_no_limit` (or `cumulative_limits` with `cumulative_max_capacity` `inf`) can add on top of its `existing` capacity, and the flow on a unit's input or output whose `conversion_flow_coeff` is 0. The value is used as given; with several model entities the largest value is used. Keep it large enough not to limit the real solution and small enough to avoid numerical problems (see [dev/scaling.md](../dev/scaling.md)). Default 1,000,000.
  - *start_year*: (extension *complex investments and retirements*) [year] Calendar year in which the first period of the model's first solve starts. `build_year` uses it: the age of existing capacity is `start_year` minus `build_year`.
  - *small_number_threshold*: [unit of each coefficient] Constraint coefficients and right-hand-side terms whose absolute value is below this are treated as 0 when the optimisation problem is built, which narrows its numerical range. Default 0.0001; with several model entities the largest value is used.
  - *debug*: Instruction set for performing model debugging and testing.
  - *version*: Database schema version. Written by the migration chain — do not edit manually.
  
- `solve`: each solve is built from an array of periods (e.g. one period for 2025 and another for 2030). Periods use timesets to connect with a timeline. Parameters are split into two parameter-group tags in the master template — `solve_basics` (knobs a typical user touches) and `solve_advanced` (rolling/nested/stochastic structures, solver options, cross-solve handoff). The split is purely cosmetic in the Spine DB editor; behaviour is identical.

  - *period_timeset*: map of periods with associated timesets that will be included in the solve. Index: period name, value: timeset name. The order of the periods in the map counts only where the period arrays do not tell it, see [The order of the periods](#the-order-of-the-periods).
  - *new_stepduration*: [hours] Creates a new `timeline` for this `solve`, with time steps of this length. See also the group-level `new_stepduration` for flex-temporal decomposition.

    **How the data is combined.** Each time series gets one value per new time step, combined over the time steps of the timeline that form it by a rule that depends on what the value is:

    - *Summed*: `inflow` and `energy_margin_adder` (energy per time step). A constant counts once per time step it combines.
    - *Averaged, weighted by the durations of the time steps*: commodity `price`, `co2_price`, `other_operational_cost`, `availability` of units, connections and storages, `min_load`, `penalty_up` / `penalty_down`, `reservation`, `self_discharge_loss`, `inertia_limit`, `non_synchronous_limit`, `max_instant_flow` / `min_instant_flow` (the limit applies to the step-average flow), `timeset_weights` and `profile`. `self_discharge_loss` compounds per hour, so its mean is a close approximation (0.01 and 0.03 give 0.02; the exact rate would be 0.019951).
    - *Harmonic mean*: `efficiency` and `efficiency_at_min_load` take the mean of 1/efficiency (the fuel per output), so the fuel use of a flow that is constant over the step is exact: 0.4 and 0.5 give 1/efficiency 2.25, not 1/0.45. With a `min_load` that varies within a new time step, the `min_load_efficiency` curve of that step is an approximation (a warning names the units).
    - *Last*: `storage_state_reference_value` takes the value of the new time step's last time step (the state at its end).

    Stochastic (branch) time series are combined the same way, each branch on its own. A time series with values for only some time steps of a new time step uses the time steps it has (a warning names the parameter); the default value of the other time steps is not part of it (but a time step without a `timeset_weights` value weighs 0). A new time step whose values are all equal keeps that value exactly, so a constant and an equivalent time map give the same model.

    Values of time steps that are not on the original timeline are not part of a new time step (a warning names them, see [Timesteps and periods](#timesteps-and-periods)).

    **How the steps are formed.** Steps are aggregated from the start of each `timeset_duration` block. A block that is not a multiple of the step ends with a shorter step. A gap between blocks stays a gap. When several timesets share the timeline, each period keeps its own time steps.

    **Rules and errors.** The `new_stepduration` must be a whole multiple of the timeline's time steps. On a timeline with time steps of different lengths, every new time step must end where a time step of the timeline ends. FlexTool stops with an error otherwise. All timesets used by the solve must resolve to the same underlying timeline. A timeset used by this solve cannot be used by a solve without `new_stepduration` or with a different one.

  - *realized_periods*: these are the periods the model will 'realize' - i.e., what periods will be reported in the results from this solve. List them in the order of time, as in the other period arrays: see [The order of the periods](#the-order-of-the-periods). A solve that also holds time that an earlier solve has realized plans it again, see [Time that an earlier solve has already realized](../how_to/solve_sequences.md#time-that-an-earlier-solve-has-already-realized)
  - *realized_invest_periods* Array of the periods that will realize the investment decisions. If this is not defined when the invest_periods exist, the realized_periods that are also invest_periods are used to realize the invests as well. Every realized investment period must be one of the solve's invest_periods: FlexTool stops with an error naming the solve and the periods otherwise (also for a solve that has realized_invest_periods but no invest_periods). When invest_periods is a 2D map, realized_invest_periods must be a 2D map with the same solve names.
  - *invest_periods*: array of periods in which investments can be decided in this solve (applies only to entities that can be invested in). With a construction lead time, the capacity comes online later.
  - *invest_periods*, *realized_invest_periods*, *realized_periods* and *plans_to_lower_solve_periods* can also be a 2D map that splits the solve into one solve per row: the first column names the solve (it becomes `<solve>_<name>`), the second lists its periods. Each of these split solves has every other parameter of the solve (`stochastic_branches`, `new_stepduration`, `dispatch_realization_method`, the solver settings, ...), the timesets of its own periods, and of a 1D period list only its own periods; `years_represented` gives the years of its own periods, and like every solve it discounts from the start of the run. See [How to use Nested Rolling window solves](../how_to/solve_sequences.md#how-to-use-nested-rolling-window-solves-investments-and-long-term-storage). Only a solve in `model.solves` can be split, a split solve's name must not be the name of another solve, and each period can be realized by one split solve only; FlexTool stops with an error otherwise. `period_timeset` cannot be a 2D map.
  - *years_represented*: Map to indicate how many years the period represents before the next period in the solve. Used for discounting: every solve discounts from the start of the run (the first period of the model's first solve), with the years of the earlier solves' periods before its own. Can be below one (multiple periods in one year). Index: period (or no index name), value: years. An index with another name is an error. The years are counted in the order of the solve's periods, see [The order of the periods](#the-order-of-the-periods).
  - *solver*: choice of a solver. HiGHS is the default and only fully supported backend (called via the `highspy` Python bindings). Gurobi, CPLEX, Xpress and COPT can be used by licensed users, with their own options in `solver_arguments`; see [Solvers](../solvers/index.md).
  - *solver_arguments*: Map of solver option name → value, forwarded verbatim to the active solver. This is where the former `highs_*` shortcuts now live. For HiGHS, set `solver` to choose the method ('simplex' or 'ipm' which is interior point method; use 'choose' for MIP models, since 'simplex' and 'ipm' will not work), `parallel` ('on' or 'off') to control parallelisation of single solves (it can be better to turn it off when executing multiple scenarios in parallel), and `presolve` ('on' or 'off') to toggle presolve (which can have a large impact on solution time when solves are large). These only affect speed, not results.
  - *solve_mode*: a single solve or a set of rolling optimisation windows solved in a sequence; with the extension *complex solves* also `market_design` (see market stages below)
  - *representative_period_storage_window*: (extension *complex solves*) [hours] Optional. With representative periods, the window over which a `*_blended_weights` storage's representative blocks are bounded (see [Storages](storages.md#storage-state-methods), how a blended storage stays within its capacity): empty takes each block whole; a value cuts each block into consecutive windows of this duration from its start (the last one may be shorter), lined up across the blocks of a blend by position. Shorter windows bound blends more exactly at the cost of a larger model. A value that is not a positive number stops the run; a base period that blends blocks of different lengths makes the solve take whole blocks (warning W-0595).
  - *scaling*: choice. Numerical scaling of the solve. `full` (default): FlexTool rescales variables, constraints and costs and sets the solver's scaling. `basic`: no per-quantity rescaling. `solver_only`: only the solver's own scaling. `off`: no scaling at all. Try `basic` or `solver_only` if a solve fails numerically. The run option `--scaling` (`FLEXTOOL_SCALING`) overrides it for every solve; see [dev/scaling.md](../dev/scaling.md).
  - *decomposition*, *benders_max_iter*, *benders_tolerance*, *benders_in_out_weight*: (extension *complex solves*) spatial Benders decomposition of the solve, see [Groups](groups.md#decomposition-spatial-benders).
  - Rolling window parameters:

    - *rolling_solve_jump*: Hours, (Required if rolling_window solve). Interval between the start points of the rolls. Also the output interval. This should be smaller than the horizon
    - *rolling_solve_horizon*: Hours, (Required if rolling_window solve). The length of the horizon of the roll. How long into the future the roll sees. For an individual roll, horizon is the solve length and jump is the output length.
    - *rolling_duration*: Hours, (Optional). Duration of rolling, if not stated, assumed to be the whole timeline of the solve. It must be above 0 (a 0 stops the run with an input error). If it is shorter than the solve, the yearly results are too small, because they still count the whole time of the solve (6 of 8 hours rolled: three quarters). It also ends the solves that this one contains; a solve contained in a rolling solve does not use its own

  - Nested solve sequence parameters:

    - *contains_solves*: Array of solves that are run with after this solve using the realized data of this solve. Read 'How to use Nested Rolling window solves (investments and long term storage)'
    - *plans_to_lower_solve_periods*: Array of periods for which this solve hands its plans to the solves it contains (the planned storage levels; called `fix_storage_periods` before FlexTool 4.8.0). The same periods also hand the planned CO2 of the groups with `co2_max_nested_method` *cap_from_upper_level* (see [Groups](groups.md)). In a stochastic solve its steps in these periods are shared by all forecasts. The storage handoff carries any subset of three metrics — `fix_storage_quantity`, `fix_storage_price`, `fix_storage_usage` — selected per storage by the storage parameter `storage_nested_method`.
  
  - Stochastic parameters (extension *stochastics*, see [Database extensions](../terminal_workflow.md#database-extensions)):

    - *stochastic_branches*: 4D-map defining the solve's **forecast branches** — the probability-weighted possible futures. Index columns: *period*, *branch*, *analysis_time* (the branch's start timestep), *realized* (yes/no), and the value is the branch's **probability weight**. The weights are normalized to sum to one across the forecast branches at each start time. The *realized* flag is an **optional designation** (at most one branch per start time) marking which branch's data are treated as the actuals for the committed / realized-dispatch results; a realized-flagged branch is **not** a weighted member of the forecast fan. A period-indexed value (a map keyed by period, e.g. efficiency, startup cost, commodity price, availability, variable cost or a per-period limit) also applies to that period's forecast branches; a value authored for a branch period itself takes precedence. A branch may have the name of another period, but FlexTool warns: the two are easy to confuse in the results; a branch named like the period where it fans out is an error (rename the branch). See 'How to use stochastics' for more information.
    - *dispatch_realization_method*: how a solve with *stochastic_branches* is solved. `deterministic` (default): the forecasts are ignored and the solve uses only the data of the `realized: yes` branch, with a warning (an error without that branch). `within_solve`: the forecasts are solved together; a rolling solve realizes each jump with the `realized: yes` branch and looks ahead with the forecasts made at the end of the jump, and a single solve with a `realized: yes` branch gets a realization dispatch, which keeps the solve's investments and decides the operation again. Without *stochastic_branches*, `deterministic` and `within_solve` give the same model. An investment solve (not rolling, with *invest_periods* or *realized_invest_periods*) does not read it, `deterministic` included: its forecasts are solved (*invest_solve_branching_method*). To commit units against the forecasts and dispatch the realized data with that commitment, use a market design (below): a stochastic stage that fixes the units online of a group and a realization stage. (Before FlexTool 4.8.0 this was the method `separate_dispatch`; the database upgrade makes such a solve a market design, see 'How to use stochastics'.) See 'How to use stochastics'.
    - *invest_solve_branching_method*: choice, investment solves only (a solve that is not rolling and has *invest_periods* or *realized_invest_periods*, with *stochastic_branches*): which investments all the forecast branches share. The reveal period is the first period (in the solve's period order) with a forecast row in *stochastic_branches*. `operations_only` (default): the investments of every period are one plan for all the forecasts. `investments_after_reveal_period`: the investments up to and including the reveal period are shared; each forecast invests on its own in the later periods. `investments_at_reveal_period`: the investments before the reveal period are shared; each forecast invests on its own from the reveal period on (with the reveal at the solve's first period nothing is shared, a wait-and-see run whose per-forecast results are only in the `model.output_horizon` dump; warning W-0639). In every case each forecast operates on its own from the reveal period on. A period whose investments are per forecast cannot be in *realized_periods* or *realized_invest_periods* (an error). Set on a rolling solve, on a solve without investments or without *stochastic_branches*, it is an error. See 'How to use stochastics', Stochastic investment.
  
  - Market stage parameters (extension *complex solves*). A market design runs its stages on one clock: the time steps of the design solve's own *period_timeset*, counted in hours from its first step (a gap between periods is not counted). Each stage rolls on its own: it decides at *decision_offset*, *decision_offset* + jump, … and each roll looks *rolling_solve_horizon* hours ahead of its decision. The rolls of all stages run in the order of their decision times; stages that decide at the same time run in the order of *market_stages*. Every roll starts from the realized state (storage levels, units online, ramps, minimum up and down times as the realization left them), never from a stage's own earlier plan. The results are the realization's (the last stage); the other stages write what they fixed and their prices, and the realization its deviation from the fixes, to the market stage tables (see [Market stages](../results.md#market-stages) in the results). After each roll of a stage other than the realization, what its *fixes* select holds for its fixing window (from the decision plus *lead_time* for *fixing_duration* hours) in every later roll of any stage, as an equality: `online` the units online of the units and connections of the group (by `group__unit` and `group__connection`), `flow` their flows into a node (a unit's outputs, a connection's flows; a unit without an output: its inputs), so a storage follows from its fixed charge and discharge. A stage with other step lengths takes the duration-weighted mean of the fixes over each of its steps (a unit with integer start-ups the nearest whole count); a step only partly inside a fixing window is not fixed. Where a later stage's own data allow less than a fix (a lower *availability* or profile, an outage that leaves fewer units able to run at *min_load*, a fix averaged onto a step of another length), the fix is lowered to what that stage allows, keeping its sign: a flow to the capacity times availability or the profile limit, the units online to the units available, and where a unit's fixed flow is below the *min_load* of its fixed units online, the units online to those the flow keeps running and the flow to what they produce. A flow fix below a `lower_limit` or `fixed` profile is released (the stage decides it). A *no_losses_no_variable_cost* connection has one signed flow, negative from its second node to its first: there a negative `lower_limit` lowers a fix that goes beyond it, and a fix above a negative `upper_limit` is released. A lowered fix stays lowered for the later stages, and the run log lists each one (note W-0599). Ramp limits and minimum up and down times between two fixed time steps are not enforced (the fixing stage respected them; a lowered fix may not); they apply where a fixed time step meets a free one. A stage starts from the realized storage levels, so the level of a storage whose flows are fixed is followed forward: a fixed discharge that would take it below its minimum (a charge above its maximum) is lowered to what the level allows; where the storage also has flows the stage decides freely, or several fixed flows could be lowered, the flow and online fixes of the storage's units and connections are released for the rest of their fixing window (note W-0599). A fix that a stage still cannot hold (because of a user constraint, a flow group limit, a connection capacity shared with other flows or a storage's end level) is moved towards zero as far as needed (not below the minimum load of fixed units online), and the difference costs the `penalty_up` of the node the flow feeds (`penalty_down` of the node a unit without an output takes from); the run log lists each such fix (note W-0700). `reserve` (extension *reserves*) fixes the reserve each unit or connection of the group holds (per reserve, direction and node); a later stage holds the award whatever its own requirement (more than it needs is still held, a higher requirement is met by the other providers or left short), lowered to what the unit can hold there (`max_share` of its capacity times `availability`, note W-0599); an award the stage still cannot hold (because of the flow or units online it also holds, a ramp limit, a storage's energy) is lowered as far as needed at the reserve's `penalty_reserve` (note W-0701). A ramp limit between two fixed time steps still limits the reserve held on that flow, by the whole ramp room. The realization releases a reserve whose `realization_release_method` is `release` (see [Reserves](reserves.md)). A stage roll that no realization roll could use is not solved (one whose delivery would start after the end of the design's time steps, or that would come after the last realization roll). A stage needs its own *period_timeset* (time steps of the design solve; a stage with its own *new_stepduration* needs a timeset of its own on the same timeline, as any solve does) and no *rolling_duration* (the design solve's *rolling_duration* ends the clock, as it ends the rolls of a rolling solve), its decision times must be starts of its time steps, and the realization needs its *realized_periods*; a market design runs from `model.solves` (not contained in another solve; inside an investment solve the error names both solves: an investment solve decides only investments, so the market design goes after it in `model.solves`) and its stages have no `decomposition` `benders` in this version. A stage may be stochastic (*stochastic_branches* and *dispatch_realization_method* `within_solve`; without a method it reads only its `realized: yes` branch, as any solve). Each roll of a stochastic stage other than the realization solves the forecasts made at its decision time, and what its *fixes* select is the same in all of them from the decision to the end of its jump or of its fixing window, whichever is later; only that is tied across the forecasts (storage use, and what the stage does not fix, may differ), and it is what the later stages hold. Not tied are a flow with a `lower_limit` or `fixed` profile (a later stage releases such a fix below its own profile; on a *no_losses_no_variable_cost* connection a `lower_limit` above 0 or an `upper_limit` below 0 at some step, since the other limits only cap its signed flow) and a time step an earlier fix already holds (the fix holds it in every forecast, each lowered to that forecast's data; the earlier fix stays for the later stages). A stochastic realization stage realizes each jump with the `realized: yes` branch and looks ahead with the forecasts made at the end of the jump, as a rolling `within_solve` solve does (also with delayed units); the fixes of the earlier stages hold in each of its forecasts:

    - *market_stages*: Array of the stage solves of a `market_design` solve, in the order they run at one clock time; the last stage is the realization. A stage is a `rolling_window` solve (or one without `solve_mode`) that is not in `model.solves`, contains no solves, decides no investments and runs on no representative periods; its `rolling_solve_jump` is its decision interval and its `rolling_solve_horizon` its look-ahead from the decision time. A stage with `solve_mode` `single_solve` decides once, at the first start of its time steps at or after its *decision_offset*, with one roll over the rest of the design's time steps (its `rolling_solve_jump` and `rolling_solve_horizon` are not read): as in a single solve, its *realized_periods* are what it decides for good (its ties over the forecasts, and its fixes unless it has a *fixing_duration*, end with the last of them; without them, at the end) and the periods after them its look-ahead; it is left out of the nesting rule below.
    - *decision_offset*: Hours from the first step of the market design to the stage's first decision (no value: 0). An offset of 12 is 12:00 only if the timeline starts at midnight.
    - *lead_time*: Hours from a decision of the stage to the start of the delivery it fixes (no value: 0). The realization has none.
    - *fixing_duration*: Hours the fixes of the stage hold from the delivery start (no value: the `rolling_solve_jump`); at least the jump, so that the fixes leave no gap. The horizon must cover the lead time plus the fixing duration.
    - *fixes*: Map decision type (`online`, `reserve` with the extension *reserves*, `flow`) → group name or `all`: what the stage fixes for the later stages. No value means every decision type for `all`; an empty map fixes nothing. The realization fixes everything (no value, or every decision type `all`), and a group named `all` is refused. The decision intervals of the stages must nest: a slower stage's jump is a whole multiple of every faster stage's jump.

  - Detail reduction parameters (extension *complex solves*; see [Leaving out detail in a solve](#leaving-out-detail-in-a-solve)):

    - *reduce_unit_detail_method*: choice. Detail of units and connections this solve leaves out: integer units online, ramps, min limits or the online variables. Default `none`.
    - *reduce_system_detail_method*: choice. System detail this solve leaves out: reserves, inertia limits or non-synchronous limits. Default `none`.
    - *reduce_network_detail_method*: (extension *transfer physics*) choice. Network detail this solve leaves out: capacity in whole units, N-1 security or the DC power flow, in any combination. Default `none`.

  - N-1 security (extension *transfer physics*):

    - *n_1_solve_method*: choice. How a solve with [N-1 security](groups.md#n-1-security) finds the outages that matter: *all_constraints* solves once with every outage, *violated_constraints* solves several times, each time with the outages that the last solution did not survive, and *automatic* (default) takes the first for small problems and the second for large ones (more than 100 000 rows in the solve or roll). The cost is the same. A realization solve is solved as its parent is.

  - For commercial solvers:

    - *solver_precommand* is not used: FlexTool never runs commands stored in a database (FlexTool 3 ran it in front of CPLEX). It is kept only so that older databases still read, and a value gives a warning; to hold a floating licence, use the solver's own licence server setup.
    - *solver_arguments* Map of the solver's own parameters (name → value), see [Solvers](../solvers/index.md). From the database, a parameter that names a file or folder takes only a plain file name (written in the solve's work folder), and Gurobi server, cloud and licence parameters are refused; set those in the solver option file instead.

- `timeset`: timesets are sets of time with a start (from timeline) and a duration (number of time steps)

  - *timeset_duration* a map with index *timestep_name* that starts the timeset and value that defines the duration of the timeset (how many timesteps). A block must start at a time step of the timeset's timeline; otherwise the run stops with an error that names the timeset and the block. A block length that is not a whole number gets a warning (the whole part is used). A block longer than the rest of the timeline is cut at the end of the timeline, with a warning that says how many time steps are not used (for a timeset with `representative_period_weights` this is an error: a representative period cannot be cut). Only the timesets that the solves of the model use are checked. The blocks set which time steps are in the solve and so its `hours_in_solve`; how much each step counts is set separately by `timeset_weights`. Blocks that touch (one starts right after the previous one ends) are treated as one block by the *bind_intraperiod_blocks* storage method; leave a gap of at least one time step between blocks that should stay apart. The stochastic forecast branches of a period use the period's timeset, its representative periods included (every branch has the same selection and weights).
  - *timeline* The name of the timeline that the timeset uses. (String)
  - *representative_period_weights*: (extension *complex solves*) [-] How much each representative period stands in for each base period: a two-level map, base period start time step → representative period start time step → weight. The representative-periods tool ([Solve sequences](../how_to/solve_sequences.md)) creates it. It enables the `*_blended_weights` storage binding methods; without it those methods fall back to their non-representative variants (see [Storages](storages.md)). It cannot be set together with `timeset_weights` on the same timeset (error). The stochastic forecast branches of a period use the representative periods of their period.
  - *timeset_weights*: Optional per-timestep weight map (index: timestep name, `index_name` *time* or left empty; value: float) applied to cost and slack terms in the objective. Use for non-RP models where timesteps represent unequal fractions of the year — e.g. a coarse OSeMOSYS-style timeslice structure where wet-season steps cover more year-hours than dry-season ones. Weights are normalized per period to sum to 1 and then scaled by the number of active timesteps, so uniform input reproduces weight = 1 per step (the default). With `new_stepduration` this is done over the original time steps, and a new time step has the mean weight of its own. The period is that of the complete solve: in a rolling solve every roll uses the same weights as a single solve would, also for its share of an annual limit (`co2_max_annual`, a price ladder, a *period_total* constraint). Where several solves realize parts of one period, see [Solves that share a period](../how_to/solve_sequences.md#solves-that-share-a-period). Must not be combined with `representative_period_weights` on the same timeset — the runner errors out if both are set. The stochastic forecast branches of a period use the weights of the period's timeset. Any other shape (a scalar, a map indexed by *period*) is an error.


- `timeline`: continuous timeline with a user-defined duration for each timestep. Timelines are used by time series data. A time series with a key that is not a step of any timeline is an error.

  - *timestep_duration*: a map with *timestep_name* as an index and *duration* as a value (hours, above 0). Only the timelines a solve uses (through the timesets of its `period_timeset`, or the timeset a solve without `period_timeset` takes by default) need durations; a spare timeline without them is ignored.

### Leaving out detail in a solve

Three `solve` parameters make one solve faster by leaving out detail: `reduce_unit_detail_method` for units and
connections, `reduce_system_detail_method` for the system (both need the database extension *complex solves*,
`complex_solves`; the *reserves* and *non_synchronous* values leave out nothing in a database without the extension
*reserves*) and `reduce_network_detail_method` for the network (database extension *transfer physics*,
`transfer_physics`). The typical use is an investment solve that leaves out
unit commitment and reserves, followed by a dispatch solve with all the detail (see
[LP investment and a detailed dispatch check](../how_to/solve_sequences.md#how-to-make-an-lp-investment-and-a-detailed-dispatch-check)).

**Only reduces.** All three default to `none`, which keeps everything: the solve is then the same as without the
parameters. A level only leaves out or relaxes detail that the data gives. It never adds any, and an entity without
the feature is untouched. A level that finds nothing to leave out says so in the run log.

**`reduce_unit_detail_method`.** Each value leaves out the parts marked:

| value | integer online, `exclusive_mip` | ramps | min limits | online variables |
|---|---|---|---|---|
| `none` (default) | | | | |
| `integers` | continuous | | | those without a use left out |
| `integers_ramps` | continuous | left out | | those without a use left out |
| `integers_min_limits` | continuous | | left out | those without a use left out |
| `integers_ramps_min_limits` | continuous | left out | left out | those without a use left out |
| `online` | — | | left out | left out |
| `online_ramps` | — | left out | left out | left out |

What each value removes:

- `none` removes nothing.
- `integers` removes: whole units online (they become continuous) and the `exclusive_mip` connection method (those connections become *regular*).
- `integers_ramps` removes: what `integers` removes, and the ramp limits and ramp costs.
- `integers_min_limits` removes: what `integers` removes, and min load, the `min_share_of_min_load` floors and the minimum up and down times. A `min_load_efficiency` unit more efficient at min load than at full load runs at its full-load efficiency.
- `integers_ramps_min_limits` removes: what `integers` removes, the ramp limits and ramp costs, and the min limits.
- `online` removes: what `integers_min_limits` removes, and the online variables: units online, start-ups, shut-downs, start-up costs, the user constraints with a `constraint_online_coeff` term and the part-load curve of `min_load_efficiency` and `piecewise_linear` units (they run at their full-load efficiency). Ramp limits stay and apply to the capacity.
- `online_ramps` removes: what `online` removes, and the ramp limits and ramp costs.

Each `integers*` level also removes the online variables that nothing in the solve uses any more (see
*Online variables without a use* below).

The parts in detail:

- **Integer units online.** Units and connections with `startup_method` *integer* get continuous units online.

    The rows stay the same, so units online, start-ups and shut-downs can be fractional. A connection with
    `transfer_method` *exclusive_mip* behaves as *regular*: both directions keep their own flow and losses, only the binary
    that blocks simultaneous flow in both directions goes. The [capacity of connections in whole units](connections.md#capacity-in-whole-units)
    is not about operation, so it stays: `reduce_network_detail_method` leaves it out. Without other integer variables the solve is an LP: node
    and reserve prices are LP duals, and `solver_mip_gap` no longer applies. A large_failure reserve requirement
    with `large_failure_method` *full_subunit_when_online* or *exact_subunit* then works as *full_subunit_always*, at every level of this parameter
    (see [What fails](reserves.md#what-fails-in-a-large_failure-requirement)).

- **Ramps.** Ramp limits (`ramp_method` *ramp_limit* or *both* with `ramp_speed_up` / `ramp_speed_down`) and ramp costs (`ramp_method` *ramp_cost* or *both*).

    The start-up and shut-down allowance of the ramp limits goes with them. The *ramps* cost category is 0 for the
    solve.

- **Min limits.** `min_load`, the `min_share_of_min_load` floors and the minimum up and down times (`min_uptime`, `min_downtime`).

    A unit with `min_load_efficiency` keeps its part-load curve. Without the min load floor its units online can
    follow its output (units online ≈ output / capacity), so its fuel becomes close to linear in output. A
    `min_load_efficiency` unit that is more efficient at min load (`efficiency_at_min_load` above `efficiency`)
    instead runs at its full-load efficiency, as under `online` (see *Online variables* below): without the floor
    the model would keep all its units online, and its curve would then give less fuel than at any point of the
    curve, below zero at low output.

- **Online variables.** The units online of every unit and connection with a `startup_method`, and with them start-ups, shut-downs, start-up costs and the min limits.

    A unit with `conversion_method` *min_load_efficiency* or *piecewise_linear* runs as a *constant_efficiency*
    unit at its full-load efficiency: `efficiency` for *min_load_efficiency*, the curve's point at load share 1
    for *piecewise_linear*. Its fuel is its output divided by that efficiency at every output, the same fuel as with
    the online variables at full load. "Full load" is the most output, weighted by `conversion_flow_coeff`, that one
    unit online can give (its outputs filled in descending `conversion_flow_coeff` order up to their
    `max_share_of_capacity` and the capacity): for a unit whose weighted outputs add up to more or less than its
    capacity (for example one output with `conversion_flow_coeff` 2), the full-load fuel is spread over that
    output, so the fuel at full output is still the same as with the online variables and the unit keeps its input
    limits. Why full load: without online variables (typically in an investment solve) the investment cost stops
    the model from building more than it needs, so the units mostly run at full capacity or not at all, and the
    full-load efficiency is the one that matters most. This applies also to a unit that is more efficient at part
    load (`efficiency_at_min_load` above `efficiency`, or a curve whose best efficiency is below full load): it gets
    the poorer full-load efficiency and so uses more fuel at part load than with the online variables. A user constraint with a `constraint_online_coeff` term is left out of
    the solve whole, with a warning that names it. Ramp limits that are kept apply to the capacity, so a unit that
    starts from zero ramps up at its ramp speed (there is no start-up allowance). `online` contains every effect of
    `integers`, so the solve is an LP, unless it decides the capacity of connections in whole units.

- **Online variables without a use (`integers*` only).** After its own removals, an `integers*` level also leaves out
  the online variables of each unit or connection that nothing in the solve still uses, as if its `startup_method`
  were *no_startup*.

    The online variables are used by: a start-up cost (`startup_cost`), `min_load` and the `min_share_of_min_load`
    floors, the minimum up and down times, the part-load curve of a *min_load_efficiency* unit or of a
    *piecewise_linear* unit whose efficiency rises from the first point of its curve to the second, a
    `constraint_online_coeff` term in a user constraint of the solve, a reserve that the unit or connection holds,
    inertia (an `inertia_constant` at a node of a group with `has_inertia`), ramp limits (their start-up and
    shut-down allowance) and, in a market stage, the units online that an earlier stage fixed. A reserve or
    an inertia limit that `reduce_system_detail_method` leaves out is no use. The ties that make the forecast branches
    of a stochastic solve have the same units online are no use either. For example, under `integers_min_limits` a
    unit with only a `min_load` loses its online variables, a unit with a start-up cost or a reserve keeps them; under
    `integers` the unit with the `min_load` keeps them.

    Without a use, the online rows only repeat the capacity limit, so the solution is the same and the solve is
    smaller. The solve's info line in the run log names these units and connections ("online variables left out
    (nothing in this solve uses them)"), and their units online and start-up cells of the solve are empty in the
    outputs. `online` and `online_ramps` leave out every online variable anyway; `none` keeps them all.

**`reduce_system_detail_method`.** Each value leaves out the parts in its name:

| value | reserves | inertia | non-synchronous |
|---|---|---|---|
| `none` (default) | | | |
| `reserves` | left out | | |
| `inertia` | | left out | |
| `non_synchronous` | | | left out |
| `inertia_non_synchronous` | | left out | left out |
| `reserves_inertia_non_synchronous` | left out | left out | left out |

What each value removes:

- `none` removes nothing.
- `reserves` removes: the reserve requirements, the reserves that units and connections hold and the reserve shortfall penalty.
- `inertia` removes: the inertia limits and the inertia shortfall penalty.
- `non_synchronous` removes: the non-synchronous share limits and their shortfall penalty.
- `inertia_non_synchronous` removes: what `inertia` and `non_synchronous` remove.
- `reserves_inertia_non_synchronous` removes: what `reserves`, `inertia` and `non_synchronous` remove.

The parts in detail:

- **Reserves.** Every reserve requirement (`reserve__upDown__group`) and the reserve that units and connections hold, with its limits and shortfall penalty.

    In a stochastic solve the ties that make the forecast branches hold the same reserve go too. An investment
    solve without reserves invests less in flexible capacity.

- **Inertia.** The inertia limits of groups with `has_inertia` and their shortfall penalty.
- **Non-synchronous.** The non-synchronous share limits of groups with `has_non_synchronous` and their shortfall penalty.

**`reduce_network_detail_method`.** Each value leaves out the parts in its name. Without the DC power flow there is no
N-1 security either:

| value | capacity in whole units | N-1 security | DC power flow |
|---|---|---|---|
| `none` (default) | | | |
| `whole_units` | any size | | |
| `n_1` | | left out | |
| `whole_units_n_1` | any size | left out | |
| `dc_power_flow` | | left out | left out |
| `whole_units_dc_power_flow` | any size | left out | left out |

The parts in detail:

- **Capacity in whole units.** A connection with `capacity_integrality_method` *integer* can get [any capacity](connections.md#capacity-in-whole-units).

    A new AC line is then in the network in part, and its flow follows the voltage angles only loosely. The cost is a lower
    bound of the cost with whole units. Without other integer variables the solve is an LP. A solve after it that keeps whole units
    adds whole units to what this one built. Not of a new AC line: it can have one unit at most, so one built in part stays as it was built
    (note W-0420 names it), and a minimum of the line above that is an input error in the later solve.

- **N-1 security.** The [N-1 security](groups.md#n-1-security) of `dc_power_flow_n_1` groups, which then run as `dc_power_flow_n_0`.
- **DC power flow.** The voltage angles of `dc_power_flow_n_0` and `dc_power_flow_n_1` groups. The lines become lossless transport connections limited by their capacity.

    Loop flows disappear, so a meshed network can carry more than its physics allows, and an investment solve
    invests less in lines. Links with `is_DC` = *yes* keep their own method.

**Units and network apart.** `reduce_unit_detail_method` is about how units and connections run, and
`reduce_network_detail_method` about the network and the size of its lines. Neither changes what the other is about. An investment
solve with `reduce_unit_detail_method` *integers* and `reduce_network_detail_method` *none* has start-ups in part and builds whole
lines; one with *none* and *whole_units* is the other way round.

The capacity margin (`capacity_margin_method`) is never left out.

**Interactions.** When the unit level leaves out something that the system detail the solve keeps relies on, the
run log says so in the solve's info line:

- `online*` with reserves kept: the reserves come from built capacity, not from the capacity online.
- `online*` with inertia kept: inertia is counted from the flows (flow × `inertia_constant`), not from the units online.
- `*min_limits` or `online*` with downward reserves kept: the downward reserve can reach down to zero flow, not only to min load.
- `integers*` with a `constraint_online_coeff` term: the user constraint counts fractional units online.

**An approximation.** Every part only removes constraints or integer restrictions, except the full-load
efficiency of `min_load_efficiency` and `piecewise_linear` units under `online*` (and of `min_load_efficiency`
units more efficient at min load under `*min_limits`). A unit whose efficiency rises
towards full load uses less fuel at part load than with its curve, a unit that is more efficient at part load uses
more; at full output the fuel is the same. CO2 limits read that fuel.

**Across solves.** Every roll of a rolling solve uses the solve's levels. A nested solve uses its own levels, not
its parent's. A Benders decomposition can split connections whose reserves, online variables or `exclusive_mip` method
the solve leaves out.

**Realization and continuing solves.** A realization solve (the dispatch of a stochastic solve's realized branch)
uses its parent solve's levels, whatever is set on it, so that its online variables and reserve rows match those
of the solve it realizes. A warning names a different value set on a declared realization solve. A solve that continues the ramp of a solve
without online variables starts its commitment and ramps cold, with an info line.

**Run log and run status.** A solve with a level other than `none` writes one info line to the run log at its
first roll: what each level left out, for how many units, connections and groups, and the interactions above.
The line names the entities when there are five or fewer, otherwise it gives their count. The entry of each roll
in `_run_status.json` records `reduced`: the three levels, and on the solve's first roll that line too.

**Which cells.** The result cells of a feature that a solve left out are empty, not 0, in the time steps that solve
realized: units online and start-ups, reserves, reserve prices and reserve shortfall, the inertia of groups,
their largest flow and inertia shortfall, the non-synchronous shortfall, and the DC angles. "Not modelled" is not
"zero". The tables of other solves that kept the feature are complete. When no solve keeps a feature, its tables
have no entity columns.

**Per-period values and costs.** A per-period cell is empty when every solve that realized the period left the
feature out. A period shared with a solve that kept the feature keeps its per-period value, in which the time
steps of the solve that left it out count as 0. Its row is labelled with the last solve that realized the period,
which may be the one that left the feature out. The costs stay: a left-out feature costs nothing in the solve.
The fuel of a `min_load_efficiency` or `piecewise_linear` unit under `online*` is its output divided by its full-load efficiency (see "Online variables" above for full load).

### The order of the periods

The order of a solve's periods is the order of time: storages, investments, lifetimes and discounting follow it. FlexTool never reads it from the names.

 - The period arrays of the solve set it: `invest_periods`, `realized_periods`, `realized_invest_periods` and `plans_to_lower_solve_periods`. Each says how its own periods follow each other. Two arrays of a solve that contradict each other stop the run with an error.
 - Where the arrays do not contradict the order of the `period_timeset` map, the map has the order.
 - Where they contradict it, the order of the map does not count. A period that no array places, such as a look-ahead period, then takes its place from `periods_available` of the model or from `years_represented`. If these do not tell it either, the run stops with an error: put the map in the order of time, or list all periods of the solve in `periods_available`.
 - `period_timeset` and `years_represented` take the order of the solve. If one of them has another, warning W-0561 says so.
 - Give the periods as texts, not as numbers, in the arrays and the maps. Numbers stop the run with an error.
 - With a 2D map that splits a solve, each row orders the periods of its own solve. The order of the rows is the order of the solves.
 - Give all solves of a model the same order. Warning W-0562 names two solves that differ.

For example, with `realized_periods` p2020, p2025 and a `period_timeset` with p2025 above p2020, the run starts with p2020.

### Time structure assumptions

The tool includes some assumptions about the time structure, in case something parts are missing. These will work if there is only one option for the model to choose. The assuptions are the following:

 - If `timeset`: `timeline` is not set and only one `timeline` is defined, it is used
 - If no `timeset` is exist and only one `timeline` is defined, create a full timeline timeset
 - If `period_timeset` is defined, but no `realized_periods` or `invest_periods` exists, all periods are realized
 - If `period_timeset` does not exist and only one `timeset` exists, create `timesets` for all `realized_periods` and `invest_periods`
 - If `model`: `solves` does not exist, and only one `solve` exists, that it is used
 - If a `solve` in `model`: `solves` does not exist, create a `solve` where all `periods_available` are realized
 
 For example in the case above, it would have been possible to not fill the `timeset`: `timeline` as there is only one `timeline` to choose. Leaving out the `period_timeset` would result in an error as there are multiple `timesets` to choose.



## Units of measure
FlexTool does not check or convert units. It combines the numbers you enter as they are, so any set of units works
as long as it is consistent. The parameter descriptions, the defaults and the result labels use a default
convention because it reads well for most energy models:

- power and flows: MW; energy and storage: MWh
- money: CUR, the currency of your model (results show costs in millions, M CUR)
- emissions: tonnes of CO2
- time: hours for time steps, years for lifetimes and years represented — these are fixed, not a convention.

**A node in another unit.** A node can hold something else than electricity: water in m3, hydrogen in t, heat
that you want to label MWh_th. Set the node's `unit_of_measure` to the unit of its *amounts* (default MWh), and the
result labels of that node follow it. Time steps are hours, so the node's *rate* is the amount per hour:

| What | MWh node (default) | `unit_of_measure` m3 | `unit_of_measure` MWh_th |
|---|---|---|---|
| flows into and out of the node, unit and connection capacities on its side | MW | m3/h | MW_th |
| storage state and capacity, `inflow` per time step | MWh | m3 | MWh_th |
| flows summed over a period (annualized) | MWh/a | m3/a | MWh_th/a |
| prices, `penalty_up` / `penalty_down`, commodity `price` | CUR/MWh | CUR/m3 | CUR/MWh_th |
| `invest_cost`, `fixed_cost`, `net_salvage_value` of a unit whose capacity is on the node | CUR/kW | CUR per 0.001 m3/h | CUR/kW_th |
| `invest_cost_energy`, `fixed_cost_energy` of a storage on the node | CUR/kWh | CUR per 0.001 m3 | CUR/kWh_th |

The rule: a watt-hour unit (`Wh`, `kWh`, `MWh`, `GWh`, `TWh`, optionally with a `_<suffix>`) drops the `h` for the
rate (MWh → MW, MWh_th → MW_th, kWh → kW), any other unit gets `/h` (m3 → m3/h, t → t/h, Wheat_t → Wheat_t/h). The value is case-sensitive (`mwh` gives `mwh/h`). It is a label only: FlexTool
changes no number. Set the amount unit, not the rate: `m3`, not `m3/h` (FlexTool warns about a value that looks
like a rate).

**Costs per kW and kWh.** `invest_cost`, `fixed_cost` and `net_salvage_value` (and the group
`penalty_capacity_margin`) are entered per kW or kWh, and FlexTool multiplies them by 1000. For a node in another
unit they are per 0.001 of the rate or the amount. A desalination unit that costs 500 CUR per m3/h of capacity has
`invest_cost` 0.5 (500 × 0.001); a water tank that costs 20 CUR per m3 has `invest_cost_energy` 0.02. The capacities
themselves are entered unchanged (2000 m3/h is 2000).

**Efficiencies** are output units per input unit: a desalination unit that makes 12 m3 of water per MWh of heat has
`efficiency` 12 [m3/MWh].

**Penalties** (`penalty_up` 10 000 CUR/MWh by default) are sized for MWh. Set them yourself for a node in another
unit, above the cost of the dearest real way to serve it.

**Which node a result follows.** A result of a node, or of a flow into or out of it, takes that node's unit. A
unit's capacity follows its output nodes (its input nodes when it has no output). When the outputs are in
different units, the label shows how the capacity is used: `MW + MW_th` when the outputs share the capacity (a unit
with several outputs or inputs, which FlexTool models with a sum of its outputs), `MW; MW_th` when each output is
only capped on its own. A connection's flow to each of its nodes takes that node's unit (`connection__leftward` /
`__rightward`). A connection's capacity takes the unit of its two nodes, and is labelled `Mixed units of measure!` when they differ. A storage's annuity and investment cost are per its amount unit (CUR/MWh, CUR/m3): its
capacity is an amount, how much it holds. A unit's or connection's are per its rate unit (CUR/MW, CUR/(m3/h)): its
capacity is a rate.

**Mixed units of measure!** One quantity summed over nodes whose units differ has no unit, and its label is
`Mixed units of measure!`: a nodeGroup's flows over an electricity and a water node, a connection's net flow and
losses between them, a plot that stacks or sums such columns. FlexTool warns about such sets when it reads the
input data (a connection, a commodity, a nodeGroup or flowGroup, and a group capacity limit over different units).
Reserves, inertia, the non-synchronous share and the capacity margin are power features: they stay in MW, and
FlexTool warns about a member node of such a group that is not MWh (or MWh with a suffix, such as MWh_el).

You can also use other units without setting `unit_of_measure`. Then every value connected to those nodes has to
use them (prices in CUR/kg, capacities in kg/h, efficiencies between the units), and the results of those nodes
are in your units even where the label says MW or MWh.

The units written with the results (the `Units` sheet and `unit of measure` header row of the Excel workbook,
`units.csv` of the CSV output, the parquet metadata, the plot labels) follow these rules; see
[Units in the files](../results.md#units-in-the-files).
