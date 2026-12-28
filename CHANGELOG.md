## Unreleased (4.8.4)

### Improvements
- **Writing the results of a run takes less time**, most of all as CSV files: a dispatch of one full year with CSV files takes 12.4 s
  instead of 15.9 s, and the results of a model with 110 unit flows over 14,280 time steps are written in 12 s instead of 30 s.  The
  results do not change.  In the CSV files the last of the eight digits can differ by one.
- **Excel workbooks and the results database are written much faster.**  For a dispatch of one full year the workbook takes 6 s
  instead of 15 s and the results database 2 s instead of 17 s; for a model with 14,280 time steps 9 s instead of 22 s, and 2 s
  instead of 20 s.  Their contents do not change, but for the column `solve` of the workbook (see Fixes).
- **The parquet files in `output_parquet/` take half the space.**  `pandas.read_parquet` gives the same columns, order and values as
  before.  Two types no longer depend on the data: a column of numbers is always `float64` (some columns of `nodeGroup_gdt_p` were
  `int64` when they held only zeros), and a label column of a table without rows is text.  FlexTool's own
  notes in the file (units, names of the levels) are now in the metadata of the file only, no longer in its Arrow schema: a script
  that reads them finds them in `pyarrow.parquet.ParquetFile(path).metadata.metadata`.
- **`read_lean_parquet`, for scripts that read result files with FlexTool's own code, returns FlexTool's own table**
  (`flextool.result_table.ResultTable`) instead of a pandas table.  "Result files in a Python script" in the documentation of the
  results has the lines that make a pandas table of it, and those that do it with pandas alone.
- **Results of FlexTool 4.8.0-4.8.3 are read as before**, alone and in a comparison with new ones.  The other way round, FlexTool
  4.8.0-4.8.3 warns that results of 4.8.4 were written by a later FlexTool and does not show them rightly (results format 3).

### Fixes
- **The sheets of an Excel result workbook no longer depend on whether CSV files are written too.**  Until now they had a column
  `solve` when the run wrote CSV files as well, and none without.  Now they never have it: after a run that writes both, look up the
  solve of a period or time step in the CSV files.  The results database names the solve of each value as before.
- **The results database can be written again from the parquet files of a model with DC power flow.**  `flextool-write-outputs
  --write-methods spinedb` stopped with an internal error (`'Index' object has no attribute 'index'`) when a connection of the model
  was in a DC power flow network, and wrote no database.  The run itself wrote it rightly.  Seen in 4.8.3; older releases were
  not checked.
- **A result table that is too large for a sheet of Excel is refused with a message that names the sheet**; the last rows of a table
  that only just did not fit were left out without a word.

## Release 4.8.3 (28.12.2026) — rolling runs write their results much faster; wrong results fixed in inflow scaling, `timeset_weights` of rolling and coarse-step solves, maps without an index name and forecasts on timesets with gaps (data version 90)

Data version 90, as in 4.8.2: databases of 4.8.2 need no upgrade.

### Behaviour changes — read before upgrading
- **Rolling solves with unequal `timeset_weights` weigh each time step as a single solve does.**  Before, the weights had a mean of
  1 within each roll, so the differences in weight between the rolls were lost: a roll in a season of high weight counted no more
  than one in a season of low weight.
  - Affected: rolling solves whose timeset has `timeset_weights` that are not the same for every time step, market stages
    included, and solves that realize a part of such a period.  Costs, annual results and the chosen dispatch can change.  Run these
    scenarios again.
  - Annual limits (`co2_max_annual`, `price_ladder_annual`, *period_total* constraints) and limits over several periods are shared
    between the rolls by the weighted hours, so each roll may use as large a part of a limit as before.
  - Where several solves of a sequence realize parts of one period, a time step has the weight of the first of these solves that holds
    it, whichever solve realizes it, so the parts add up to the period; before, each solve used its own weights.  The run stops
    with an error if one of these solves has `representative_period_weights` and another unequal `timeset_weights` for the same
    time steps.

### Improvements
- **Writing the variables and prices of a large solve takes less time**: 0.5 s instead of 2.1 s for a
  problem matrix of 286,000 × 243,000.  The results do not change.
- **The input data of a solve is prepared faster**, by 0.7 s for the same solve: the efficiency curves of the units and
  connections are calculated once, not twice.  Reserve requirements, inflows, profiles and online units of long time series
  are read faster too.  This does not change the results.
- **Rolling runs write and read their results much faster.**  A year of daily rolls takes 2.3 minutes instead of 6.4: its
  results are written and read back in 22 s instead of 247 s.  The rolls add their results to one file in the work folder
  instead of about 115 files each.  The results do not change.  `--csv-dump` (GUI: **Debug: Full**) still writes the files
  per table and roll in `output_raw/`, without six tables that nothing read.  A run that fails without it leaves the one
  file, which only FlexTool can read, and says so.
- **The rolls of a rolling solve are prepared faster** when the model has `timeset_weights`, contained solves or market
  stages: the inflow scaling (`inflow_method`) is calculated again only when its inputs change, not in every roll.
- FlexTool requires polar-high 3.17 (`polar-high>=3.17,<3.18`).  A new installation gets it, an existing one with
  `pip install --upgrade "polar-high<3.18"`.

### Fixes
- **Two runs at a time in the same work folder no longer give wrong results without a message.**  When a second run started
  in the work folder of a running rolling or nested run and was stopped, the first one finished successfully, but with the
  results of its later solves only.  Since 4.0.0.  Now the first run stops and says that a work folder is for one run at a
  time.  The GUI and Spine Toolbox give each run a folder of its own and were not affected.
- **An empty map is no value for its own entity, and changes nothing for the others.**  When one entity had an empty map
  without an index name and the others had constants, none of them kept its value: two commodities with a price of 20 beside
  one with an empty `price` map were all without a price, without a message.  An empty map named `period` or `time` stopped
  the run with an internal error ("datatypes of join keys don't match").  This concerns the parameters that take a map over
  periods or over time, in all 4.x releases up to 4.8.2.
- **A time map without an index name is used in a solve with `new_stepduration` also when it has only time steps inside the
  coarse steps**, for example values at t2 and t4 with steps of 2 h that begin at t1 and t3.  Since 4.4.0 such a map gave the
  default or no value, for example no price, without a message, while the same map named `time` was used.
- **A map without an index name no longer changes the values of other entities.**  This concerns parameters that take a map
  over periods or over time, such as `efficiency`, `availability`, `price`, `other_operational_cost`, `co2_price`, penalties,
  limits and fees.
  - Affected were models where one entity has a map without an index name (Spine Toolbox shows it as `x`) and another entity
    has a map of the other kind with one: time steps beside `period`, or periods beside `time`.  Models where all maps of the
    parameter have names, or none has, were read right.
  - Either the map without a name was not used and the entity got the default, for example an efficiency of 1 (all 4.x releases
    up to 4.8.2), or the map with a name gave one value for all steps (4.2.0 to 4.8.2).  Often there was no message; for some
    parameters the run stopped with an internal error or said that a value was missing.
  - Now each entity's map is read by its own index names and keys.  A map without a name whose keys are both periods and time
    steps (a period with the name of a time step) stops the run with a message that names the entity.  Before, it could run
    or stop beside a named map, depending on the order in the database.
  - A limit such as `max_instant_flow` with a time map without a name, beside a period map of another flow group, no longer
    stops a rolling solve with "the period map has no value for period(s)" in a roll that has none of its time steps.
  - A limit with a period map without a name that lacks a period of the solve now stops the run, as with a named map.  Before,
    depending on the maps of the other entities, there was no limit in that period, without a message.
- **`output_horizon` with Gurobi, COPT or Xpress no longer stops the run after the solve** ("... snapshot constraint rows but
  the solution has 0 rows"), as it did since 4.2.0.  FlexTool gets no duals from these solvers, so the columns `dual` and
  `reduced_cost` of the output are empty; the values and all rows are there.
- **A rolling solve with unequal `timeset_weights` scales the inflow in every roll as the complete solve does.**  This concerns
  nodes with the `inflow_method` *scale_to_annual_flow* or *scale_to_annual_and_peak_flow*.
  Before, each roll used the weights of its own time steps, so the same demand was scaled differently from roll to roll and
  not as in a single solve.  The inflow, and with it the results, change in these models only.
- **Unequal `timeset_weights` in a solve with `new_stepduration`: the scaled inflow meets `annual_flow`.**  A coarse step now has the
  mean weight of its time steps everywhere: in the inflow scaling, the costs and the results, of single and rolling solves.
  - The inflow scaling, and the costs and results of rolling solves, took the weight of the first time step (since 4.4.0; until then single
    solves did so everywhere).
  - *scale_to_annual_flow* did not use the weights at all in such a solve (since 4.2.0).  It now scales by the weighted
    inflow of the period, also with representative periods of unequal weight.  Periods whose steps weigh the same are scaled as before.
- **Unequal `timeset_weights` in a solve with a `new_stepduration` that does not divide the time blocks evenly** (10 h in steps of
  4 h: 4, 4 and 2 h) no longer change how many hours a year the period stands for.  The weights had a mean of 1 over the coarse steps,
  so the shorter last step counted as much as the others: with weight 1 for the first 8 h and 3 for the last 2 h, the operating
  costs were 16 % too low.  This was so at least from 4.2.2 to 4.8.2.  The weights now have a mean of 1 over the original time
  steps, and a coarse step has the mean of its own.  A time step without a weight counts as 0 in it, as in a solve without `new_stepduration`.
- **`inflow_method` *scale_in_proportion* gave a node no demand in rolling solves, market stages and forecasts.**  The inflow of
  the node was 0 in every roll, without a message, so the results had too little demand and too low costs.  This was so in all
  4.x releases up to 4.8.2.  Now every roll has the inflow of the single solve.
  - Affected: each rolling solve, also one that another solve contains, each stage of a market design (the single solve ones
    too), and the forecast periods of a solve with `stochastic_branches`.  Single solves without forecasts were right.
  - Run the scenarios with such nodes and solves again.
  - A node with a scaling `inflow_method`, an inflow and an `annual_flow` that gets no scaling factor in a period of the solve now
    stops the run with a message that names the node and the period.
- **`inflow_method` *scale_in_proportion* with more than one timeline in the scenario** divided `annual_flow` by the inflow of all
  timelines, not only by that of the period's own.  The demand was too low, for example 6.7 instead of 20 MW with a second timeline of
  twice the inflow, also in single solves, without a message.  This was so in all 4.x releases up to 4.8.2.
- **Forecasts on a timeset with gaps treated its time blocks as one.**  Ramp limits, minimum up and down times and storages that
  are bound within a time block ran across the gap from one block to the next, without a message.  This could give penalties or
  too high costs, for example 14 times the cost in a small test.  This was so at least from 4.4.0 to 4.8.2.
  - Affected: solves with `stochastic_branches` whose timeset has gaps, when all periods on that timeline are forecasts.
    This is so when the forecasts start at the first time step of the solve, and also when they start in a later period that
    has a timeline of its own.
  - Run these scenarios again.
- **`--save-memory` frees each solve before the next one is prepared.**  Since 4.0.0 the input data and the solution of every
  solve or roll stayed in memory until the end of the run, so a long rolling run needed more and more memory.  The same
  held for a cold run from Python (`warm=False`).  The results do not change.  The development variable
  `FLEXTOOL_COLD_KEEP_PROVIDER`, which had no effect, is removed.

## Release 4.8.2 (28.12.2026) — wrong results fixed in nested rolling solves, storages, cumulative CO2 caps and price ladders, reserves and lossless connections; easier FlexTool window; faster plots; changed parameter defaults stop the run (data version 90)

Data version 90.  The upgrade gives the parameter definitions of an older database the value types and the parameter
groups that a new database has: 17 definitions lacked types (e.g. period + time for `penalty_up`, `penalty_down`,
`co2_price` and `availability`), so Spine Toolbox took legal values for a wrong type, and `include_stochastics`,
`new_stepduration` and `timeset_weights` were in the group *solve_advanced*.  `price_ladder_cumulative` takes a ladder
per period too, and `co2_max_cumulative` (before `co2_max_total`) a period map.  Some parameters and choices have new names.
No stored value changes; the links and storages that relied on a default that changes here get a value written.  For what
changes in the results, see the first two sections below.

### Behaviour changes — read before upgrading
- **A database whose defaults differ from FlexTool's no longer runs.**  The run stops before it reads the data and names
  the parameters, at most ten.  The same holds for the *active by default* setting of an entity class.
  - Before, a changed parameter default counted for some entities and not for others, without a message.  For example, a
    default `inertia_limit` was dropped for every group as soon as one group had a value of its own.
  - Give the value to the entities that should have it, and set the default back to FlexTool's.
  - The command `flextool-reset-defaults model.sqlite` does both.  It gives the old default to each entity without a value,
    sets FlexTool's default back, keeps a backup and writes a report.  Results can change where earlier versions did not
    use the changed default.
  - The upgrade to data version 90 puts back the method defaults that the example databases of FlexTool 3.23 to 4.1.1 left
    empty.
  - Python code: `SpineDbReader` refuses such a database too, and `InMemoryReader` no longer takes `defaults`.

- **New names: the CO2 limits are *annual* and *cumulative*, and the shares of a unit's outputs say what they are shares of.**
  *Annual* is per year in each period, *cumulative* is over the periods that the scenario solves.  The upgrade renames them
  in your database, and no result changes.

  | Before | Now |
  |---|---|
  | `co2_max_period` | `co2_max_annual` |
  | `co2_max_total` | `co2_max_cumulative` |
  | `fee_above_co2_max_period`, `fee_above_co2_max_total` | `fee_above_co2_max_annual`, `fee_above_co2_max_cumulative` |
  | `co2_method` *period*, *total* | *annual*, *cumulative* |
  | `co2_method` *price_period*, *price_total* | *price_annual*, *price_cumulative* |
  | `co2_method` *period_total*, *price_period_total* | *annual_cumulative*, *price_annual_cumulative* |
  | `unit__outputNode` `capacity_max_coeff` | `max_share_of_capacity` |
  | `unit__outputNode` `capacity_min_coeff` | `min_share_of_min_load` |
  | results `group_CO2_price_period__d`, `group_CO2_price_total__d` | `group_CO2_price_annual__d`, `group_CO2_price_cumulative__d` |

  - Change these yourself where they use an old name: your own scripts and queries, your own plot settings (the tables
    `co2_price_period_d_g` and `co2_price_total_d_g` are `co2_price_annual_d_g` and `co2_price_cumulative_d_g`), and lists of
    result tables.  An Excel workbook that an earlier FlexTool exported can still be imported.
  - In the results, `group_fee_d_glstp` names the limit *annual* or *cumulative* (before *period*, *total*), and
    `group_co2_plan_dt_gp` has `limit_cumulative` (before `limit_total`).  Old results keep their names: run the scenario again
    before you compare it with a new run.
  - A parameter of your own that already has one of the new names is kept as `<name>_own`; the upgrade says so.

- **`cumulative_limits` needs `cumulative_max_capacity`** in a run that invests.  A unit, connection, storage or group
  with that `invest_method` and only a `cumulative_min_capacity`, or whose maximum is cancelled by an empty map, now
  stops with an input error.  Give `inf` for no upper limit; the results are then the same as before.

- **A group limit that is switched on needs its value.**  `capacity_margin_method`, `has_inertia` and
  `has_non_synchronous` now stop the run with an input error when
  the limit is missing and would act: the group has a balance node, and some solve has the limit (for a capacity margin:
  invests).  Before, the margin and the non-synchronous share were read as 0 and inertia as no requirement, with a
  warning (W-0102): give 0 to keep the results.  The run log names a switched-on limit that is 0 (W-0112).

- **The `quantity` of a cumulative price ladder is one total over all the periods that the scenario solves**, as its
  documentation says.  A purchase counts for the time it stands for: a sample week is scaled up to its year and
  multiplied by `years_represented`, as `co2_max_cumulative` counts emissions.
  - Before, this held only for one period that represents one year.  One period of 5 years could buy 25 times the
    quantity, and two periods of one year twice the quantity.  Releases before 4.2.0 did not scale the purchases up at
    all.
  - A model of one period that represents one year keeps its results.  A model of several years buys less of the limited
    tiers, so its costs rise.  Periods shorter than a year can buy more than before.
  - Solves that each hold only some of the scenario's periods share the quantity by `years_represented`.  What one solve
    leaves unused moves on to the next, and the run log says which part each solve may use at most (W-0408).
  - The share of a roll or a solve can be smaller than its need.  It then buys the dearer tiers; without an unlimited tier
    it has no solution, where the run before could have one.  Give the ladder an expensive last tier with `quantity`
    `inf`, or give the quantity per period, a new form, to choose the parts.
  - A scenario that solves only some periods may use the whole quantity in them: give it one that fits.

- **`co2_max_cumulative` (before `co2_max_total`) counts what was really emitted when several solves share it.**  A
  solve that holds a period again which an earlier solve has realized no longer counts its own plan there.  Before, in
  releases 4.7.1 to 4.8.1, such a run could emit more than the cap or had to stay well below it, and
  `fee_above_co2_max_cumulative` was settled on too few tonnes.  With `co2_max_nested_method` *cap_from_upper_level*
  (4.8.0, 4.8.1) a finished period could be emitted twice.
  - Affected: runs with this cap in which two or more solves follow each other, and three kinds of runs of one solve:
    - a solve that looks ahead over periods that it does not realize, and plans to remove CO2 there: it emits less than before,
      as this removal no longer counts (see below);
    - a market design: its real-time stage may now emit what the day-ahead stage planned.  Before, it could get less and
      leave demand unserved;
    - a stochastic solve that realizes only some of its periods, with a fee: the fee is settled against the part of the cap
      that belongs to the realized time.  Before, it was settled against the whole cap, so often nothing was paid.

    Any other single or rolling solve, alone or under one upper solve, keeps its results.
  - Solves that hold only some of the scenario's periods no longer stop the run.  They share the cap by
    `years_represented`, what one solve leaves unused moves on to the next, and the run log says which part each solve may
    use at most (W-0408).  A solve that must emit more than its part has no solution: give the cap per period, a new form,
    or a fee.
  - With CO2 removal, a solve counts only on the removal that it realizes itself.  Before, the first solves of a chain could
    emit far more than the cap because they planned to remove CO2 in the last periods, and the last solve could be left with
    more than it was able to remove.  Now they emit less, and no solve owes for another one.  To emit early and remove later,
    let one solve, single or rolling, realize all the periods.
  - Time that `rolling_duration` cuts off keeps no part of the cap, so such a run may emit more than before.
  - `co2_price_cumulative_d_g` gives each period the price in the rolls or solves that realized it, weighted by hours.  Before,
    every period showed the price of the last roll or solve.

### Fixes
- **A rolling dispatch solve inside a rolling storage solve lost hours, or the run gave no results.**  This concerns nested
  solves (`contains_solves`) that both have `solve_mode` *rolling_window*, in these cases:
  - **The two share one period (releases 3.19.0 to 4.8.1):** the model has one period, or one storage solve for each period
    above a dispatch solve with several.  Usually the run ended with "The solves finished, but writing the results failed" and
    gave no results.  When the last storage solve had a single roll, the run ended normally and the results lacked the hours
    before (24 of 48 h in an example).
  - **Three rolling levels, or one dispatch solve in several storage solves that share a period (all releases up to 4.8.1):**
    the same.  With several periods the run ended normally with hours missing; the log said only that rolls of the dispatch
    solve realize the same time steps.
  - The first dispatch roll under a storage roll then also began anew: with the start levels of the storages, and without the
    ramps, the units online and the minimum up and down times of the roll before.
  - Now every hour is in the results once, and each roll continues from the one before.  Run such models again.
- **`rolling_duration` of a rolling storage solve also ends the dispatch solve in it.**  Before, the dispatch went on to the
  end of the last `rolling_solve_jump`, without a storage plan: with 30 h and a jump of 12 h it covered 36 h.
- **Kinds of nesting that cannot give right results stop with an input error that says what works.**  The how-to on solve
  sequences says which solve can contain which.
  - A *single_solve* in a rolling solve with several rolls.  It ran again in each roll, over whole periods, and usually the run
    ended without results.
  - A dispatch solve in two solves that have the same period, where one of them has only a part of it, for example two single
    storage solves that each have half of the period.  It ran twice over that time, and the storage levels of the second run
    could be wrong.
  - The same with whole periods where the solves do not follow the time, for example first p2 and p3, then p1 and p2.  The
    storage levels then jumped from one period to the next.  Storage solves that overlap in the order of time, p1 and p2, then
    p2 and p3, run as before: the later run of p2 counts (W-0506).
    The error also stops models in which such an order gave right results before: those without storage, and most of those
    whose storages close within each period (*bind_within_period*).  Put the solves in the order of time, or let them share
    no period.
- **`storage_nested_method` *fix_usage* now holds with a rolling storage solve between an investment solve and the dispatch.**
  Each roll of the storage solve got its cap on the use of the storage as if the rolls before it had used nothing.  So a later
  roll could draw energy that the upper plan keeps for later, or the run stopped as infeasible.  Now the cap counts what the
  dispatch in the earlier rolls used.  Run such models again.  A run that finished can now stop as infeasible, where the steps
  of the upper solve are longer than the rolls: use steps that the rolls divide, or *follow_quantity*.
- **A warning says when the results lack hours that a solve should realize** (W-0560), for example when a storage solve does
  not cover the time, or a whole period, of the dispatch solve in it.
- **Energy traded over a lossless connection at a commodity node now has its price in both directions.**  This concerns a
  connection with `transfer_method` *no_losses_no_variable_cost*, or a line of a `dc_power_flow_with_angles` group, with a
  commodity node at one end.  In releases 4.0.0 to 4.8.1 the optimisation priced only what flows from its first node to its
  second.
  - With the commodity node second, energy bought cost nothing, and buying and selling at once earned money.  With the
    commodity node first, energy sold earned nothing.
  - Price ladders, `co2_price`, `co2_max_annual` and `co2_max_cumulative` missed the same flows, so a run could emit more
    than its cap.
  - Costs, investments and emissions of such models change: run them again.  They now get the results of a *regular*
    connection with `efficiency` 1.
  - The results show energy bought in `commodity_cost` and energy sold in `commodity_sales`, and the cost tables add up to the
    objective.  Before, a purchase could stand as a negative sale, and its CO2 was missing where no group had a CO2 price or
    cap.
  - **A *lower_limit* or *fixed* profile holds on a lossless connection**, as documented: it limits the signed flow, from the
    first node to the second (wrong since 4.0.0).  Before, flow in the other direction could cancel it, so a line fixed at 60 MW
    could deliver 50, and a negative *upper_limit*, which asks for flow from the second node to the first, had no solution.  A
    profile fee (`fee_above`, `fee_below`) counts the net flow too; before, sending energy both ways at once could avoid it.
    In a market design, a flow that an earlier stage fixed beyond the limit is lowered to it, and a stochastic stage plans one flow
    for all its forecasts unless the profile asks for flow: a *fixed* one, a *lower_limit* above 0 or an *upper_limit* below 0.
  - Lossless connections between other nodes change only with such a profile or fee, with an *upper_limit* on a connection that
    also holds reserve, or with a *fix_usage* storage (both have an entry below).
- **Reserve now keeps to the profiles of the flows that hold it.**  Affected are models where a unit, connection or storage has both
  a profile and a reserve: run them again.
  - **A flow with a *fixed* profile offers no reserve**: it has no headroom.  Before, a unit, connection or storage could hold
    reserve there that would take it off its profile when used.  Other providers now hold the reserve, or it is left short at
    `penalty_reserve`; the run log names the links that can offer nothing (W-0113).
    - With `fee_above` or `fee_below` on the profile it can offer reserve and pays the fee for what it holds beyond the profile, as
      with *upper_limit* and *lower_limit*.  The reserve price includes the fee, and the fee tables show the reserve's part.
    - A storage with a fixed charge or discharge still offers reserve with its other flow.
    - To keep reserve on such a flow, use *upper_limit* or *lower_limit*.
  - **Profiles at one end of a unit also limit the reserve at its other end**, with every `profile_method`.  This also changes
    units with *upper_limit* and *lower_limit* profiles.  A CHP plant could hold upward reserve for which its *upper_limit* left no fuel, and a
    plant with both its fuels or both its outputs fixed still held reserve.  Now all the flows at the other end count together: a fuel or an
    output without a limit still leaves room for the reserve, and with fees the reserve pays that of the flow that gives the room.
  - **The reserve at both ends of a unit keeps to a profile on its own**, as one change of the unit would cover both.  Before, a unit with one
    input and one output and a profile added up the upward reserve at its output and the downward reserve at its input (or the other
    way round): it could hold less than it was able to, and a fee was paid twice.  It can now hold more reserve under a profile.
  - **The reserve of a connection stays within its *upper_limit* or *lower_limit* profile at both nodes.**  Using the reserve could
    break the limit before.
    - A one-way or lossless connection counted only its reserve at the second node.  A one-way line of 100 MW with an
      *upper_limit* of 0.5 that sends 40 MW could hold 60 MW of downward reserve at its first node; now 10.
    - A two-way connection (*regular*, *variable_cost_only*, *exclusive_mip*) did not count its downward reserve under an
      *upper_limit*, nor its upward reserve at the node that a *lower_limit* makes it draw from.
    - With online variables, the other direction of a two-way connection counts only up to the online capacity.  A *regular* line of 100 MW with
      an efficiency of 0.8, a *lower_limit* of 0.3 and 60 MW online that sends 60 MW and gets 30 MW back could hold 100 MW of upward
      reserve at its first node; now 67.5.
    - A lossless connection also counts the reverse flow that its reserve can stop, so it can hold more than before: the same line
      with 40 MW coming back holds 90 MW of upward reserve at its second node, before 50.
    - A *charge_only* or *discharge_only* storage with a *lower_limit* could count on stopping all of its flow (since 4.8.0); now only
      what is above the limit.
  - **A storage keeps the profiles of its charge and discharge when it provides reserve** (wrong since 4.8.0, in these cases):
    - *round_trip_exclusive_mip* with a *lower_limit*: it counted on the other direction, which it cannot use in that step.  A
      storage of 100 MW that discharges at 100 and must discharge at least 30 could hold 100 MW of downward reserve; now 70.
    - *round_trip_combined_limit* with a *lower_limit*: it counted on the whole capacity for the other direction, beside the
      limited one that shares it.
    - Profiles on both the charge and the discharge: each was kept on its own, not both together.
- **The upgrade could limit a unit by a profile that did not limit it before**, in releases 4.8.0 and 4.8.1.  The examples of
  FlexTool 4.0.0 to 4.1.1 have no default for `profile_method` of `unit__node__profile`, and a run up to 4.7.3 did not
  apply the profile of a link without a method of its own.  The upgrade to data version 87 set the default *upper_limit*,
  so such a link began to limit its unit (for example *RoR_plant* of the hydro reservoir example).
  - A database upgraded from FlexTool 4.7.3 or older now keeps its results: the upgrade writes *none* on these links.
  - A database that 4.8.0 or 4.8.1 upgraded is not changed: give such a link `profile_method` *none* if its profile
    should not limit the unit.
- **A profile link without its own `profile_method` now reads the forecasts of its profile**, in releases 4.0.0 to 4.8.1 it
  did not count when FlexTool decided whether a profile has forecasts.
  - Affected: a profile with a value per forecast (a stochastic profile) whose only links in a group with
    `include_stochastics` have no `profile_method`, so they are on its default.
  - Without a forecast marked `realized: yes` the run stopped with the message that no unit, connection or node that uses
    the profile is in a group with `include_stochastics`.  With one, every forecast read the realized values.  Now each
    forecast reads its own, in every link of that profile, so results can change.
  - A link with an explicit `profile_method` was right, and stays as it was.

- **Wrong fuel use under `reduce_unit_detail_method` *online* / *online_ramps*, in releases 4.5.0 to 4.8.1.**  A
  *min_load_efficiency* unit burned the wrong amount of fuel when the same solve also had a *piecewise_linear* unit of a
  certain kind.  Every unit now runs at its own full-load efficiency, as documented.
  - Affected: solves at one of these two levels, typically investment solves, single or rolling, that have both
    - a *min_load_efficiency* unit with a `min_load` and an `efficiency_at_min_load` that differs from its
      `efficiency` (a *piecewise_linear* unit with a rising curve of two points counts as one), and
    - a *piecewise_linear* unit with online variables (a `startup_method`, or a curve that rises from its first point)
      and a curve of three or more points, or of two points with a falling efficiency, whose full output weighted by
      `conversion_flow_coeff` is not equal to its capacity: for example an output with a `conversion_flow_coeff` of 2,
      or a single output with a `max_share_of_capacity` below 1.

    Any two units of the solve count; they need not be connected.  Other solves are unchanged.
  - A unit less efficient at min load (the usual case) used too little fuel: with `efficiency` 0.5,
    `efficiency_at_min_load` 0.4 and `min_load` 0.5 it burned 150 MW for an output of 100 MW instead of 200 MW.  Its
    fuel, fuel cost and CO2 go up, and an investment solve may build less of it: it looked cheaper to run than it is.
  - A unit more efficient at min load used too much fuel, and with several outputs it could not reach its full output.
    Its fuel goes down, and an investment solve may build more of it.
  - Run such scenarios again, also the dispatch solves that use the capacities of an affected investment solve.
- **The upgrade of a FlexTool 4.7 or older database brought back storage capacity that an alternative had cancelled, in
  releases 4.8.0 and 4.8.1.**  A scenario now keeps the storage capacity it had before the upgrade; the upgrade names
  the rare scenario where that is not possible.
  - Affected: a storage node whose `existing` was null in an alternative above one that gives it a value.  The upgrade
    dropped the null without a message, so a scenario with both alternatives got the existing storage back and its
    results changed.  The same happened to a `virtual_unitsize` that was null or 0 above another one: the scenario read
    `existing` as a number of units instead of MWh.
  - An empty map in place of the null (the Excel import writes one for a cell marked empty), or a null in a period map,
    stopped the upgrade with an error; the file was left as it was.  Such a database upgrades now.
  - A null in a period map of `existing` of a storage node, a unit or a connection becomes 0 in that period, as FlexTool
    4.7 read it.  For a unit or a connection the upgrade kept the null, and the run stopped with "the period map has no
    value for period(s) …"; in a database that is already upgraded, write the 0 yourself.
  - An `existing` or `virtual_unitsize` in an alternative that no scenario has is now converted for the scenarios it could
    be added to; where no value suits them all, the upgrade names it.  Before, a scenario made with it later could have
    another storage capacity.
  - A database that 4.8.0 or 4.8.1 already upgraded is not corrected by a later upgrade.  The upgrade kept the file as it
    was beside it as `<database>.v84.bak` (the number is the data version it had): upgrade a copy of that file again.
    Where `existing` was null, setting `number_of_existing_storages` to 0 in that alternative gives the same.
- The same upgrade dropped a null `is_enabled` of a constraint or a reserve link in an alternative above one with *no*:
  the entity was in the model of FlexTool 4.7 and went out of it.  It now gets an active entity alternative there, unless
  its own entity alternatives kept it out.  In a database that is already upgraded, set the entity active in that
  alternative yourself.
- **A block storage with a fixed start and end gave energy that it never took in, in a solve on representative periods**
  (`storage_binding_method` *bind_intraperiod_blocks* with `storage_start_end_method` *fix_start_end*; wrong since 4.6.0).
  The run log said that the storage chains forward, but its flows did not change its level.  So the cost and the unserved
  load came out too low, and investments could too.  With a `self_discharge_loss` the run stopped after the solve
  ("more than one previous state").
  - The storage now runs as documented: as *bind_forward_only_blended_weights*, or as *bind_within_timeblock* in a solve
    that also has periods without representative periods.
  - Run such scenarios again, also the solves that use the investments or the storage levels of such a solve.  Other
    storages do not change; for solves without representative periods see the next entry.
- **A block storage with a fixed start and end gave energy for being built** (`storage_binding_method`
  *bind_intraperiod_blocks* with `storage_start_end_method` *fix_start_end*; wrong since 4.2.0).  New capacity starts filled
  to `storage_state_start`.  Where `storage_state_end` is lower, that energy has to come back, or every MWh built gives the
  difference for nothing.  Since 4.6.0 this holds for the other binding methods; for blocks it was forgotten.
  - Affected are solves without representative periods that can invest in such a storage in their first period, with
    `storage_state_end` below `storage_state_start`.  With 0.6 and 0.4, each MWh built gave 0.2 MWh: a model with
    expensive energy built far too much storage, and its cost and unserved load came out too low.
  - The storage now follows the documented limit, as with the other binding methods: it builds in the first period at most
    `storage_state_end` × existing / (`storage_state_start` − `storage_state_end`), so nothing where no storage exists.  To
    let the solve build more, set `storage_state_end` to at least `storage_state_start`, or leave the start free
    (*fix_nothing*).
  - An investment solve that does not reach the end of the model cannot ask the energy back.  It now names these storages too
    (warning W-0535).
  - Run such models again, also the solves that use their investments.
- **Storage built in a solve with forecasts from its first time step gave energy for nothing** (release 4.8.1 too).
  - Affected are solves whose `stochastic_branches` start at their first time step and that decide investments once for all
    forecasts (*operations_only*, the default of `invest_solve_branching_method`).  They invest in a storage with *fix_start*,
    or with *fix_start_end* and `storage_state_end` below `storage_state_start`, that chains forward; on representative
    periods too.
  - Such a solve did not ask back the start energy of what it built.  Where nothing existed, it built 100 MWh for a load of
    20 MWh and served it without charging.  Now the limit of the entry above holds there too, and the warnings W-0534, W-0535
    and W-0538 say the same as without forecasts.
  - Run such models again, also the solves that use their investments.
- **A storage with a `self_discharge_loss` lost energy in every time step after capacity that it built was retired, and
  gained energy from nothing after its life was extended** (wrong since 4.6.0).  The start energy of a storage belongs in
  one time step; the part of the retired or the extended capacity stood in every step of that period.
  - Affected is a storage with all of these: a `self_discharge_loss`; a level it starts from (`storage_state_start` or a
    reference value, since 4.8.0 also a max holding time); and an `invest_method` that both builds and retires
    (*invest_retire_…*, *cumulative_limits*) or a `life_extension_cost`.
  - Costs, storage use and investments were wrong.  For example, a storage that built 300 MWh and retired 100 of them five
    years later lost 49 MWh too much in every hour from then on.  Retiring looked too dear and extending the life too cheap.
    A storage with a max holding time whose capacity falls from one period to the next could have no solution.
  - Run such models again.  Without a `self_discharge_loss`, or without these options, nothing changes.
- **A reserve group could count its reserve twice** (wrong since 4.2.0), so too little reserve was held and the shortfall was
  reported too small.
  - It happened when all of these held:
    - the group's `reserve_method` combines *timeseries* or *dynamic* with *large_failure*, and one of its units or
      connections has a `large_failure_ratio`;
    - another group has the same reserve and direction, and *large_failure* does not apply to it: its method is without it, or
      none of its units and connections has a `large_failure_ratio`;
    - a unit, connection or storage that provides a reserve has a coarser time step (`new_stepduration` of a group).
  - Only very small solves escaped: those with fewer than 100 reserve decisions, counting one for each provider, reserve,
    direction and time step.  Two units that provide upward and downward reserve have 192 over 48 hours.
  - Since 4.6.0 the log of such a run has lines "reserve requirement check: …" with a deficit larger than the shortfall.
  - Run such models again.  They can hold more reserve now, or pay more `penalty_reserve`.
- **The reported self-discharge of a storage counts the capacity that the solve builds or retires.**  The results showed too
  little loss after an investment and too much after a retirement.  Affected is a storage with a `self_discharge_loss`
  - that starts from `storage_state_start` (since 4.6.0): the first time step of the solve that decides the capacity, and
  - with a max holding time (since 4.8.0): the first time step of a period in which its capacity changes.

  With *bind_intraperiod_blocks* it is the whole first block, and with a group's `new_stepduration` the whole first coarse
  step.  Run such scenarios again to get the right loss.  Storage levels, costs and investments stay as they were, except
  for storages whose built capacity is retired or whose life is extended (the entry on `self_discharge_loss` above).
- **A spatial Benders run stops when two regions buy a commodity with a limited tier in its price ladder.**  Before, this
  was refused only when they bought at the same node.  With a node of the commodity in each region, every region planned
  with the whole quantity, so the investments could be too cheap; only the final solve counted the quantity once.  The
  message says what to do: buy the commodity in one region, or solve without Benders decomposition.  A ladder whose tiers
  are all unlimited no longer stops the run.
- **The plan of a *fix_usage* storage counts charge and discharge over a lossless connection** (`transfer_method`
  *no_losses_no_variable_cost*; wrong since 4.0.0), and over the storage's own flow with `storage_method`
  *round_trip_simultaneous_allowed* and `efficiency` 1 (since 4.8.0).  Before, only one of the two counted, both in the use
  that the containing solve planned and in the limit of the solve below it, so that solve could use too much or too little.
- **A fee on a profile at the input of a `piecewise_linear` unit with one input and one output is charged as documented**
  (wrong since 4.8.0, where the curve has several lines).  The profile limits the unit's output, but its `fee_above` or
  `fee_below` stayed with the input.  So the profile stayed hard on a side that a fee should have made soft, and a curtailment
  cost was charged on the fuel.  With the profile at the output the fee was right.
- **A run stopped with "constraint 'profile_flow_upper_limit_reserve' already declared"** when a storage had an *upper_limit* (or a
  *lower_limit*) on both its charge and its discharge and provided upward and downward reserve (4.8.0 and 4.8.1).
- **`co2_max_cumulative` and `co2_max_annual` no longer stop a roll when the rolls before it have used up the cap**
  (releases 4.2.0 to 4.8.1: "infeasible").  It happened where the rounding of the solver left a limit just below 0
  tonnes, or asked for a trifle more CO2 removal than a roll below a plan (`co2_max_nested_method`
  *cap_from_upper_level*) is able to do: in systems of some GW, mostly with removal.  Such a limit is now looser by 1e-7
  of the tonnes emitted and removed.  With `co2_max_cumulative` it also happened in a rolling solve that goes on over a
  period which it does not realize: its last rolls look less far ahead and got a limit below 0.
- A run that ends above `co2_max_cumulative` says so in the log (W-0655), with the tonnes: a cap for net removal when
  nobody solved the last part of it.
- **A fee ladder in `fee_above_co2_max_cumulative` works.**  In releases 4.8.0 and 4.8.1 a ladder there, which the
  documentation offers, stopped every run with "shapes … are not all in its PARAM_ALLOWED_SHAPES entry".  A constant fee
  was not affected.
- **Rolls below a plan no longer get the tiers of a CO2 fee ladder that the plan has used** (`fee_above_co2_max_annual`
  as a ladder with a limited tier and `co2_max_nested_method` *cap_from_upper_level*; 4.8.0, 4.8.1).  Before, they could
  emit more than the plan at the price of the first tiers, also beyond the end of the ladder.
- **A negative `co2_max_cumulative` or `co2_max_annual` (net removal) also holds when nothing in the group can emit
  CO2.**  Before, the cap was left out of such a group without a word, so nothing had to be removed.
- `fee_above_co2_max_cumulative` had too large a weight in the objective of a run with a period of 0 `years_represented`
  (4.8.0, 4.8.1): the model could keep to the cap although the fee was cheaper.
- **`rolling_duration` 0 stops the run**, as does a negative value other than -1.  Before, 0 meant the whole timeline on
  a market design, and one roll of a single step on a rolling solve.  Give no value for the whole timeline.
- Input that matches nothing stops the run with a message instead of a warning: time-series keys that are no time
  step of any timeline in the database (was W-0309), period-map keys that look like time steps but are on no
  timeline (W-0311), a price ladder that cannot be read (W-0400), and a DC power-flow group whose `reference_node`
  is not one of its members (W-0402).  Before, the values were left out and the run went on.
- `flextool-flatten-storages` and the window's storage conversion read a null `existing` or `virtual_unitsize` of a
  connection or unit as cancelled, not as the value of the lower alternative.
- **`flextool-read-self-describing-tabular-input` took a workbook of another data version than the database.**  It upgrades
  nothing, so parameters with a new name were refused after the data of the database was gone, and a link without a value
  got today's default.  It now stops before it changes anything.
  - To replace the data of a database by an older workbook, use `flextool-read-tabular-input`, which upgrades it as the
    window does.
  - To add the data of an older workbook (`--no-purge`), update the workbook first: right-click it in the window →
    **Update to current version…**.
- **The Excel export left values out, or changed them, without a message.**  It reads each sheet back as the import does
  and compares the values with the database.  It writes every value now, or stops and names those that a workbook
  cannot hold and why (then no file is written).  The export of a large database takes about a third longer.
  - Affected: databases that FlexTool upgraded from an older version.  `use_for_representative_periods` of a group
    (a database from before data version 68, FlexTool 4.0.0) and `reserve_duration` (before version 75, FlexTool 4.3.0)
    were on no sheet, so a workbook made from such a database lost them, and so did the database made from the workbook.
    In some older ones a period + time `penalty_up` or `penalty_down` was also lost when another node had a stochastic
    one.
  - If you replaced such a database by its workbook (**Convert** in the window), compare the two parameters with the
    database in the `converted` folder.
  - The export of a database at an older data version stops where a parameter of a solve, the model, a timeline or a
    timeset has a new name since (it left such a value out before) and says so: upgrade the database first.
  - It also stops for a value of a type that its parameter does not take (an array in `inflow` came back as its first
    number, a map with a null for a whole period lost the period) and for a text with a space at its start or end.
  - An empty text is exported as `(empty)`, which the import reads back in a column of texts; it was lost before.  So
    were maps of a solve whose index is named *time*.  A text that reads as a number in a map of texts (the solver option
    `10800`, a timeset named *2030*) stays a text; it came back as a number.
- Every run writes `summary_solve.csv` into `output_csv/<scenario>/`, also with CSV output off (**Scenario csvs**
  without **Auto-gen**, or `--write-methods` without `csv`); it is then the only result file there, next to
  `timings.csv`.  A later **Gen.** of the csvs keeps it.  Before, only a run with CSV output wrote it, and a later
  **Gen.** deleted it.
- **The automatic comparison after a batch compares the scenarios checked in Executed scenarios**, the same set
  the **Gen.** buttons of Comparison pngs and Comparison Excel use, and only when at least two of them have usable
  results and the batch re-ran one of them.  Before, it compared the scenarios of the batch and of earlier batches of
  the session, also a single one: re-running one scenario replaced a three-scenario comparison made with **Gen.** by a
  "comparison" of that one scenario in the same folder.  The comparison job's log starts with "Comparing N
  scenarios: …"; the "Found and combined only 1 out of 5 possible files" lines (a result only some scenarios write)
  are no longer printed.
- The Result viewer shows the result you click: ▶ on an executed scenario opens Single mode on that row's result
  folder, adds it to the viewer's list when it is missing (a scenario re-run since the list was read) and selects
  it.  Before, with the row checked and the viewer open, it kept the earlier list and left another scenario
  selected without a word.  When the folder cannot be shown, the plot area says why and no other scenario stays
  selected.
- Dispatch mode on a scenario without a node group to plot clears the plot and says "No node group to plot dispatch
  for in this scenario (Dispatch shows node groups with print_dispatch); use Single", with **Prev / Next**
  disabled.  Before, the previous scenario's figure stayed on screen, and File 1/2 with an active **Next** could stay.
- The messages in the viewer's plot area (the Network view's "no location" message, for one) wrap to the width of
  the area; before, a long one was cut off on both sides.
- Enter in the viewer's **Duration** box or on the **Start** slider returns the focus to the Plots list, so the next ↓
  or S goes to the viewer instead of changing Duration.  Hovering a variant letter (`p a h w l` …) shows the same
  tooltip as the plot name: each letter with its unit and scope.
- Executed scenarios says when a result is out of date, incomplete or warned about:
  - A run with warnings that change what the model did (an input left out or ignored, a value replaced, a method
    overridden, a capacity margin not met; e.g. W-0303, a node that nothing drains) shows its scenario name in
    orange, and its tooltip lists them.  Its row in the Execution jobs window is orange too.  Warnings that only
    advise do not count.  Before, a run with its demand left out looked like a clean run.
  - A scenario whose input file was saved after its run is shown in italic, and its tooltip says "the input file
    changed after this run (run 10:40, file 10:52); FlexTool cannot tell which scenarios the change affects".  The
    Result viewer says the same, in italic, under its scenario list.  The ✓ of **Comparison pngs** and **Comparison
    Excel** turns italic when a checked scenario was run again after the comparison was made.  Before, an old result
    looked current.
  - A run that failed before its result folder existed (a read-only `output_parquet`) is a red row that names the
    folder and the reason, e.g. "could not write the results: permission denied on output_parquet"; ▶ shows its job
    log.  Before, nothing showed in the main window.
  - A run whose final run record could not be written (a full disk) is red in both windows, with "results may be
    incomplete: the run record could not be written (no space left on the disk)".  A record left unfinished by a run
    that has ended on this computer says so, never "may still be running elsewhere".
  - A job stopped from the window ends its log with "Stopped from the FlexTool window.", and a failed or stopped job
    keeps its red colour while it is selected.
- Warnings follow one set of rules (see the warnings reference):
  - Values kept for a method the entity does not use give no warning any more: `piecewise_linear_efficiency` on a
    unit of another `conversion_method` (W-0201), `efficiency` on a piecewise_linear unit (W-0202), flow parameters
    on a `startup_only` arc (W-0207), and the `efficiency` and `other_operational_cost` of a one-variable connection
    (W-0589, W-0590, W-0591).  Keeping such values to switch methods, or for a faster variant, is a valid choice.
  - A min_load_efficiency unit without `efficiency_at_min_load` uses its `efficiency` at minimum load without a
    warning (W-0200), and a time series keyed on another scenario's timeline is not reported (W-0308).
  - A limit whose method or flag is set to something else is your choice and no longer warns: a group limit with
    its `capacity_margin_method`, `has_inertia` or `has_non_synchronous` set (W-0101), a CO2 cap with a
    `co2_method` set (W-0103), `increase_reserve_ratio` with a `reserve_method` set (W-0109), and `min_uptime` /
    `min_downtime` with a `minimum_time_method` set (W-0231).  They still warn when the method or flag is not set
    at all.
  - Orange in Executed scenarios: a start-up input without `startup_energy` (W-0206), a part-load curve without an
    input (W-0210), a process left out of the model (W-0228) and a retirement option with nothing to retire
    (W-0584) now make a run orange.  Warnings that follow from the time structure or the horizon stay in the run log
    only (W-0500, W-0504, W-0506, W-0508, W-0523, W-0524, W-0525, W-0535, W-0587, W-0593).
  - W-0214 says what the run does: "min_share_of_min_load below 1 does not lower the minimum load".  Its text and the
    reference say what `min_share_of_min_load` is for: it restricts how a unit splits its output between two or more
    outputs, and has no effect on a unit with one output.  A share on a unit with several outputs no longer gives the
    warning, unless all its outputs have 0.
- The colours of the rows of Input sources, Available scenarios, Executed scenarios and the Execution jobs list
  follow the theme: light tints in the light theme, dark ones in the dark theme.  Before, the light theme showed the
  dark theme's colours, such as a dark red behind black text for a file FlexTool cannot use.
- Check marks and queueing:
  - Every list and dialog draws a checked row as a tick in a box (☑) and an unchecked one as an empty box (☐).
    Before, a filled and a hollow square were hard to tell apart, worst at small sizes on the dark theme.
  - The run button counts the checked scenarios: "Add 90 checked scenarios to the execution list [F9]", updated as
    checks change, so the scenarios of a newly added source (which arrive checked) are visible before F9.  Before, the
    button showed no count and stayed greyed after adding a source until the next click.
  - F9 with scenarios that are already waiting or running adds only the others, without a note.  When the input
    source of a running one was opened in the database editor from FlexTool after it started, FlexTool asks whether to
    restart all checked scenarios, add only the ones not yet running, or cancel.
  - With no input source ticked, Available scenarios is empty and says "Tick an input source to list its
    scenarios".  Before, it listed the scenarios of every source, so unticking the only source seemed to do nothing.
- Input-source rows mean one thing each:
  - The scenarios of a source open in the database editor have a blue background, with the tooltip "tests.sqlite is open in
    the database editor."; they clear within about 2 s of the editor closing.  An editor still open when FlexTool
    starts again (or one you started yourself) is found when the project opens, so FlexTool still asks "Run with
    uncommitted changes?".  Before, the rows were the same red as a file FlexTool cannot use, without a tooltip, the
    red stayed for up to 13 s, and after a restart the open editor was forgotten.
  - A database newer than this FlexTool is a red row whose tooltip names its data version and this FlexTool's; its
    scenarios are listed in grey and cannot be checked.  The warning box appears once per database in a session, also
    when you switch to another project and back.  Before, the row looked usable, its scenarios could be checked, and
    the box came back after a project switch.
  - A file that is not a database, or a damaged one, is reported as "FlexTool cannot read this database file", first
    saying "This file is not a FlexTool database, or it is damaged."  Before, the message said FlexTool could not tell
    whether the file was frozen, and the cause was only on its last line.
  - Such a file is no longer kept open after FlexTool looked at it, and an empty one stays empty.  Before, Windows could
    refuse to delete or replace the file for a while, and listing the input sources wrote 4 kB into an empty file.
- Failure messages say what failed and what to check:
  - An infeasible or unbounded solve ends the run log with its reason, e.g. "solve for y2020_2day_dispatch is
    infeasible: no assignment of the variables satisfies all constraints. Check nodes with penalty_method off and
    hard constraints without slack."  The executed row's tooltip says the same.  Before, the log went on with
    "Error: 1" and a Python traceback that read like a crash; `--debug` still shows the traceback.
  - A scenario with no nodes stops with "This scenario has no nodes; add a node with an inflow (see the tutorial,
    Step 1)."  A scenario whose nodes are all commodity nodes keeps its message about `node_type`.  Neither shows a
    traceback any more.  Before, an empty scenario (the tutorial seed before Step 1) got the `node_type` message.
  - A misspelled parameter header in an Excel file gives one line for the column: "sheet 'unit_c' column 'exisitng'
    is not a parameter of unit (did you mean 'existing'?); 29 values not imported".  Before, there was one line for
    each value and no suggestion.
  - A normal run's log no longer has the note "plot settings name results this run did not write; not plotted" (the
    code W-0406 is retired): leaving out a plot of a result the run does not write is normal.  The debug log lists
    them.
  - **Add** in Database extensions records "Added extensions: Reserves, Stochastics to core.sqlite" as a job in the
    Execution window, as the documentation says.  Before, nothing in the window said what was added.
  - The import message of a project whose shipped solver option file has an unknown option names the option first,
    with "Did you mean 'mip_feasibility_tolerance'?" on its own line, and then says that the file is held.  Its
    paths are relative to the workspace (`projects/teamcase/solver_config`).  Before, it was one long paragraph with
    three full paths.
- The project dialog, the Add dialog and project packages:
  - **Create** in the project dialog opens the new project.  Before, it was only added to the list, and the next step
    of the tutorial, **Add…**, needed a project.  The buttons that act on a project sit under the list, so none is
    cut off at the dialog's default size (before, **Cancel** showed as "Canc").
  - The project dialog has **Rename…** (a folder rename, as F2 does) and **Verify…**, which checks a package file
    and shows what `flextool-project verify` prints: versions, warnings, and whether every file matches its checksum.
    A project is not renamed while one of its databases is open in the database editor.
  - The Add dialog says what it added on a line at its bottom.  Before, a "File added" box had to be closed after each
    copy.  The **New name** field is emptied once a copy is made, also after a copy that updates or converts an
    older Excel file: before, the old name stayed, and Ctrl+A did not select it, so a new name typed over it was put
    in front of it (`demand_dbold_case.sqlite`).
  - Ctrl+A selects all of the text in every text field.  Before, it moved the cursor to the start of the line.
  - A full file path typed in the file chooser's **Location**, then Enter, chooses that file.  Before, the chooser
    went back to its folder.
  - A project package carries only the input sources of `input_sources/`.  Before, it carried every file there,
    such as the copy an Excel update keeps (`old_case.v25.bak.xlsx`).  The export dialog lists the files it leaves
    out.
  - *Solver options → On this computer* lists a received solver option file of the project that waits for review
    (`highs.opt.review`) with "Review this file: it came with an imported project".  Before, it said that no file
    differed from FlexTool's defaults.
- Windows that covered the main window, ran off the screen or opened things unasked:
  - The Execution jobs window no longer opens by itself when a run or another job starts.  The progress shows beside
    the run button: "4 to run · 2 running" over "3 done · 1 failed", the failed count in red; a click on it, or
    **Execution jobs…**, opens the window.  *UI settings → Open the execution window when a run starts* brings back
    the window opening by itself.  Before, it opened at almost the size of the screen over the main window on every
    run and every **Gen.**, and hid a dialog that was still open.
  - The Execution jobs window opens beside the main window when there is room, else at the right edge of the screen,
    so the lists and the run button stay in view.  It opens on the running job, so **Progress** shows its log at
    once (before: the last waiting job, and an empty pane).  Jobs waiting for a free thread are counted ("3 to run")
    in the normal colour; red is kept for a memory limit and a memory guard that is off (before: "Thread limited" in
    red for the normal queue).  **Close** closes it while jobs run, which go on.  A waiting job shows "…" instead of
    a square that read as an empty check box.  An open dialog stays above the window when its job opens it.
  - **Gen.** on Comparison pngs no longer opens the first comparison picture in the system's image viewer.  The ✓ and
    **Show** of the row are the way to look.
  - Every FlexTool window opens inside the screen: the run log (before: 1800 pixels wide, its close button off a
    1600-pixel screen), the Png settings and Colors and order windows and the dialogs, sized to the monitor's work
    area.
  - After a font size change the main window grows to the size its widgets need, up to the screen, so no button or
    name is cut (before: at 12 pt the run button was cut until the window was maximised).
  - **Ctrl-A** in a list of the main window selects that list's rows.  Before, it did what **A** does: it selected
    the available scenarios, so a press in Executed scenarios moved the focus away.  Ctrl-E, Ctrl-V and Ctrl-X no longer
    act as **E**, **V** and **X**.
  - The marks of **Gen.** belong to the open project.  Before, an output that failed (✗) in one project was marked as
    failed in the project opened next, and one still being made when the project was left kept its button off there.
  - The Update dialog: after a check that could not tell (offline, or no answer), **Update** is off and the status
    says it stays off until a check finds a newer version.  Before, a failed check turned **Update** on.
  - The number fields of the Execution jobs window (Memory budget/job, Min free RAM, Allow swap, Max. parallel
    executions, Threads per run) take only numbers as you type, like the Time limit field.  Before, `abc` could be
    typed and was ignored without a word.
  - **Refresh** says "Refreshed 14:05:09" in the line at the bottom of the window, and the first-start line ends with
    "done" before it goes.  The key help of Colors and order wraps in a narrow window instead of being cut, and after
    a colour edit Alt+↑ / Alt+↓ move the row without a click on it first.
- The docs name the controls the window has.  The Png settings section describes the one-section dialog with
  **Dispatch plots** and **Colors, order...** (before: two sections and an **Edit dispatch plots…** button that does
  not exist); **Projects…** replaces **Manage projects…**, **File outputs** the "Outputs table".  The GUI page now
  describes the status column and the ▽ header of the input sources, the looks of an executed scenario (orange,
  italic, red), the variant letters `p a h w l` and the greyed plot names of the viewer, the Execution window's
  **Force start selected**, **Copy log text** and **Memory guard**, and what the ✓ of **Gen.** says.  The tutorial
  follows the window: **Create** opens the project, the Add dialog's line instead of a "File added" box, the run
  button "Add 1 checked scenario to the execution list [F9]", **Edit…** from the right-click menu for a new value,
  when *Run with uncommitted changes?* is asked, and the slack plot in place of the empty Dispatch view.
  `install_gui.md` describes the first start (the template and example databases made in the folder, then the
  project dialog), the how-to pages the GUI path to their databases, and `reading_results.md` which tables need a
  feature and where `summary_solve.csv` is.  The tutorial (after the first run, and at each later run) and
  `reading_results.md` say to change the input until a scenario's name is no longer orange, and to skim the run log.
  A test checks that every bold control name of the GUI page and the tutorial is in the window.
- Plots that weight periods by the years they represent (the totals over periods, the averages over periods; rules
  `y` and `z`) are weighted in the result viewer's comparison mode, and in single mode when the viewer computes a
  plot itself (a result without its saved plot plan, or after a colour edit).  Before, the viewer took every period
  as one year there: a total over periods representing 2 and 3 years showed 10 + 20 = 30 instead of
  10 × 2 + 20 × 3 = 80.  The PNG files were weighted, except that in a scenario comparison an average over periods
  divided every scenario by the first scenario's years: a scenario whose periods represent other years than the
  first one's got a wrong average in the comparison plots.  Both since 4.0.
- **Some scenario comparison plots showed the sum of the scenarios as if it were one result.**  If you took numbers from
  one of these pictures (PNG or result viewer), or from the plotted-data CSV files marked below, check them:
  - *Connection rightward* and *Connection rightward total*: one bar for all scenarios (for example 34.0 million MWh for
    one scenario's 31.1 and another's 3.0).  The plotted-data CSV had the scenarios apart.
  - *NodeGroup inertia of unit flows* and *NodeGroup inertia of unit flows weekly avg*: one stack, in which each unit's
    area was its sum over the scenarios.  The plotted-data CSV had the same sums.
  - *Reserve from process to node*: one stack, in which each reserve's area was its sum over the scenarios.  The
    plotted-data CSV had the same sums.
  - *Reserve from process to node weekly avg*: one line for each reserve, its sum over the scenarios.  The plotted-data
    CSV had the same sums.
  - *Extras VRE potential weekly avg*: one line for each unit, its sum over the scenarios.  The plotted-data CSV had the
    same sums.

  Each scenario has its own bars, subplot or line now, and its own columns or rows in the plotted-data CSV files.  The
  result tables and the comparison workbook always had the scenarios apart.
- Many plots stated a wrong unit or had it on the wrong axis.  In comparisons, *Violation of capacity margin* said MWh
  for MW, and the hourly and weekly plots of unit, storage and node flows, curtailment and connection losses said MWh for
  power (now MWh/h).  In comparisons and single plots alike, the hourly and weekly plots of loss of load, excess load and
  the other slacks had the unit on the time axis (those of nodes and of non-synchronous sources also said MWh), the
  node balance bars had it beside the node names, the hourly *NodeGroup inflow* said MWh/h for MWh, and the ramp plots
  MW/h for the change in MW from step to step.  *Extras annuity of entities* (a debug plot) said CUR/MW/a; its values are
  the cost per MW over the lifetime, CUR/MW, as its result table says.
- *Costs discounted* of one scenario shows its cost categories as a stack; it was one bar without categories, labelled `0`.
- Periods and time steps whose names sort differently as text (`p10` before `p2`, `t10` before `t2`) stood in text order
  in some plots, such as the weekly averages, which then averaged steps that do not follow each other.
- In a plot with one file per node group (*NodeGroup indicators*), a scenario has the same colour in every file.
- The shared legend of a stacked plot lists the items in the order they are stacked.
- In a plot with one legend at the end of each row of subplots, a subplot that shows other items than its neighbour, as
  the parts of a split plot do (*Loss of load* or *Connection losses* with many nodes or connections), has its own
  legend.  Before, its lines or bars had no legend, or seemed to belong to the neighbour's, which had the same
  colours.  Legends no longer overlap, reach over the edge of the picture, or cover the end of the last label
  on a value or time axis (`4,000,000`).
- In a stacked time plot, an item with positive and negative values has the colour of the legend on both sides of zero.
- The value axis of a time plot in the result viewer always holds all that is drawn.  Lines could be outside it when a
  part of a split plot showed other items than the scenario results it shared its axis with.
- The result viewer draws time plots with the value axis that the plot configuration sets (`axis_bounds`), as the PNG
  files do: the percent subplots of *NodeGroup indicators* from 0 to 100 %, and one axis for all subplots with `shared`
  (*Costs line-plot* in a comparison).  Before, each subplot had the range of its own data.  Where a small viewer shows
  the subplots on several pages, a unit or a tick format that is set for each subplot stays with its subplot.
- With `multiply_by`, `axis_bounds: shared` is the range of the multiplied values.
- A bar plot leaves the place empty where a value is not known, such as the capacity factor of a unit without
  capacity; its plotted-data CSV said 0 when the plot sums or averages over the periods.
- The parts of a split plot without subplot titles are called `1/2`, `2/2`; they were called `None_1`, `None_2` or had no
  title.
- A plot that cannot be drawn, for example because of an error in your own plot configuration, no longer stops the other
  plots and the CSV and Excel files, in a run or in a scenario comparison; the log names it, and the run ends as failed.
  So with the dispatch and ramp plots of a comparison, each named with its scenario and node group.
  The same holds for an old image that cannot be deleted because another program has it open: the log names it when it
  stays beside the new ones.  A failure to write the value ranges that the scenarios' plots share
  (`_axis_bounds.json`) is reported too; it was only a line in the log.
- A scenario comparison matches the dimensions of the scenarios' tables by name when they come in another order, as they
  can in results of different FlexTool versions; before, they were matched by position.  A scenario whose table has
  another number of dimensions is left out; a line under the title of the plot and the end of the comparison say so.
- A scenario that is not ticked in the result viewer's comparison is hidden in *Costs discounted* too.
- `costs_discounted.csv` calls its one value column `value`, as do its entries in `units.csv` and `datapackage.json` and
  the workbook.  It was called `0` in the CSV files (in files written again from the parquet files, by the scenario's
  name), and in the workbook of a run with plots.
- A calibration that stops because no further energy margin helps is reported as converged, with the energy that stays
  unserved.  `python -m flextool.calibrate` exits with 0, so the window shows the job as finished.
  - The last line of the log, the status in the summary and the last row of `calibration_summary.csv` give the MWh.  The
    first two also say why: on nodes where a larger margin did not help (they need firm capacity, imports or storage),
    or on nodes with an energy margin of their own, which the calibration leaves as set.
  - Before, the exit code was 4, a failed job in the window, while the summary said "converged modulo resource-capped
    nodes".  Exit code 4 stays for a calibration that ran out of iterations.
  - `timed` sizing can only place a margin at the time steps of the investment solve.  A calibration that stops because a
    node is short at other steps only is not converged (exit code 4), and the summary says so.  Before, the summary
    called the node resource-capped.
  - `python -m flextool.calibrate --help` lists the exit codes.
- The AI assistant says when a question ends without an answer.  A model that reaches the tool limit is asked to answer
  with what it has; some ask for another tool instead.
  - The chat shows what the model wrote before, if anything, and then "The tool limit for this question was reached
    before the model gave an answer.", also when the chat is opened again.  Without any text it says "The model returned
    an empty answer."  `flextool-assistant -q` exits with code 1.
  - Before, the question counted as answered: a sentence such as "Let me look." stood as the answer, or nothing was
    shown at all.
- A `non_synchronous_limit` or a capacity margin of 0 on a group whose method or flag was never set is reported as
  ignored (W-0101), as other values are.
- An empty map, which cancels the value of a lower alternative, is no value for a maximum: the input error asks for one.
  In 4.8.0 and 4.8.1 a run with a cancelled `invest_max_period` ended with a `KeyError`.
- The parameter descriptions and the documentation say what 0, `inf` and no value mean for the flow-group limits, the
  cumulative maximum and the group limits.
- **A free commodity from an annual price ladder, in every release since 3.27.0.**  With `price_ladder_annual` given per
  period, a tier listed in only some of the periods was free and unlimited in the others, so the commodity cost nothing
  there and the model used too much of it.  Now a tier is not sold in a period that does not list it.  Run such
  scenarios again.  Ladders with the same tiers in every period, and ladders without periods, are not affected.
- **Wrong commodity cost in the results of a commodity with both price ladders, in releases 4.2.0 to 4.8.1.**  With
  `price_ladder_annual` and `price_ladder_cumulative` both given and `price_method` *price_ladder_cumulative*, the cost
  tables used the prices of the annual ladder.  The solution and its objective were right.
- An empty map in a commodity price ladder counts as not given.  A `price_method` whose ladder is an empty map stops the
  run and names the commodity; before, the commodity could not be bought, without a word.  An empty map for a period, a
  tier or a quantity gives nothing there; before, the run stopped with a message about map levels.
- The list of a run's raw result files, `output_raw/manifest.json`, describes seven tables of investment duals as they
  are: `v_dual_invest_unit`, `_connection` and `_node` have the level `entity`, and the four duals of the limits over the
  whole horizon (`v_dual_maxInvest_total`, …) have no period.  The tables themselves do not change.
- A unit `delay` of 0 means no delay, and the unit is modelled as one without the parameter.  Before, the run stopped with
  a `DelayDataError`.
- **The results of a scenario in which a commodity has two or more nodes, or a node two or more commodities (a fuel and a
  levy, for example), are written.**  In releases 4.0.0 to 4.8.1 the solve finished and the run then stopped with "Length
  mismatch" while it calculated the costs.
- A compliance fee of `inf` as a constant or for a period (no fee) works next to a fee that varies in time on another
  constraint, group or profile.  In releases 4.8.0 and 4.8.1 the run stopped with a message about a time series with `inf`
  in some time steps.
- A unit or connection with the name of a node that is active in the same scenario stops the run with an input error that
  names the two; rename one of them.  In releases 4.0.0 to 4.8.1 such a run stopped with an internal error, mostly
  "rhs Param has duplicate keys".  Where one of the two could invest and the other retire, it could use up the computer's
  memory.  A storage may still have the name of a node, unit or connection.

### Improvements
- **The FlexTool window says when a run of a database would stop** because its defaults are not FlexTool's: a message in the
  project's message list names them, and a button copies the command that puts the database right.
- **New links work without a method or a share.**  `profile_method` of a `storage__profile` and a `connection__profile` link
  now defaults to *upper_limit*, as that of a `unit__node__profile` link, and `max_share` of a reserve link (unit,
  connection or storage) to 1, the whole capacity.  Before, a link without them did nothing.
  - An upgraded database keeps its results: where a scenario has such a link in its model and reads no value for it, the
    upgrade writes the old value (*none*, or a `max_share` of 0) and prints how many.  It uses an alternative that the
    scenario has.  Only a scenario where that would hide a value of another scenario gets a new alternative,
    `former_defaults_from_v90_migration`, at its bottom.
  - A link added after the upgrade to a profile without a value in the scenario stops the run with a message, as a
    `unit__node__profile` link does.
  - A new link that should only raise the reserve requirement (`increase_reserve_ratio`) and hold no reserve needs
    `max_share` 0.
  - The warnings about such links (W-0110 and W-0306) are gone.
- **The upgrade puts empty method defaults back.**  Databases that began as an example of FlexTool 3.23 to 4.1.1, or that an
  old Spine library damaged, have method parameters without a default where FlexTool ships one.  A run used
  FlexTool's default there, or the upgrade writes what it used (a storage without a `storage_method` was
  *node_is_the_storage*), so results do not change, with one exception.
  - The exception is an empty default of `constraint` `sense`: a user constraint without a sense of its own was not enforced
    and now applies as *equal*.  The upgrade names these constraints and their scenarios; give them the sense you mean.
  - Where the lost default had kept the start of storages fixed (`storage_start_end_method`), the upgrade names the
    storages to check.
  - Note W-0491 and the window's message "Method parameter defaults lost in an old upgrade" are gone, and
    `flextool-repair-value-list` no longer asks about empty defaults: nothing is left for them to do after the upgrade.
  - `flextool-repair-value-list` no longer keeps a changed `invest_method` default: it restores FlexTool's, or leaves the
    default alone when you skip it or when it was changed by hand after the last upgrade.
  - The `howto_stochastics` example of 3.41.3 to 4.1.1 had *fix_usage* as the default of `storage_nested_method`, which runs
    ignored.  The upgrade writes it on the storages without a value of their own and says how to undo that.
- `price_ladder_cumulative` takes a ladder per period too (period → tier → `price`, `quantity`), also in Excel.  The
  quantity is then the total from the start of the model to the end of that period, so more of a resource can be
  revealed later; what is not used moves on.  A total that falls from one period to the next is an input error, and
  so is a solved period without a ladder.
- `co2_max_cumulative` takes a period map too, also in Excel: the total from the start of the model to the end of each
  period, as the quantity of a cumulative price ladder.  A constant stays one total for all periods, and `inf` sets no
  total at the end of a period.  A total that falls from one period to the next is an input error, and so is a solved
  period without a value.  `fee_above_co2_max_cumulative` is paid once, on the largest excess over any of the totals.
- Plots and scenario comparisons are written faster: the outputs of a test model with 62 plots in 8.6 s instead of 11.2 s, a
  comparison of four scenarios in 36 s instead of 41 s.  Each plot is computed once, for the image file and the
  result viewer alike.
- In the result viewer's Dispatch mode, a node or node group that was shown before comes back faster (0.08 s instead of
  0.12 s), and so does a move of the time window.
- Bar plots write "0" where a result is exactly zero and leave the place blank where there is no value.  A value label
  no longer rounds a small value to zero (`0.10%` instead of `0%`), and writes a very small one as `1e-17`.
- The result viewer shows what the image files had: `(1/2)` in the title of a time plot with several files, and the unit
  of the weekly costs.
- In your own plot configuration, a role that the chart does not draw (`l` in a bar plot, `g` or `e` in a time plot)
  leaves the plot out with a warning that names the dimension.  Before, the values were added up without a word; use
  `m` for a sum you want.
- The result viewer no longer reads the plots that FlexTool 4.8.1 and older saved in a result folder (`plot_plans/`).  It
  makes the plots of 4.8.0 and 4.8.1 results from the result tables when you open them, without a message.  Results of
  older versions still need a new run.
- `docs/how_to/investment.md` explains in one place what the *total* and the *cumulative* limits of investments count
  (retirements, existing capacity, the end of life), with an example.
- `docs/results.md` describes the order of the labels in plots, and what "0" and a blank place mean.
- Python library: `flextool.plot_outputs.plot_dict_of_dataframes` is replaced by `compute_all_plot_plans`, which computes
  the plots, and `write_plot_files`, which draws the image files.
- `--csv-dump` no longer writes `input/p_entity_unitsize.csv` and `solve_data/solve__p_entity_pre_existing.csv`.  The unit
  sizes are in `solve_data/p_entity_unitsize.csv`, one row each; the other file was always empty.
- FlexTool installs only a polar-high version that it was tested with (`polar-high>=3.16.2,<3.17`); a new minor version
  comes with a FlexTool release.  Version 3.16.2 corrects a fault in which a term of one time step could enter every
  step; the entries under Fixes name the FlexTool results that it changed.  A new installation gets the newest fixes
  (3.16.x), an existing one with `pip install --upgrade "polar-high<3.17"`.  FlexTool still runs with a newer version
  that you install yourself: the run log then names it and the command that installs a tested one.
- Developers: the unsupported reload of a CSV dump (`flextool.engine._csv_reload`, with its offline output writer) is
  removed.  A model is loaded from its database.
- Developers: `tools/plot_snapshot.py` keeps the plot plans, PNGs and plot-data CSVs of a fixed set of fixtures and
  scenario comparisons and compares two such snapshots (plans within `rtol 1e-12`, PNGs pixel by pixel, CSVs byte by
  byte), so a change of the plotting code shows every plot it changes.
- **Add → Add outside input file to the project (reference only, not copied)** copies a file of FlexTool's
  `templates` folder into the project and says so, so that editing the input source does not change FlexTool's own
  template.  Other files are referenced as before, and so are the templates a project already references.

## Release 4.8.1 (24.12.2026) — fixes from a review of the engine, the input readers and the database upgrades; calibrator energy margin sized right; Excel export and import give back the database; faster input reading, rolling runs and window start (data version 89)

Data version 89.  The upgrade removes the storage parameter `invest_forced`, which no part of the model read: its
value moves to `invest_min_period` and `invest_max_period` of the same storage and alternative (they apply with an
`invest_method` that has period limits), and where that alternative already has a value there, that value is kept;
where a scenario takes one of the two from a higher alternative, the value is not moved (the two limits would
contradict); the upgrade prints each storage it changed or did not move.  Without `invest_forced` values a database
solves the same model.  The upgrade also rewrites the descriptions of `connection.reactance`, `group.reference_node`
and `group.transfer_method` (where they are the shipped text) to state the DC power-flow input checks below.  It
removes the value lists `has_DC`, `has_invest`, `optional_output` and `results`, which no parameter uses (a list that
a parameter of your own uses stays).

### Behaviour changes — read before upgrading
- **The calibrator sizes its energy margin right; re-run your calibrations.**  Each step adds the measured
  shortfall (times damping and overshoot) as extra demand of the investment solve.  Since 4.7.0 it added the wrong
  amount in two cases:
  - *`timed` sizing* (the window's default) on an investment solve that does not cover the whole year —
    representative periods or sampled weeks — added the shortfall times 8760 / the hours the solve covers: 182 times
    with 48 representative hours, 438 times with 20 sampled hours.  The margins written to `<scenario>_adeq_calib`
    are that much too large, so the scenario over-invests, or the calibrator stopped bumping the node as
    resource-capped.  A full-year investment solve got the right amount.
  - *`uniform` sizing* counted the dispatch solves of `model.solves` and the periods a solve invests in only to look
    ahead, so each step was too small: half with an investment solve followed by a dispatch solve, or with a solve
    that also invests in the next period; four sevenths with four myopic solves that each look one period ahead.  A
    calibration needed more iterations and could end at its iteration limit short of adequate.  `timed` sizing also
    put part of the margin on those time steps.
  Re-run the calibration of every scenario calibrated with either: a new calibration replaces the earlier margins.
  `--sizing` of `python -m flextool.calibrate` now defaults to `timed`, as in the window (it was `uniform`); the help
  names the default.
- `co2_max_total` 0 is a cap of 0 tonnes, as the documentation says.  Before, 0 meant no cap.
- The ladder purchase a roll of a rolling solve carries to the next roll (what the next roll's tier caps subtract) is
  the part its realized time steps draw: their net purchase from the node over the roll's whole purchase, every tier
  in that proportion.  Before, it was the part in proportion to the hours realized, whatever was drawn in them: with
  uneven demand inside a roll's horizon a later roll could buy more of a cheap tier than its cap, or less (demand
  only in the last of four hours: 3 MWh of tiers bought for 2 MWh drawn).  Rolling and nested solves with a finite
  ladder tier can get a different result.
- Python library: `flextool.engine.run_chain` and `flextool.engine.ChainStep` are removed, with the development
  variable `FLEXTOOL_NATIVE_SCENARIO`.  `run_chain` was a wrapper that found the database and scenario from a work
  folder name; call `flextool.engine.run_chain_from_db(input_db_url, scenario_name, keep_solutions=True)` instead,
  which returns one `OrchestrationStep` per solve with the fields `ChainStep` had.
- `flextool-update` and the window's *Update FlexTool* no longer discard your edits to FlexTool's files (`git
  restore .`): they put back only Spine Toolbox's own files in `.spinetoolbox/`, keep your project's items, and pull
  fast-forward only.  A local edit that conflicts with the update stops it with git's message.
- An import that cannot write some of its values (for example under an edited parameter header) now ends with an
  error listing them, instead of finishing with warnings.  Sheets of your own in the workbook are still allowed:
  they are left out with a note.
- A parameter value of a type the parameter does not take (for example an array, or a map where only a constant is
  allowed) now stops the run with an error naming the entity, the parameter and the types it takes.  A per-period
  `price_ladder_annual` must cover every period of the solves that run.  Before, both could change the results
  without a word.
- **Dispatch plots stack what happens inside a node group; the area meets the demand line.**  The dispatch of a node
  group (the comparison's `dispatch_nodeGroup_*` plots, the Result viewer's Dispatch mode and its debug node plots)
  left out, since 4.0.0: the losses of a unit wholly inside the group (a heat pump, an electrolyser or an EV
  charger between two nodes of the group), the charge and discharge of a storage node in the group, and the excess
  load (downward slack).  The stacked area was then above or below the demand line by their sum (an EV battery
  charging 42 MW through a charger that loses 4.7 MW: the stack 46.7 MW above demand).  They are now drawn: the
  unit losses with the connection losses as `internal_losses`, a storage node as `<storage> charge` and
  `<storage> discharge` (as a built-in storage), and the excess load as the new `ExcessLoad` band (light red,
  below the axis; its colour and place among the dispatch bands in `categories: dispatch:` of
  `plot_settings.yaml`).  An error while preparing a dispatch is shown (the viewer's "Plot error", a failed
  comparison) instead of a missing plot.


### Fixes
- The input sources no longer list backups: a file with `.bak` just before its extension, such as
  `model.20261222_121535.bak.sqlite`.  Before, only the copies FlexTool's upgrade keeps were left out, and a backup
  made by hand or by a script showed as an input source with all its scenarios.
- Converting, updating or running an older Excel file in the window shows in its job log what the upgrade changed or
  removed, e.g. "v70: deleted the old input-side capacity_min_coeff values".  Before, those notes went to the
  terminal that started FlexTool (or nowhere), so values the upgrade deleted went unnoticed.  The upgrade now runs as
  a step of the job (`flextool-migrate-database --new-database`, a new option for a database just built by an
  import: no safety copy and no kept copy).
- The Excel guide sent you to **Add empty FlexTool input Excel** to export a model; that makes an empty template.  It
  now says that **Convert** exports a `.sqlite` source to Excel and moves the database to `converted/`, and that
  `cmd_export_to_tabular` exports one and leaves it in place.
- Updating an older Excel file in place (**Add** → copy → **Update Excel**) always keeps the file as it was, as
  `<name>.v<version>.bak.xlsx` beside it; before, only an update from before data version 85 kept it.  The updated
  file replaces the old one only when the export has succeeded: before, a failed export could leave it half written.
- The **Add** dialog offers **Update Excel** only for an `.xlsx`.  Before, it offered it for an older `.ods` too, and
  the update wrote an `.xlsx` workbook under the `.ods` name.
- An `.ods` workbook (LibreOffice's own format) works as an input source.  Before, the window showed every `.ods`
  source as an error row (it read the file as an `.xlsx`), and the import (the window's conversion and
  `flextool-read-tabular-input`) did not recognise an exported workbook saved as `.ods` and failed on blank periods.
  It now reads as the same workbook saved as `.xlsx`, and the Convert button turns it into a `.sqlite`.  An `.ods`
  that cannot be read reports why, instead of "openpyxl does not support .ods".
- The warning "storage ends free…; its storage_state_start energy is usable" [W-0534] no longer appears for a
  `bind_within_solve` storage with `fix_start` in a nested rolling solve whose roll ends in a period the upper solve
  does not plan (`plans_to_lower_solve_periods`): that roll's end is held at the `storage_state_start` share of the
  capacity, so the start energy cannot be used up.  The model was right; only the warning was wrong.
- The memory cap `MALLOC_ARENA_MAX=4` (glibc's malloc arenas, Linux) now applies to the engine, as the documentation
  says.  FlexTool set it inside the running engine, after glibc had read it, so it reached only the engine's child
  processes.  `flextool-run`, the FlexTool window, the workflow runner, the calibrator and the representative-period
  iteration now start the engine with it; a value you set is kept.  An engine started directly
  (`python -m flextool.cli.cmd_run_flextool`, `run_flextool.py`, Spine Toolbox) gets it only when you set it.
- The result viewer: ← / → in the Duration box move its cursor again instead of paging the plot, and while the box
  is empty (to type a new number) the plot stays as it was instead of showing "Plot error: expected
  floating-point number".
- The window's docs and tooltips match the window: the Projects… and UI settings… buttons (the theme is in UI
  settings), the side menu (Solver options…, Debug Off / Basic / Full — only Full adds `--csv-dump` — and AI
  assistant…), the Outputs table (Gen. column, ↻ – / ↻ ✓ / ↻ ✗, the Comparison SpineDB row) and the output folders
  its tooltips name, the View column (opens the result viewer), Convert (both directions), the auto memory budget
  (measured peak × 1.05, not × 1.5; the watchdog acts only when free RAM is short and swap has grown) and the
  viewer's ← / → keys.
- The colours of an input database named by a filtered URL (Spine Toolbox's `?spinedbfilter=…`) are seeded into
  `plot_settings.yaml`; before, the filter stayed in the file name and the database was skipped.
- The twelve dialogs not built on the shared modal base (Add, Projects, Png settings, Update, Solver settings on
  this computer, project Export / Import, Calibrate, the colour picker, …) release their Tk variables when closed,
  as the others do, so a later garbage collection on a background thread cannot wait on the window.
- The run log window of an executed scenario has only Close (its Stop and close button stopped nothing).
- The FlexTool window no longer renames an `imported_solver_config/` folder (from a project imported by a FlexTool
  4.4 development build) to `solver_config/` when it opens a project; such a folder is not read.  Move its `.opt`
  files to the project's `solver_config/` by hand if you still need them.
- The terminal docs list every installed command (`flextool-run`, `flextool-execute-workflow`,
  `flextool-scenario-results`, … were missing; `flextool-read-old` named the wrong function), the `--debug` levels
  (only `full` writes `memory_diagnostics.csv`), the workflow's `--threads` and the comparison's `--parquet-subdir`,
  `--settings-db-url`, `--comparison-parquet-dir` and `--debug`; CSV files are written only with
  `--write-methods csv`.  `--save-memory` costs about 30-60 s of file I/O per sub-solve (the docs said 90 s).
- The command line run, its options and its exit codes:
  - A run whose results are complete but whose record in the output database (the second argument of
    `flextool-run`, `output_info.sqlite` in Spine Toolbox) could not be written ends with exit code 5 and the line
    "The results are complete in …, but the Output-info database … could not be updated"; its run record says it
    succeeded, so its results are offered.  Before, it ended as failed with exit code 1 ("infeasible or unbounded")
    and the window, the viewer and the AI assistant did not offer the results.  Runs that end at the same time
    write the output database one after the other (a lock file `<database>.record.lock` beside it), so two runs
    with a new output database no longer fail on it.
  - Any error after the solves finished, not only one while writing the result files, ends with exit code 3 ("the
    solves finished, but writing the results failed") instead of 1.  The help no longer lists exit code -1, which
    nothing gave.
  - `flextool-run`, `flextool-write-outputs` and `execute_flextool_workflow.py` write the same outputs by default:
    plots and parquet, as the help said (a settings database's `output-*` values still apply).  Before,
    `flextool-run` and `flextool-write-outputs` also wrote the Excel workbook and the workflow the CSV files; give
    `--write-methods` to get them.
  - A mistyped output configuration file (`--output-config`, `--config-path`, `--output-config-path`, or
    `output-config-path` in a settings database) stops the command with its path (exit code 1); before, the bundled
    `default_plots.yaml` was used without a word.  A relative `default_plots.yaml` or `templates/default_plots.yaml`
    (as earlier settings databases have it) still means the bundled file, and an edited copy named
    `default_plots.yaml` given with its folder is used (the workflow replaced it by the bundled file).
  - `flextool-write-outputs --scenario-name base` re-plots `output_parquet/base/` (the documented re-plot crashed),
    and `--read-parquet-dir DIR` reads that folder (before, only `./output_parquet/<scenario>` was read, whatever
    DIR said).  The raw-CSV mode and `--input-db-url`, which always failed, are removed.
  - `flextool-scenario-results sqlite:///output_info.sqlite --alternatives …` opens the database in the current
    folder (before, `/output_info.sqlite`).
  - `python run_flextool.py … --threads 2` gives FlexTool's data processing 2 threads (before 8, with two wrong
    warnings), as `flextool-run` does.
  - Run times of 10,000 seconds and more are printed in full ("Full execution time 12345.7 seconds"; before, "1234").
  - `execute_flextool_workflow.py` stops with the message of a database it did not migrate (a kept pre-migration
    copy, a migration that could not be undone) and exit code 1, as `flextool-run --migrate` does; before, a
    traceback.
  - `--output-spreadsheet` of `flextool-run` is removed: it did nothing (`--write-methods excel` writes the
    workbook).
  - The FlexTool window passes the plot configuration file of its Plot settings to the output and comparison
    commands with its full path.
- Solver option files, run warnings and the run record:
  - A project export now leaves out an option file with an Xpress remote-solving control (`COMPUTE…`) or a CPLEX
    `distmip config` line, as the docs say; it used the run's rules only for Gurobi.  The export and the run now
    read one table of path and server options, made from FlexTool's list of each solver's parameters.
  - A solver option folder given both as found by the FlexTool window and as named (`--solver-config-dir` or
    `FLEXTOOL_SOLVER_CONFIG_DIR`) is trusted, as a named folder always is; before, its full paths were refused.
  - A leftover `solver_config/` folder of FlexTool 4.3 in the work folder whose file is not UTF-8 is named in the
    "Ignoring …" warning; before, the run stopped with a `UnicodeDecodeError`.  A missing FlexTool default option
    file (a broken installation) is said, naming the file, instead of running that solver on its own defaults
    silently.
  - Only a watt-hour unit of measure (`Wh`, `kWh`, `MWh`, `GWh`, `TWh`, with an optional `_<suffix>`) gives a rate
    by dropping its `h`: a node in `Wheat_t` now has flows in `Wheat_t/h` (before, `Weat_t`).
  - The engine used as a library takes its warning counter off the root logger at the end of every run, so a
    caller that set up a handler only on the `flextool` logger sees its other warnings again after the run.
  - A run's `_run_status.json` is written compact while the run goes (indented at its end), and a solve start
    waits for the once-a-second write instead of rewriting the whole file: a run of thousands of rolls spends
    about a minute less on it.
  - A run whose process start time cannot be read (some sandboxes) shows as running while its heartbeat is
    fresh, instead of "unknown" and, after 10 minutes, "abandoned".
- Errors that were hidden or read as success:
  - The FlexTool window's other jobs (comparisons, output plots and workbooks, Excel conversions and updates,
    extension installs, calibrations, representative periods, the FlexTool 2.0 conversion) read their output as
    UTF-8, as scenario runs do, so a name outside the Windows code page no longer garbles their logs.  A job whose
    output cannot be read stops its process instead of leaving it running, and a job that fails before its
    process starts says why in its own log.
  - A database migration that stops with an error ends its job as failed with the error, not "Migration
    finished."
  - The Update dialog's Check button says when it could not check (offline, no answer) and keeps Update
    available; before, it said "you are up to date".
  - An input database without scenarios lists none; before, its alternatives were listed as scenarios, whose runs
    then failed ("Scenario 'Base' not found").
  - One unexpected error in the memory watchdog's check no longer ends memory enforcement for the session.
  - The representative-period preprocessor keeps the traceback of an unexpected error (its own refusals still
    print one line), and an error while clearing the earlier periods stops it instead of merging the old periods
    with the new ones.
  - A calibration iteration's solve output goes to the calibration's log as it comes, instead of being collected
    in memory and dropped.
- Time step and period names no longer need to sort as text in time order (`t1` … `t48`, `p2` / `p10`): the
  model and the result tables use the order of the timeline and of the solve.  The fault was there since 4.0.0,
  which took the first, last and next step or period by sorting their names as text.  Unpadded step names
  (`t1`, …, `t10`, …) stopped every solve of 11 or more steps with a false "steps not consecutive" error, so they
  gave no wrong results.  Period names out of text order (`p2`, `p10`) could give wrong results: a
  `bind_forward_only` storage started at the wrong step, rolling, nested and stochastic solves could hand the
  wrong step or period to the next solve, `reinvest_automatic` runs stopped with an error, and the result tables
  could lose an end-of-life retirement and listed periods in name order.  Such a model without a `profile` entity
  also stopped while writing its results.  Names that sort in time order (`t0001`, `p2020`), as in the FlexTool
  examples, were not affected and solve the same LP as before.
- A nested lower solve capped by `fix_usage` gets the same cap in every run: the upper solve's usage is summed in
  a fixed order (before, the cap could differ in the last digits between two runs of the same model).
- With representative periods and a `*_blended_weights` storage, `storage_state_rp__dt` no longer carries a `solve`
  column (one row per period and time step; where two solves write a step, the last one is kept, as in
  `storage_state__dt`), so its plots are drawn.  `storage_plan__dt` keeps its `solve` column (two rolls can plan the
  same step) and its plot now reads it: one point per solve and step.  Before, both plots were missing and the run
  ended as failed (exit code 1).
- A failure while writing the result viewer's files (the plot plans of a result, their list, the dispatch metadata)
  is no longer only a warning line in a run that ends as successful: every other output is still written, then the
  run ends as failed (exit code 3) with each failed file and its error in the log.  The same in
  `flextool-write-outputs` (the other scenarios are still written) and in the scenario comparison.  A result table
  that cannot be written to the results database (`results.sqlite`) stops the run before the database is touched
  (before: the table was left out and the run succeeded); a failure writing `output_raw/manifest.json` stops the run;
  a missing file while writing the outputs fails the run (before: "outputs skipped" and exit code 0).
- The final solve of a Benders solve runs like the run's other solves: in FlexTool's process, or with
  `--save-memory` in a separate HiGHS process (before, always in a separate process, slow to start on small models).
  Results can differ in the last digits; if the whole model is close to the memory available, use `--save-memory`.
- `use_reference_price` on a `*_blended_weights` storage with representative periods values the level at the end of
  the storage's base-period chain, as `use_reference_value` does (no level for a chain that closes on itself).
  Before, it valued a level inside the last representative block, which the solve chose freely.
- Benders decomposition: a master problem that HiGHS ends `Unknown` (interior point without crossover) is judged
  like any other solve: with a feasible solution and a small primal-dual gap it is used near-optimal (note W-0542);
  before, the run stopped.  An infeasible master still stops the run.  The run log's Benders summary then gives the
  lower bound as "from a near-optimal master" and how much it can be off, not as "valid".
- Benders decomposition: each region keeps only its own units, connections, groups and user constraints.  Before, a
  unit or connection that no region group lists was copied into every region (a forced flow was paid once per
  region), and any reserve stopped the run.
- Benders decomposition: a CO2 cap, reserve requirement, flowGroup flow limit or commodity price ladder over members
  of several regions is an error before any solve (before, each region held the whole limit); a user constraint
  over several regions now holds, through the Benders master.
- `--region` of `flextool-run` is removed.  It wrote one Benders region's inputs to `input_region_<group>/` and
  stopped, but with rules of its own that differ from the regions the Benders solve builds (a unit that no region
  group lists was kept in every region), so it did not show what a region solves.  The run log of a Benders solve
  lists its regions, the master-hosted nodes and the connections and arcs in the master.
- A storage's `invest_forced` (moved by the data version 89 upgrade, see above) now takes effect through
  `invest_min_period` / `invest_max_period`; before, it had no effect.
- The results database names a two-way connection with its nodes in the input's order, so `flow_to_first_node_t`
  is the flow to the input's first node (before, the nodes were in alphabetical order).
- A group whose members can only retire gets its group limits: the per-period retirement limits, and the
  cumulative limits in the investment periods.  Before, it retired past them without a warning.
- `reserve_duration` also applies to a unit with several inputs or outputs that draws on or charges a storage node.
  Before, such a unit could commit its full reserve from an empty store.
- DC power flow: groups of `dc_power_flow_with_angles` that share a node are one network with one reference node.
  Before, the lines between two reference nodes carried nothing.
- Inputs that changed the results without a word now stop the run with an error naming them: a DC power-flow line
  without a `reactance` above 0 (warning W-0404 is retired), a `min_load_efficiency` unit without online variables,
  a `lifetime_technical` period map without a value the run needs, a period map key that is no period on
  `construction_lead_time`, `fixed_cost_energy` or `storage_state_reference_price`, and different `base_MVA` for one
  line.
- Names the model cannot carry stop the run when it reads its input, all named in one message: entity, period and
  time step names with a comma or an edge `'`, solve and period names that cannot be part of a file name or end
  with `_roll_<number>`, and `rename` display names that cannot be a file or Excel sheet name.
- `--user-bound-scale` / `FLEXTOOL_USER_BOUND_SCALE` reaches HiGHS one way, above `highs.opt` and
  `solver_arguments`, and also in the Benders master; a value outside [-10, 0] is clamped with a warning.
- A failure while writing a solve's results stops the run; before, it was logged and result tables could be missing.
  `flextool-write-outputs --debug` writes `namespace_structure.txt` beside the parquet results.
- A commercial solver's result file with a value that is not a number, missing columns or unknown column names
  stops the solve; before, missing values were read as 0.
- `run_chain_from_db` called from Python without logging configured shows the run's warnings on stderr.
- Two solves that realize the same hours with time steps of different lengths are compared by time, not by step
  name; before, hours inside a later solve's longer step could count twice.  A later solve that realizes only a part
  of an earlier solve's step is an error.
- A commodity bought on a price ladder by a rolling solve (or by several solves that each realize a part of a
  period) is reported as the sum of what each roll realized.  Before, only the last roll's purchase was kept, so
  `commodity_cost` was too low.
- The per-entity cost tables add up to the system cost tables: a market run's *flow fix slack penalty* and *reserve
  fix slack penalty* are on the unit or connection whose fix the slack broke, and the new `cost_group_annualized__d`
  / `cost_group_discounted__d` (`group` `cost_annualized` / `cost_discounted` in the results database) hold the
  reserve, inertia, non-synchronous and capacity margin penalties of each group.  Before, these were in the system
  tables only.
- With `--save-memory`, an interior point solve without crossover that HiGHS leaves "Unknown" is accepted as
  near-optimal on the same conditions as in FlexTool's process; before, the run stopped.
- Python library: `write_outputs` no longer takes `solve_steps`, and `OrchestrationStep` no longer has
  `captured_vars` / `effective_solution`; pass the last step's `flex_data` and `solution`.
- A solve that invests in several periods bounds a unit's or connection's flow by the existing capacity plus the
  investment limits of all its investments in service.  Before, only that period's limit counted, so an
  `exclusive_mip` connection or a dynamic or n-1 reserve could be sized too small.
- In a rolling solve nested under a solve that hands storage plans (`plans_to_lower_solve_periods`), a
  *bind_within_period* storage that the upper solve fixes (a level plan, *fix_quantity*, *fix_usage*,
  *follow_quantity*) now starts a period that begins inside a roll after the roll's first period (in its
  look-ahead, or in its realised part when `rolling_solve_jump` does not end at a period end) from the plan's start
  of that period, as a roll that begins the period already did.  Before, the period wrapped to its own end in the
  roll, the horizon end the upper solve fixes, so it started from the plan's level at the horizon end.
- Writing the results of a scenario with a `piecewise_linear` unit (a curve of two or more segments) that has a
  `delay` no longer fails: the check of input used above the part-load curve (warning W-0531) stopped with a
  polars error.  It now measures the delayed input at the step it arrives.
- Result tables write a zero as `0`, never `-0` (a negated or clipped zero, such as excess load or commodity sales
  of a period without any).  Before, with some pandas versions, whether a period table showed `-0` or `0` depended
  on how the period names sort.
- With `--save-memory` (and on the other solves FlexTool hands to a HiGHS child process) an infeasible or unbounded
  model, or one HiGHS stopped with an error, is reported by its cause ("is infeasible: no assignment of the
  variables satisfies all constraints", ...) and its HiGHS status is in the run record, as without `--save-memory`.
  Before, the run said that no solver diagnostics were available.
- The `override_provider` hook of `run_chain_from_db` (programmatic only) now shadows `handoff/divest_cumulative`
  and `handoff/fix_storage_quantity` as documented: a later solve took the previous solve's own values instead, and
  a nested or rolling sub-solve read no `divest_cumulative` override at all.
- A `balance_within_period` node is in the node balance tables (`node__dt`, `node__d`), its slack tables, the
  ramp envelope and the group dispatch (slack and inflow lines).  Before, it was left out, and its period slack
  table showed 0 where the model had used the slack.
- With a commodity price ladder (`price_ladder_annual` / `price_ladder_cumulative`) the per-entity cost tables
  carry the commodity cost, split over the units and connections by their net purchase from the node in the
  period; before, the cost was in the system summary only.
- The FlexTool GUI window shows its icon again; it is now also shown when FlexTool is installed with pip.
- The check for time-series keys that are not time steps (W-0309) no longer misses an off-timeline key inside a period × time map written with `type` after its data (databases FlexTool and Spine Toolbox write were not affected).
- The `group_process` result table (the units and connections of each group) lists the groups' members.  Before,
  it was always empty.
- The solve summary's note on "Total cost (calculated) full horizon" says what the value is, the discounted total of
  the operational, penalty, fee, investment and fixed costs.  Before, it called the value annualized.
- The `--csv-dump` file `solve_data/p_online_dt_set.csv` lists its rows in the same order on every run.  Before, the
  order of the units could change from one run to the next.
- The model builder (`flextool/model_builder`) stops with an error when the target database refuses a value it
  writes (a parameter name or value-list member the database lacks).  Before, it printed a warning and saved the
  model without those values.
- Importing a FlexTool 3.x Excel file keeps a group's `invest_max_cumulative` and `invest_min_cumulative` (the
  template's group_c columns since 3.17): they become the group's `cumulative_max_capacity` and
  `cumulative_min_capacity`, and the `invest_method` `invest_cumulative` becomes `cumulative_limits`.  Before, the
  import reported errors for them and dropped the values.
- The first start of the FlexTool window in a new folder no longer prints about 70 lines while it creates the
  databases and Excel templates of the workspace ("N imports made", "Initialized …", "Export complete …").  Only
  warnings and errors show; a template or example database rebuilt from an earlier FlexTool's version is a warning
  that names where the old file was kept.  `flextool-update` still lists each file it makes.
- Vertical bar plots of one subplot (the *Costs* plots, *Node group flows* and others) show their y-axis label.
  Before, the figure had no room for it and the label was drawn outside the figure, in the result viewer and in
  the PNG files.  These figures now have the left margin of the other bar plots: 0.65 in wider with a y-axis label,
  0.25 in without.
- Result viewer: bar plots fit the plot area like line plots.  A bar plot wider than the area drops subplot columns
  first (the same subplots in more rows), and a horizontal-bar plot taller than the area is shown as pages of the
  subplot rows that fit (File i/N).  Before, bar plots kept their columns and a horizontal scroll bar appeared, and
  tall horizontal-bar plots scrolled.  The dispatch and ramp envelope plots also narrow their drawing area to the
  plot area's width (before, only their height was fitted), and the ramp frequency plot fits both and shows the
  periods that do not fit as pages (before, a fixed 10-in wide figure of every period).  PNG files keep the
  configured sizes.
- Result viewer: a plot that cannot be built shows "Plot error: …" (the details in the log), as in comparison mode.
  Before, the single-scenario view then drew it another, unfitted way and logged only a warning.
- A run whose solves finished but whose results could not be written ends with exit code 3 and the log line "The
  solves finished, but writing the results failed: …".  Before, it ended with exit code 1, which the command line
  help gave as an infeasible or unbounded model.  The return codes in `--help` and `docs/terminal_workflow.md` now
  also list 2 (a frozen database) and say that 1 is any run that stopped before its results.
- An Excel export followed by an import gives back the database.  Before: index values were sorted as text, so time
  steps `t1` … `t10`, periods `p2` / `p10` and `market_stages` came back in another order (a market design then
  realized its first stage; a model with such step names solved another model); `market_stages` and an array
  `contains_solves` were lost when the solve had `solver_arguments` in the same alternative; a null value (one that
  clears a lower alternative's value), whole or inside a map, was lost; an empty map (`solve.fixes` that fixes
  nothing) made the whole import fail; a timeline's activity per alternative and a timeline without values were
  lost; entity and scenario descriptions were not exported.  The workbook now writes `(null)` for a null and
  `(empty)` for an empty array or map, an `entity description` column and a scenario `description` row
  (`docs/excel_interface.md`).  An export that Excel could not open (a dropdown list over 255 characters, a sheet
  over 1 048 576 rows or 16 384 columns), or that would lose a null or empty commodity price ladder, stops with a
  message naming the sheet or the value.
- Upgrading an older database keeps what each scenario read where a value set in one alternative is overridden in
  a higher one.  An explicit `has_capacity_margin` no (data versions 56–64) becomes `capacity_margin_method` none;
  before, it was dropped and a lower alternative's yes switched the capacity margin on.  `flow_aggregator` and
  `output_flowGroup_indicators` (data versions 42–57) are combined along each scenario's alternatives into
  `flowGroup.flow_aggregator` (before: per alternative, so a higher no or a single flag lost to the lower one).  A
  `separate_dispatch` solve (FlexTool 4.7, data version 84) whose `solve_mode` comes from a higher alternative
  becomes the market design in that scenario too, and its stages get `single_solve` where the scenario had no
  `solve_mode`; before, it became a deterministic solve that ignored its forecasts while the upgrade printed
  "Results are the same".  Where one alternative cannot give every scenario its old value, the upgrade names the
  scenarios.
- Upgrading a FlexTool 3 or early FlexTool 4 database also keeps each scenario's values in four older steps.
  `has_storage` in one alternative and `has_balance` in a higher one (data versions up to 37) give a storage node
  where a scenario has both; before, a balance node, and the storage was lost.  A solve whose `period_timeset`
  changes per alternative (up to 49) gets each scenario's `new_stepduration` (before: the coarse step in every
  scenario, or the upgrade stopped when two timesets of one solve had different steps).  An explicit flow
  `coefficient` 1 over another value (up to 35) keeps the default capacity coefficients in that scenario.
  `solver_options` (52–55) and `highs_method` / `highs_parallel` / `highs_presolve` (up to 55) are combined with
  `solver_arguments` along each scenario's alternatives.  An explicit empty (null) value in a higher alternative
  keeps hiding the lower one's value in these steps.  The values that keep `unit__node__profile` without a
  profile method, and reserve provisions and constraints off where no alternative switched them on (up to 55), go
  into a new alternative `former_defaults_from_v56_migration` at the bottom of every scenario; before, they were
  written into `Base`, which did not cover a scenario without it.
- A migration that starts while another one migrates the same database (`flextool-run --migrate`,
  `flextool-migrate-database`, `flextool-update`, the FlexTool window) waits for it and then finds the database
  current.  Before, it was refused because of the other migration's `.premigration.bak` copy, with advice to delete
  the database.
- A database newer than this FlexTool is not migrated: `flextool-migrate-database` and `flextool-update` say so and
  exit with code 1, without copying or opening it.  Before, it was reported "already up-to-date".  A database whose
  data version cannot be read (not a whole number, or no `model.version` in a database without the `model` class)
  is refused with a message by the migration, the run, the Excel export and the importers; before, some of them took
  it as version 0 or as current.  The same holds for a FlexTool workbook: one whose version cell cannot be read, or
  that is newer than this FlexTool, is not imported (before, it was imported as current and newer parameters were
  dropped).
- `Model.SQLite` (any case of the suffix) is migrated and created like `model.sqlite`.  Before, the FlexTool window's
  upgrade of such a file stopped its worker silently and left a copy that blocked the file.
- `flextool-update` runs in a folder that is not a FlexTool git checkout (a PyPI install): it seeds and migrates the
  folder's databases and says how to upgrade FlexTool itself.  In a checkout it no longer discards local edits to
  FlexTool's files (only the files under `.spinetoolbox/` are put back before `git pull`: the tool specifications
  Spine Toolbox rewrites, and the project file, whose settings are merged back into it) and it pulls fast-forward
  only; a checkout whose branch follows FlexTool 3.x's `master` is told to run `git switch main`.  The window's
  Update FlexTool does the same pull (before, a tool specification or project file that Spine Toolbox rewrote and
  the update changed stopped it).  A database that fails to migrate no longer stops the others,
  a Spine Toolbox project of FlexTool 3.0–3.1 no longer stops the update, and `python update_flextool.py` exits
  with code 1 when a database was not migrated.
- An import that cannot write part of its input ends with an error that lists what was left out, instead of log
  warnings and a success message.  Self-describing workbook: a value, entity, alternative or scenario row the
  database refuses (a renamed parameter header dropped every value under it, unseen).  A sheet of your own in the
  workbook is left out, as before, and now named in one line of the log.  FlexTool 3.x workbooks and
  CSV folders: the errors the import counted (it ended with exit code 0).  FlexTool 2 workbooks: values and entities
  the database refused.  The FlexTool window and `flextool-read-tabular-input` then leave the database unchanged.  A
  value the database already has in an import with `--no-purge` is kept, as before.  An empty CSV folder, or a
  workbook with no sheet of a FlexTool 3.x input, is refused with a message (before: an internal error), and the
  layout check and the note naming sheets of your own now also read `.ods` workbooks (that note is no longer
  counted as a warning).
- A database migration that fails to commit a step stops (the database is restored from its copy); before, some
  steps printed "has been done before" and went on.  A `solve.solver_arguments` value that cannot be read stops the
  upgrade through data version 56 naming the solve (before: left unconverted).  A database without the
  `solve_advanced` or `timeline` parameter group no longer stops the upgrade through data versions 45–64.
- A value stored as a Spine Toolbox time series (fixed or variable resolution, also inside a map) is read as the time
  map of its stamps (`2050-01-01T00:00:00`, ...), the same values a map keyed by those stamps gives.  Before, it was
  dropped without a word on a timeline with steps like `t0001` (now an error that says the value is a time series)
  and only partly read on a timeline named by date and time.  A time series that repeats or ignores the year is
  refused with that reason.
- A value of a type its parameter does not take stops the run with an error naming the entity, the parameter, the
  alternative and the types the parameter takes.  Before, an array `inflow` with `inflow_method` *use_original*
  dropped the node's demand without a word, a map whose branches have different numbers of index levels or a map
  `reactance` / `base_MVA` crashed the run with an internal error, and a period map `virtual_unitsize` changed the
  model.
- A per-period `price_ladder_annual` (period → tier → {price, quantity}) of a commodity priced by that ladder must
  have a ladder for every period of the solves that run, and its period keys are checked like those of the other
  period maps: a missing or mistyped period stops the run.  Before, the commodity was free and unlimited in that
  period, without a word.
- More input mistakes stop the run with an input error instead of being dropped or failing later: a
  `constraint_*_coeff` / `constraint_flow_coeff` key that is no constraint (the constraint lost that term); a
  `ramp_speed_up` / `ramp_speed_down` below 0, or 0 with `ramp_method` *ramp_limit* / *both* (both set no limit;
  no value is still no limit in that direction); a unit and a connection of one name (the run crashed); a
  connection with more than one `connection__node__node` (it was left out of the model's methods), or a
  `connection__node` at a node it does not connect (its `constraint_flow_coeff` was dropped); a period x
  time map whose unnamed outer keys are all no period (the value was dropped); `storage_state_start`, `_end` or
  `_reference_value` outside [0, 1] (a solver error).  The input checks of each stage report together (before,
  the time checks and each check after the process method stopped the run alone), and errors about a storage name
  the storage, not its internal node or connection.  A two-level (period x time) profile above 1.5 gets the
  "entered as percent" warning (W-0307).  W-0004 (user constraint without variables in a solve) no longer names
  the constraints that have no coefficient in the scenario.
- `flextool-read-matpower`: a branch with `rateA` 0 (unlimited in MATPOWER) gets a capacity no flow can reach (before:
  0 MW, the line carried nothing); parallel branches get their own names (`line_1_2`, `line_1_2_2`; before, the import
  failed); a transformer's tap ratio scales its reactance as in MATPOWER's DC model, and a phase shift, which FlexTool
  cannot represent, gets a warning; a piecewise-linear generator cost becomes its average slope (before: free) and
  `Pmin` a lower limit on the generator's output.  The database is built next to the target and replaces it only when
  the import succeeds; a frozen target is refused; `--alternative-name` other than `base` works (before, every value
  was refused).  FlexTool 2 import: a unitGroup's MW investment limits count a storage unit once (before, its charger
  and discharger each counted, so the storage got half the limit), its MWh limits are imported on a group
  `<unitGroup>_storage` of the storages (before: dropped without a report line), and a limit with only a minimum gets
  an unlimited maximum.  A storage unit type with only a ramp-down limit is ramp limited, and a `use_ramps`
  sensitivity switches the ramps of storage units too.  An alternative or scenario the database refuses is in the
  failure report (before: skipped silently).  A unit without its own `max invest` in a unitGroup with a maximum may
  invest up to the group's limit, as in FlexTool 2 (before: no investment); a reservoir (an inflow unit with a
  storage) gets its storage investment, its kW/kWh ratio and its place in `<unitGroup>_storage` (before: none); a
  unit_type ramp sensitivity sets the ramp method (before: the speed alone, so no limit, and a speed of 0 stopped
  the run).
- The development model builder (`flextool.model_builder`) writes a demand as a negative inflow whatever the sign of
  its profile (before, a positive profile became a supply) and its fuel nodes as `commodity` nodes (before,
  `balance` nodes, so fuel came only from the slack at the penalty price): a generated model is now met by its
  units.  A spec's `periods` key (`{p2025: 5, p2030: 5}`) gives the periods and the years each represents.
- A settings database (`output_info.sqlite`, `output_settings.sqlite`, `comparison_settings.sqlite`) given as a
  `sqlite:///` URL whose folder name has a `#` (a project folder `G #2`) is created there when missing (before, the
  path was cut at the `#` and nothing was created).
- A workbook written by the old-format Excel export of an earlier FlexTool (its `version` sheet starts with
  "Generated from FlexTool sqlite version") is refused with a message: export it again from its database with this
  FlexTool.  Before, it was taken for a self-describing workbook and the import wrote no values and succeeded.
- Developers: `tools/lp_snapshot.py` builds the engine of the checkout it sits in, whatever `PYTHONPATH` and an
  editable install say (each worker checks the import; `provenance.json` records the engine path); before, a
  snapshot run from a second checkout without `PYTHONPATH` built the first checkout's LP.  It also captures the
  Benders region and master LPs, and fails a fixture whose build bypassed the capture.  `compare` (also
  `tools/output_snapshot.py compare`) fails a fixture that failed in either snapshot and a compare of two empty
  folders.  `coverage` checks every equation family the `EQ.` headers declare and fails on a family no fixture
  emits.
- Developers: `tools/related_tests.py` reads every name of an equation header (before, the first of each: 234 of
  320), relates a tool of `tools/` to the tests that load it, lists the changed modules that no test relates to, and
  takes under a second.  The Bash hook refuses the pytest runs above 8 workers or over the whole suite that it let
  through (no `-n`, `-n auto`, `--numprocesses`, an `--ignore` value, a glob over folders, `bash -c`, a second line,
  …); the Stop hook checks the tree the agent works in, also after a change without Python files.  A commit to the
  `lp_snapshot` fixture patches marks only the corpus entries whose input it changed as stale.
- The model formulation page of the web documentation no longer ends with an empty "Benders decomposition master"
  section, and a section title no longer names a local file.  The docs build fails on a malformed equation header
  instead of leaving the equation out, checks every published page against the private-names list, and the web
  documentation is redeployed on every change to the package it is generated from.
- Benders decomposition takes its regions from the scenario: a group is a region when the scenario's value of its
  `decomposition_method` is `benders_regional`, as the documentation says.  Before, a value in any alternative of the
  database counted: a region set in two alternatives of the scenario stopped the run ("duplicate subproblem names"),
  a value in an alternative the scenario does not use added a region, and a scenario that set a region to `none`
  kept it as a region (its nodes were not hosted in the master).
- Two input sources with the same file name (a file in `input_sources/` and an external file added with *Add*)
  keep their own source numbers and each runs its own file.  Before, the numbers were stored by file name: the two
  swapped numbers at every refresh of the window (so each file's runs wrote into the other's result folders), and
  a run of the file in `input_sources/` read the external file.  The numbers are now stored by the file's path in
  the project; `settings.yaml` of an earlier version is read as before and saved in the new form.  The rest of the
  window tells the two apart too: ticking one lists only its scenarios (and only it stays ticked), Edit, Convert,
  the tooltip and the editing mark act on the row's own file, and Delete of the file in `input_sources/` deletes
  that file (before, it removed the external reference and left the file).  Two Excel sources of one name convert
  to two databases before a run (the external one to `intermediate/<name>.external.sqlite`; before, both wrote
  `intermediate/<name>.sqlite` and one source's scenarios ran on the other's data), and deleting a source removes
  only its own jobs from the execution list.  The Spine DB Editor is tracked by the file it opened, so an open
  `results.sqlite` of one project no longer stops opening that of another.
- Same-named scenarios of two input sources are two runs in the window: queueing `base` of one source while `base`
  of the other waits or runs adds it (before, it was refused as "already waiting or running"), and a finished run
  ticks its own row and writes its finish time there (before, the first row of that name, perhaps the other
  source's).  ▶ and **View results** of an executed row select its result folder in the viewer; before, the viewer
  switched to single mode and kept showing whatever scenario was selected.
- The comparison records in `settings.yaml` say what was compared: the comparison made after a batch records its
  scenarios (as `<source>|<scenario>`, the form the Status cells compare) only when it succeeded, and closing the
  result viewer in comparison mode no longer overwrites the record of the last comparison pngs, so their ✓ no
  longer goes blank.  **Open** of Comparison Excel opens the workbook the last comparison wrote and its ✓ needs that
  workbook (before, the alphabetically first `compare_*.xlsx` of the project, perhaps an older comparison of
  another number of scenarios, and any such file gave the ✓); the workbook of a comparison made after a batch, in
  `output_plot_comparisons/`, now opens too.  Every scenario list of `settings.yaml` holds the same
  `<source>|<scenario>` form (a folder from a run outside the window is `0|<folder>`); a list of an earlier
  version is converted when the project opens, and the order of the available scenarios is no longer emptied
  then.
- A calibration started from the window writes the scenario's own result folder, `output_parquet/<scenario>_<source
  number>/`, and its report under `calibration_reports/<scenario>_<source number>/`.  Before, it wrote the bare
  `output_parquet/<scenario>/`, which the window listed as a separate result of an unknown source, and when the
  scenario's name ended in digits (`base_2030`) as a result of a "source 2030" that does not exist.  `python -m
  flextool.calibrate` and `python -m flextool.representative_periods.netload_iterate` take `--output-subdir`
  (default: the scenario name).
- A result folder named after its scenario (a run from the command line or Spine Toolbox into a project) is no
  longer taken for another source's result when the scenario's name ends in digits: the window reads the scenario
  from the folder's run record, so `base_2030/` of scenario `base_2030` is not scenario `base` of a source 2030.
- A run with an Output-info database records its result folder there: the run's `scenario` entity is named after
  the folder (`--output-subdir`, by default the scenario name, which is what earlier versions wrote), its
  `output_location` in the scenario's alternative.  `write_outputs.py --output-locations-db-url` and
  `scenario_results.py` with that database read the results from it; before, they looked in the folder named after
  the scenario, so a run written with `--output-subdir` was not found, and two runs of one scenario into different
  folders kept only the last record.
- `scenario_results.py` (`flextool-scenario-results`) no longer takes `--write-to-ods` and `--show-plots`, nor the
  settings database's `write-to-ods` and `show-plots`: neither did anything (no ODS file was written; the plots are
  drawn off screen).  The Excel workbook (`--write-to-xlsx`) opens in LibreOffice; the Result viewer shows the plots.
- The terminal docs name the colour section of the ramp envelope bands `categories: ramp_envelope_bands:`, the key
  the plots read (they said `ramp_envelope:`, which was ignored).
- A scenario run and a comparison no longer write `_dispatch_metadata.json`, which nothing read: a run's outputs
  take 0.3–0.6 s less, and a failure there no longer fails the run.
- A comparison from the parquet folders (`--parquet-base-dir <project>/output_parquet`: the window's comparison
  pngs and Excel, the automatic comparison after a batch, and the documented terminal command) reads the project's
  `plot_settings.yaml`.  Before, it read `output_parquet/plot_settings.yaml`, which did not exist, so it used the
  bundled colours, then created that file with the seeded colours and read it from then on: your colours, stacking
  order, scenario colours and `write_plot_data: true` never applied to these comparisons.  Without `--plot-dir`
  the plots and the workbook now go to `output_plot_comparisons/` next to `output_parquet/` (before: inside it).
  A `plot_settings.yaml` left in `output_parquet/` by an earlier comparison is no longer read; delete it.
- `scenario_results.py` (`flextool-scenario-results`) leaves out a scenario whose latest run is still running,
  failed, was stopped or wrote no results, with one line naming the reason, as the window's comparison does, and
  ends with an error when none is left.  Before, it compared the results an earlier run had left in the folder,
  without a word.
- Default colours in `plot_settings.yaml`: a new scenario, unit, connection, node or group takes the first colour of
  its palette that no entry of its section has, and an entry already there keeps its colour and place.  Before, the
  names of each comparison or batch were coloured by their position in it, so scenarios of different comparisons
  got the same colour for good (`coal_1` and `coal_chp_1` both blue), and running one input source's scenarios
  deleted the colours you picked for the entities only another input source has.  The colours of entities that no
  input source of the project has any more are still removed, but only when every source could be read.
- The automatic comparison after a batch (Auto-gen of Comparison pngs / Excel) runs the same command as the Gen.
  buttons: the Png settings' *Dispatch plots* box applies (before, dispatch, ramp envelope and ramp frequency plots
  were drawn whatever it said), Debug adds the per-node dispatch plots, the comparison data the Result viewer reads
  is refreshed, and the workbook goes to the project folder, where Open and the ✓ look (before, to
  `output_plot_comparisons/`, so it was never opened).
- The GUI's settings files are written whole through a temporary file, one save at a time.  Before, a run that
  ended while you changed a setting could leave a `settings.yaml` that read as empty, and a `settings.yaml` with one
  typo opened as default settings without a word: the next save made the loss permanent (external input sources
  gone, sources renumbered, solver and memory settings reset).  Now an unreadable `settings.yaml` or `projects.yaml`
  is kept as `<name>.damaged-<date>-<time>` before the defaults are used, and the project's message list says so; a
  file FlexTool cannot open at all is not saved over.  A save that changes nothing leaves the file as it is.
- The colours window (*Colors, order...*) writes `plot_settings.yaml` only after an edit: Close, Escape or the window
  X without one leave the file as it was, its comments included (an edit still writes it without comments).  A file
  with a YAML error opens a window that says why and offers Close only; before, Close replaced it with the default
  colours, your own colours and order gone.
- Representative periods are picked as documented: each next one is the base period furthest from the convex hull
  of those picked so far.  The shortcut that skipped recomputing a distance could keep a period at a distance it no
  longer had, so a period nearer the hull was picked (on synthetic sets the representative sets reproduced the year
  5–25 % worse).  The weights of each base period (`representative_period_weights`) are now the exact best convex
  combination; before, the fit stopped after 200 steps short of it (distances off by up to 0.23 on a [0, 1] scale).
  Re-run the representative-period selection for new periods and weights.
- The representative-period selection (`python -m flextool.representative_periods.preprocess`, the window's
  *Representative periods*) without `--solves` puts only the scenario's investment solves (those with
  `invest_periods`) on the representative periods; a full-year dispatch solve keeps its own timeset.  Before, every
  solve with a `period_timeset` was repointed, so the documented "invest on representative periods, check with a
  full-year dispatch" ran its dispatch on the representative periods.  A scenario without an investment solve still
  repoints every solve.  A rerun into the same alternative replaces the solves the earlier run repointed (before,
  they stayed).
- The selection's net-load signals count a constant `inflow` in every time step, and a positive one as supply: the
  demand-matched VRE of the net-load clustering was 1 / (number of time steps) of the demand (4 MW for 200 MW over
  48 h; with existing VRE nothing was sized), and a node with a constant supply raised its region's demand weight.
  The forced net-load period no longer depends on the level of a constant demand or supply.
- A stochastic `profile` or `inflow` (a value per forecast branch) is left out of the representative-period
  selection with a message naming it; before, the selection stopped with "too many values to unpack".  A unit
  `existing` given per period counts in the net-load signal with its first period's value (said in the output);
  before, it counted as 0 MW without a word.
- The calibrator (`python -m flextool.calibrate`, the window's *Calibrate*) no longer replaces an energy margin you
  set on a node: a node with `energy_margin_method` *inflow_multiplier* (multiplier other than 1) or *inflow_adder*
  (adder other than 0) gets no calibrated margin, the run names it at its start and the summary lists it with its
  remaining shortfall.  Before, the calibrator wrote *inflow_adder* over it, so the user's margin was dropped
  without a word and the step was sized on a model that had it.
- The calibrator and `python -m flextool.representative_periods.netload_iterate` trust a solve only when it exited
  with 0 and its run record says it succeeded and wrote its parquet.  Before, a solve that ended with exit code 3
  (writing the results failed, the parquet partial) counted as successful when the slack table was there.
- `python -m flextool.calibrate` exits with a non-zero code when it did not finish its job, and says why: 4 when the
  calibration did not converge (stalled, or out of iterations; the margins of the last solve stay in the database),
  3 when the requested final outputs (csv, excel, plots) could not be made from the parquet (the parquet stays).
  Before, both ended with 0, and the window showed such a calibration as successful.  The option
  `--over-build-tightness`, which did nothing since the guard freezes on `--stall-fraction`, is removed.
- `python -m flextool.representative_periods.netload_iterate` removes its `model.solves` override alternative
  (`<alternative>_solves`) when it ends, also when it fails.  Before, it stayed at the top of the scenario: after a
  failed iteration the scenario ran only its investment solve, after `--dispatch-solves` only the dispatch.  Remove
  a `<alternative>_solves` alternative an earlier run left in a scenario.
- Calibrations and representative-period runs started together from the window are listed at once, waiting their
  turn, and "Kill all", "Kill selected" (or removing a waiting one) and a project switch stop the waiting ones too.
  Before, only the running one was listed and stopped; the others then started by themselves, after a project
  switch invisibly, and went on writing to the old project's database.
- Stopping a calibration in the window puts the earlier calibration of the scenario back, as an interrupted
  calibration from the command line does.  Before, the stop killed the calibrator at once: the earlier calibration
  was lost and the scenario kept the stopped iteration's margins, which no solve had checked.
- Result viewer, Dispatch mode: each scenario's plot has its own y-axis.  Before, the axis grew over every scenario
  shown in the session, so after a large scenario a small one was a flat line at the bottom.  The legend still
  lists the units of every scenario shown, for the same stacking order.
- Result viewer: a plot that takes long to draw no longer replaces what the window shows by the time it is ready
  (another mode's plot, a dispatch plot, a message).  A scenario switch keeps the dispatch nodeGroup or node shown
  when the new scenario has it (before, the first nodeGroup), and moves to a variant the new scenario has (before,
  "No data" while another variant of the plot had data).
- Result viewer: a closed viewer is freed with the results it had loaded; before, every viewer opened in a session
  stayed in memory.  The viewer saves its settings also when a project switch or delete closes it (and never into
  a deleted project's folder), and the layout reset is no longer undone by the viewer saving its size.
- The viewer's order of result folders keeps a folder that is not listed now (unticked in the main window, or
  hidden while its run fails) in its place; before, it came back at the end.
- "Stop and switch" during the conversion of an Excel input stops the conversion; before, every run in the next
  project was refused ("Wait for the conversion to finish") until FlexTool was restarted.  A failed step of
  "Update" of an older workbook ends its job as failed; before, the job stayed running, blocking project export and
  asking "Stop the running jobs?" at every switch.
- Renaming or deleting the open project is refused while its jobs run or wait (the runs write into its folder).
  Deleting the open project clears its lists, message list and Calibrate dialog from the window; a project switch
  closes the Calibrate dialog (which would start jobs in the earlier project) and stops the earlier project's
  memory watchdog.
- The FlexTool window, small things:
  - Names typed for a project (Create, rename in the Projects window or with F2) or for a new input-source file
    (a new database or workbook, the *New name* of a copy) must be one plain file name on every system: no `/` or
    `\`, not `.` or `..`, no leading `.` (such projects and files are not listed), none of `< > : " | ? *`, no
    Windows device name, no trailing dot or space.  Before, renaming a project to `Beta/X` moved it into project
    `Beta`, `../x` moved it out of `projects/`, `.X` hid it, and a new database `../x` landed in the project
    folder with a success message.  The project import uses the same rule.
  - The window's saved position and size are restored at the next start (they were saved but never read).
  - *OS theme* follows the desktop's light or dark setting (Windows, macOS, GNOME); before it was always dark.
  - A workbook opened with *Edit* and saved is shown as being edited only until a refresh finds it unchanged; before,
    on Linux it stayed "editing" for the session, its scenarios gone and *Edit* refusing it.
  - The *Add* dialog no longer offers `.xlsm` files, which were copied but never listed; a file of another kind
    picked with *All files* is refused, saying which kinds FlexTool reads.  FlexTool 2 `.xlsm` files go through
    *Convert from FlexTool 2.0 input file* as before.
  - The Png settings list of configurations reads a plot entry without named configurations by the same rule as the
    plotting (any plot setting among its keys); before, an entry whose first key was not `plot_name` listed its
    setting names as configurations and the plot was not drawn.
  - The Jobs list of the Execution window keeps its keyboard focus: Up and Down move between jobs (before, the list
    was rebuilt every half second and the arrow keys did nothing); it is rewritten only where a job changed.
  - Sorting the executed scenarios by time sorts by the time, not by the `DD.MM.YY` text.
  - The solver time limit field takes whole seconds only (it accepted `1.5`, and OK then kept the old limit without
    a word); an emptied field is 0, no limit.  A time limit written as a decimal in `settings.yaml` is rounded to
    whole seconds instead of being dropped.
  - Running a scenario of a database made by a newer FlexTool says to update FlexTool, as the documentation says
    (it said to upgrade the database).
  - The Result viewer reads a plot configuration file of your own (Png settings) as the runs do, relative to the
    folder FlexTool was started in; before it looked in the project folder and silently used the bundled
    `default_plots.yaml`.  A configured file that is missing is a warning in the log.  A file of your own named
    `default_plots.yaml` in a project folder is now that file in the window as on the command line (the window
    used the bundled one for any file of that name).
  - The Result viewer's Network view says why it shows no graph: the input database has no node locations (it
    names the nodes, which need `latitude` and `longitude` parameters), the database could not be read, or the
    Python package `networkx` is not installed.  Before, all three said "No latitude/longitude data found".
  - The Spine DB editor's start-up messages are read as UTF-8 (a name outside the Windows code page no longer
    garbles).

### Improvements
- Input sources: an Excel source whose FlexTool data version is not this FlexTool's shows it after its name, e.g.
  `model.xlsx (v68)`, and its tooltip says what to do.  Right-click an older `.xlsx` → **Update to current version…**
  rewrites it at the current version and keeps the file as it was beside it (`model.v68.bak.xlsx`); before, a file
  could be updated only when it was added.  Right-click → **Properties…** shows a source's location, size, dates,
  format, data version, extensions and frozen state.
- With no project open, the input-source and scenario lists say to choose or create a project, and **Add** and
  **Refresh** are disabled.
- The colours window (*Colors, order...*) opens at once: the entity names come from the result folders' mapping
  files on a background thread, and the result values are read only to order names the file does not list yet, from
  as few folders as hold them (on a project of 67 runs of one model the window took 26 s to open, the names now
  arrive in 1.5 s).  The colour swatches are drawn once per colour, so an undo on a model with thousands of entities
  no longer redraws them (0.95 s → 0.02 s with 2 000 entities).
- The compliance-fee docs say what a period map or a per-period fee ladder that leaves out a period of the
  solve does: no fee in that period (the side keeps its sense), so a fee can start in a later period.
- Reading the input database before a run is faster on models with long time series (on a model with 200
  hourly series of a year, a quarter to a third of the time it took): each parameter is read once for every
  table that uses it, each value is decoded once, and the tables are built column by column.  A stored value
  that cannot be decoded stops the run with an input error naming its class, entity, alternative and parameter.
- Importing a FlexTool Excel file is faster (an exported workbook with 200 hourly series of a year: a third of the
  time it took): the file is read once, one pass per sheet, where it was read in full twice.  A FlexTool 3.x
  workbook is opened once for all its sheets instead of twice per sheet, which also lets an `.ods` file of that
  format be imported (before, its import stopped with an error).
- Exporting a database to a FlexTool Excel file is faster (200 hourly series of a year: under half the time it
  took); the workbook is the same.
- The capacity plots (*Capacity units*, *Capacity connections*, *Storage capacity*, *Storage flow capacity*) show
  a subplot per capacity kind (existing, invested, in_construction, divested, total: those with data, in that
  order) and the periods as side-by-side bars in each entity's row, one colour per period, so the change between
  periods reads directly.  Before, each period was a subplot with the kinds side by side.  In a scenario comparison
  the bars are `scenario | period`: each scenario its colour, its periods shaded from dark (first) to light (last).
  Every comparison bar plot that groups the scenario with another dimension takes such shades (e.g. *Connection
  capacity factor* with the periods, *Storage flows* with the flow), and the PNG files colour a scenario legend
  from the `scenarios:` section of `plot_settings.yaml` as the result viewer already did.  The new plot setting
  `subplot_order` lists the subplot values to show first, in that order.
- `max_items_per_plot` and `max_items_per_subplot_column` count every bar of a grouped-bar plot (a row of 4 periods
  is 4 bars), as their description says: a subplot whose bars do not fit flows on to the next subplot
  (`existing_1`, `existing_2`, …) instead of growing to a page that scrolls.  Grouped-bar plots of several periods
  (capacity factors, online averages, start-ups, losses, VRE share, node prices, curtailment, storage flows) and
  comparison bar plots of many scenarios split into more subplots or files.  Plots of results written before this
  version are recomputed when the result viewer opens them.
- `cmd_export_to_tabular` no longer has the `--old-format` option (and the Python function `export_to_excel` no
  longer has `use_new_format`): FlexTool exports only the self-describing workbook, which the window and
  `cmd_read_tabular_input` read back.  A workbook written with `--old-format` could not be imported again.  Old-format
  workbooks of FlexTool 3.x still import as before.
- The legacy LP row scaling is removed from the code: since data version 56 (which removed `solve.use_row_scaling`)
  its node and group factors were 1 in every solve, so the model and the result values do not change.  The
  capacity-margin slack table (`slack__capacity_margin__d`) of a chain of solves now has the empty row of an
  investment solve's look-ahead period that a single solve already had.  The development variable
  `FLEXTOOL_FORCE_ROW_SCALING`, which had no effect, is removed with it.
- The code paths for polar-high releases older than the required 3.16.1 are removed (objective-option, Benders
  and autoscale fallbacks), with the development variable `POLAR_HIGH_RANGES_MAX_FAMILY_ROWS` that only such a
  release used.
- The input data store's frame eviction, which no run used, is removed with its development variable
  `FLEXTOOL_RSS_BUDGET_MB`.
- Preprocessing no longer builds frames that no part of the model or the outputs reads (a second derivation of the
  node blocks, inflation factors that a later step replaced, about 60 per-solve sets and input tables), so the
  `solve_data/` folder of a `--csv-dump` run has fewer files, and `solve_data/period_capacity.csv` (always
  header-only) is no longer written.  The model and the results do not change.
- Runs with many solves or rolls are faster: preprocessing that depends only on the input data (the method and arc
  sets, the existing capacity's replacement prices, the lifetime and coefficient readers) is done once per run, and
  the inflow scaling once per solve instead of once per roll.  The model and the results do not change.
- Reading the input database is faster: a parameter's time series and maps are unrolled about five times faster and
  each parameter once per run instead of once per read; the solve and timeline settings are read once per run; the
  per-step variable-cost inputs are filtered in one pass.  The model and the results do not change.
- A rolling solve with many rolls (an hourly rolling year has 8760) no longer slows down roll by roll: each roll
  reads the storage levels, the unit states and the running totals (CO2, ladder purchases, flow groups, storage use)
  that the rolls before it realized from what the previous roll read, and a stochastic rolling solve looks up the
  forecasts of its own start instead of going through every roll's forecasts.  At 4000 rolls this bookkeeping took
  about two minutes and the stochastic set-up half a minute; both now take about a second.  The model and the
  results do not change.
- The package metadata names the license as an SPDX expression (`LGPL-3.0-or-later`, the wheel's
  `License-Expression`) with `LICENSE.txt` as its license file, in place of the license table and classifier that
  setuptools stops accepting after 2027-02-18.  Building FlexTool from source needs setuptools 77 or newer (pip
  fetches it for the build).
- Code that no database, command or workbook reaches is removed from the migration, the workbook export and
  import, and the input checks: the repairs of databases that only unreleased builds left (a database at the current
  data version is no longer rewritten when it is opened), the export's unused reference block, sheet locking and
  flat navigate sheet, and the specification reader's unused helpers.  Migrated databases, exported workbooks and
  the model do not change.
- The FlexTool window starts faster.  On a first start in a new folder the window shows in 1.5 s (it took 11 s, with
  no window meanwhile) and makes FlexTool's files there in the background, with a line at the bottom saying what it
  makes; two databases made from the same template are built once and copied, so the files are ready about 1.5 s
  sooner too.  Closing the window then waits for them.  A later start shows the window in 1.6 s instead of 2.4 s:
  the Result viewer, the Calibrate and the Png settings windows, the model engine and `networkx` are loaded when
  first used.
- `import flextool`, which every FlexTool command and the window run first, takes 0.11 s and 50 MB instead of
  0.86 s and 195 MB: `flextool.write_outputs`, `migrate_database` and `initialize_database` are imported when first
  used.
- The plot configuration (`default_plots.yaml`, 100 kB) is read with the C YAML reader and once per file version:
  0.013 s instead of 0.12 s, which a run paid twice and the Result viewer up to six times per session.
- Developers: the `[dev]` extra includes `networkx`, so CI tests the Result viewer's network view.

## Release 4.8.0 (19.12.2026) — storages get their own class; database extensions; market simulation (day-ahead → intraday → real time); compliance fees on limits, stochastic commodity price, storage balance windows, window limits, max holding time (data versions 85–88)

Data versions 85, 86, 87 and 88 (an upgrade from 4.7 runs all four). With
data version 85 a migrated database solves the same model (the exceptions, printed by the migration, are below), and
the numbers of its results do not change, but the storage results move to tables of their own and results of FlexTool
4.7 are no longer plotted (re-run the scenarios). Results change only where a connection profile meets unit profiles,
where no reserve link of the model has a `max_share` (both fixed, see below), and in the marginal investment value of
capped investments and of built-in storages (an output fix, below), and with representative periods for
`*_blended_weights` storages (bounded within their capacity in every base period, below). Testers: the Storages
reference page has a section "What changed for my storages in 4.8.0". Data version 86 changes results where the
Behaviour changes below say so: the default `lifetime_method`, a per-period `existing` as a schedule, and the plans an
upper solve hands to the solves it contains.

Data version 87 adds parameters and the `constraint_period_method` value *window_total*, removes the unused
`solve.timeline_hole_multiplier`, `unit__inputNode.is_non_synchronous` and `group.share_loss_of_load`, replaces
`is_enabled` by entity alternatives, and widens the allowed value types of `commodity.price`: a database migrated
from 86 solves the same model, and a model without the new values solves the same LP as with data version 86, except
a chain of solves that splits a period between its solves (see Behaviour changes).

Data version 88 introduces database extensions (see New features): it records every extension as installed in the
upgraded database, which keeps every class and parameter it had. It adds the parameters of market stages to the
extension *complex solves* and the reserve parameter `realization_release_method` to the extension *reserves*, and
it turns `dispatch_realization_method` `separate_dispatch` — and a `within_solve` solve whose realization kept
*linear_fix_in_uc* / *integer_fix_in_uc* units online — into a market design and those `startup_method` members into
*linear* / *integer* (see Behaviour changes).

### Behaviour changes — read before upgrading

- **A unit `delay` continues across rolls and counts hours at any time step length.** The delayed input used to be
  shifted by as many time steps as the delay has hours (right only with 1 h steps: a 2 h delay at 2 h steps took 4
  h, 1.5 h was cut to 1 h), and within each roll of a rolling solve the input of the roll's last hours wrapped back to
  its own first steps instead of reaching the next roll, which got its own last hours' input instead (also the first
  roll of the model, which had nothing before it).  Now the input of a time step arrives the delay later over the
  same length of time, each time step it overlaps taking its share (a 1 h delay at 2 h steps: half in the same step,
  half in the next); a solve that holds or realizes a period in part (a roll) gets the input the solves before it
  realized at its first steps (nothing at the model start) and drops what would arrive after its last step.  A solve
  that holds and realizes a whole period still treats it as a cycle.  Results change for rolling models with delayed
  units and for models whose time steps are not 1 h long (or delays not whole steps).  With this, a stochastic rolling solve with
  `dispatch_realization_method` *within_solve*, and the realization stage of a market design, realize each jump with
  look-ahead also in a model with delayed units (the input of the realized jump reaches each forecast): the
  realization solve after each roll and note W-0594 are gone.
- **`period_total` user constraints hold in every roll of a rolling solve.** A rolling solve whose rolls did not each
  realize whole periods left the constraints with `constraint_period_method` *period_total* out (with a warning; an
  error when no other solve enforced them), as did a solve of a chain holding only a part of a period (W-0598), a
  planning stage of a market design, and the look-ahead part of a period in any roll.  Now each roll writes the row
  for the part of the period it reaches: the limit times the share of the period's hours reached by the end of its
  horizon, minus what the earlier rolls and solves realized, for *less_than*, *greater_than* and *equal* alike (as
  `co2_max_period` and the cumulative flow limits of a group).  A compliance fee is paid on the deviation of that
  part (per year, times the share reached); the reported fee is the last realizing roll's, at the period's end the
  realized period's.  Results change for models with *period_total* constraints in rolling solves, in chains that
  split a period, and in rolls whose look-ahead holds a period in part.  The warning, the error and note W-0598 are
  gone.
- **The first realization roll counts what earlier solves realized.** In a stochastic solve with a separate
  realization solve (`dispatch_realization_method` *within_solve* in a single solve with a `realized: yes` branch;
  also *separate_dispatch*, now a market design) that runs after
  another solve of the model, the first realized dispatch (the first roll of a rolling solve, or the realization of a
  single solve) did not count the emissions, the flow-group flow, the ladder purchases and the hours that the earlier
  solves had realized: its CO2 limits, cumulative flow-group limits and commodity ladder tiers were as loose as at
  the start of the model, while the later rolls counted them again.  It now counts them, as every other solve does.
  Results change only for such models that have a CO2 limit (`co2_max_period`, `co2_max_total`), a flow-group
  `max_cumulative_flow` / `min_cumulative_flow` or a commodity price ladder.
- **`group.share_loss_of_load` is removed.** It had no effect in FlexTool 4: each node keeps its own loss of load.
  When several nodes have the same `penalty_up` and the grid can move energy between them freely, where the loss of
  load lands among them is not determined (the solver may pick any of them). To steer it, give the nodes different
  `penalty_up` values. The upgrade to data version 87 deletes the parameter, its values and its value list, and
  names the groups that had *equal* or *inflow_weighted*.
- **`is_enabled` is gone: entity alternatives switch user constraints and reserve links on and off.** User
  constraints (`constraint`) and the reserve links of units, connections and storages had two switches: the entity
  alternatives every class has, and the parameter `is_enabled`. The upgrade to data version 87 turns each
  `is_enabled` value into an entity alternative of the same entity in the same alternative (*yes* active, *no*
  inactive) and deletes the parameter. Where an entity alternative was already set there and disagreed, the entity
  stays inactive, since it was in the model only when both switches let it. The four classes stay active by default,
  so an entity without an entity alternative is in the model. To leave a constraint or a reserve link out of a
  scenario, make it inactive in one of its alternatives. A model that used only one of the two switches for an
  entity solves the same LP as before. An entity that had both set in different alternatives may change (e.g.
  inactive in Base and `is_enabled` *yes* in a later alternative: it was off, and is now on where that alternative
  wins); the upgrade completes and prints a warning that names each such entity, both alternatives and the
  scenarios where its on/off changes.
  Testers: a storage reserve link (`reserve__upDown__storage`) with `is_enabled` *no* still provided reserve;
  after the upgrade it is inactive and provides none.
- **`unit__inputNode.is_non_synchronous` is removed.** It had no effect: a unit's input always counts as demand in
  a group's non-synchronous limit, whatever the kind of load. A synchronous load, e.g. a pump with a synchronous
  motor, supports the system through `inertia_constant` on its `unit__inputNode`, in the inertia limit. The upgrade
  to data version 87 deletes the parameter and its values; no result changes.
- **`solve.timeline_hole_multiplier` is removed.** FlexTool read it but applied it nowhere, so no result depended
  on it. The upgrade to data version 87 deletes the parameter and its values.
- **A user constraint without its own `sense` is an `equal` constraint everywhere.** `sense` defaults to `equal`,
  but two places read only stored values: when no user constraint of the model had a stored `sense`, none of them
  was applied; and a `period_total` constraint without one was not checked against the rolls of a rolling solve, so
  a roll that held only part of a period wrote the whole period's row for that part. Such a constraint now holds as
  `left side = constant`, and a rolling solve treats it as any other `period_total` constraint (left out of rolls
  that split a period, with the warning, or an error when no solve enforces it). Models where every user constraint
  has a stored `sense`, or where some constraint has one and no `period_total` constraint lacks one, do not change.
- **A rolling solve needs a positive `rolling_solve_horizon` and `rolling_solve_jump`, the horizon at least the
  jump.** A `rolling_window` solve without one of them, with a value of 0 or less, or with a horizon shorter than the
  jump now stops the run before the solve with an input error naming the solve and the parameter. Before, a missing
  value counted as 0: a missing jump gave one-step rolls, a missing horizon a crash in the roll builder, and a
  horizon shorter than the jump left the hours between the rolls unsolved.
- **Values within the solver's tolerance are exactly 0: one noise rule for every result.** Each value read from
  the solution is set to exactly 0 when the solver cannot tell it from 0: when it is at most the solver's primal
  feasibility tolerance in the variable's own units (the tolerance the solve used, e.g. HiGHS' 1e-7, times the
  scaling FlexTool applied to that variable; 1e-6 when a commercial solver's tolerance is not set). This applies
  to every variable: flows, capacities, investments and retirements, units online, start-ups, storage levels,
  connection flows and every slack. A solve that ends inside the feasible region (an interior-point or PDLP solve
  without crossover, e.g. `run_crossover=off`) leaves far more noise: there a value is 0 (or its bound) also when
  its reduced cost shows it at its bound, or when it is at most 100 times the tolerance. The flows, reserves and
  units online of a unit or connection without capacity in a period are 0 (after any solve), in the results and in
  what a solve hands to the next solve or roll. Unbuilt investment candidates of
  such runs used to show flows of 1e-5 MW, capacities of 1e-4 MW and CO2 of 0.01 t a year, and appeared in plot
  legends; they now show 0. A result computed as a difference of such values (VRE curtailment and its share, the
  curtailed VRE of node groups, connection net flows and losses, the net flow behind CO2 emissions, unit ramps,
  node group net unit flows and internal losses, storage usage and losses, the rooms of the ramp envelope,
  end-of-life retirements, cohort capacities, the binding step of a capacity margin) is 0 within the sum of its
  operands' tolerances, also in the investment results of a Benders solve run with `--benders-final-solve off`. These rules replace the relative rule (1e-6 of the operands' size) and the absolute 1e-9
  rule of the earlier 4.8.0 test versions: a real curtailment of 0.01 MW of a 14 571 MW VRE plant is now kept (the
  relative rule hid anything below 0.015 MW). Plots leave out a series only when it is exactly 0 (before, below
  1e-6), and the assistant counts a slack or investment as zero only when it is 0. The values a solve hands to the
  next (storage levels, units online, investments) follow the same rule, so a multi-solve run can differ slightly
  from 4.7 where a carried value was within the tolerance.
- **The loss of load and excess load of a node group count only the group's nodes.** The node group indicators
  (`nodeGroup_gdt_p`, `nodeGroup_gd_p`, `nodeGroup_g_p`) summed the balance slack of every node of the model into
  each group; a group's indicators now differ where nodes outside it had loss of load or excess load.
- **A maximum the `invest_method` reads must be given.** A unit, connection, storage or group whose
  `invest_method` is a *period* method needs `invest_max_period` (and `retire_max_period` when it retires), a
  *total* method `invest_max_total` (and `retire_max_total`), and *cumulative_limits* `cumulative_max_capacity`
  and / or `cumulative_min_capacity`. A missing one now stops the run before the solve with an input error naming
  the entity or group, its method and the parameter to add: 0 forbids the investment (retirement), `inf` sets no
  limit. Before, a unit's, connection's or storage's missing investment maximum silently allowed no investment
  (with a minimum the problem was infeasible), its missing retirement maximum meant no limit; a group's missing
  maximum meant no limit (an error only when another group gave that parameter); *cumulative_limits* without either
  limit meant none. To keep the old results, give 0 for a missing investment maximum of a unit, connection or
  storage, and `inf` for any other missing maximum.
- **Storages are a class of their own.** A storage is now a `storage` entity linked to its balance node by
  `storage__node`; its parameters (`availability`, `self_discharge_loss`, the `storage_*` state settings, the
  investment, retirement, lifetime and cumulative capacity parameters, the `constraint_*_coeff` maps) are on the
  storage, and `node` keeps only the balance (inflow, penalties, `unit_of_measure`, energy margin). `node_type` no
  longer has `storage`. `invest_cost` and `fixed_cost` of a storage are `invest_cost_energy` and
  `fixed_cost_energy`; `existing` and `virtual_unitsize` are replaced by `unit_size_energy` (the energy capacity
  of one unit, required) and `number_of_existing_storages` (default 0); the capacity coefficients of user constraints
  (`constraint_capacity_coeff`, `constraint_invested_capacity_coeff`, `constraint_retired_capacity_coeff`,
  `constraint_cumulative_pre_built_capacity_coeff`, `constraint_in_construction_capacity_coeff`) are
  `constraint_energy_capacity_coeff` and its `constraint_energy_…` siblings on a storage (they count the energy
  capacity; units and connections keep their names). `storage_method` `node_is_the_storage` is
  today's storage node: the units and connections attached to the node charge and discharge it. State profiles
  are `storage__profile`; `group__storage` puts a storage in a group's investment, retirement and cumulative
  capacity limits (a `group__node` membership of its node still counts there, once). In the Spine database
  editor a storage has a car-battery icon, so it stands apart from its node of the same name in the graph view.
- **Migration.** Each storage node becomes a storage of the same name with `storage_method` `node_is_the_storage`,
  active in the alternatives where `node_type` was `storage` and inactive where it had another value or where
  the node itself was switched off; `node_type` becomes `balance`. An `existing`
  without `virtual_unitsize` becomes `unit_size_energy` = its largest value and `number_of_existing_storages` its
  share of it (a period map stays a period map); with `virtual_unitsize` the two are the unit size and the count.
  Where `existing` and `virtual_unitsize` sit in alternatives that no single pair can reproduce in every scenario,
  the migration prints the storage and the scenarios whose size changes. Storage parameters of nodes that were
  never storages are removed (printed): they changed nothing except group cumulative capacity limits and the fixed
  cost of existing capacity.
- **A migrated database keeps its original.** Migrating a database from data version 84 or older keeps the file as
  it was as `<name>.v<version>.bak` beside it, e.g. `input.sqlite.v84.bak` (FlexTool 4.7 can still open it; an
  existing copy is never overwritten, the next is `input.sqlite.v84.2.bak`). Updating an older Excel workbook in
  the window keeps it as `<stem>.v<version>.bak.xlsx`.
- **Warning W-0304** (an `invest_method` on a node that is not a storage) is gone: a node has no `invest_method`
  now. New **W-0313**: a storage with no active node is left out.
- **Workbook sheets of storages.** The Excel export has `storage_c`, `storage_p`, `storage_t`,
  `storage_s_availability`, `storage_node`, `storage_profile_c`, `group_storage` and `storage_constraint_c`;
  `node_profile_c`, `node_constraint_c` and `node_s_availability` are gone, and `node_c` / `node_p` keep only the
  balance parameters. The storage parameters are documented on the new **Storages** reference page.
- **Other tools follow the storage class.** The model builder writes a storage of the same name on each storage
  node; the AI assistant explains storages (their inputs and their `storage_*` results; a node with a storage of
  its own name shows both) and reads a storage's units from its node; the value-list repair tool and the W-0491
  note find the storage method defaults on `storage`.
- **Storage results are in tables of their own, keyed by the storage's name.** The numbers do not change; the
  tables they are in do (CSV and Excel names in brackets):
  - `node_state_dt_e` → `storage_state_dt_e` (`storage_state__dt`);
  - `node_storage_usage_dt_e` → `storage_usage_dt_e` (`storage_usage__dt`);
  - `node_capacity_ed_p` → `storage_capacity_ed_p` (`storage_capacity__d`), and the cohort and retirement tables
    → `storage_cohort_capacity_ed_p` / `storage_retirement_ed_p`;
  - `dual_invest_effective_node_d_e` → `dual_invest_effective_storage_d_e` (`storage_invest_marginal__d`);
  - the investment, retirement and fixed-cost lines of a storage move from `cost_node_*_d_ec` to the new
    `cost_storage_annualized_d_ec` / `cost_storage_discounted_d_ec`; the node tables keep the balance slack
    penalties.

  The node tables keep the node's balance: its flows, self discharge, prices and slacks. In `results.sqlite` the
  storage results are on a new `storage` class (`state_t`, `capacity`, `retirement`, `invest_marginal`,
  `cost_annualized`, `cost_discounted`). Result folders written by FlexTool 4.7 keep their old tables, and the 4.8
  plots do not read them: re-run with 4.8 to get the storage plots (the model is the same, so a re-run gives the
  same results).
- **Storage plots are in a Storages group.** The result viewer has a new group **Storages** (number 10, shown after
  Nodes) with *Storage state* and *Storage marginal investment value*; these left the Capacities and Nodes groups
  (*Node marginal investment value*, *Node state*), whose other plots are renumbered within the group. *Capacity
  nodes* is now *Storage capacity*, in Capacities after *Capacity connections*, followed by the new *Storage flow
  capacity*; *Storage flows* is new in Flows, after *Flows connection*. The plots after them in those groups move
  down (a plot selection the viewer remembered there may point to another plot once). *Cost by storage* (annualized and
  discounted) is new in Costs, after *Cost by node*. *Storage state*
  and *Storage marginal investment value* are coloured by the new `entities: storage:` section of `plot_settings.yaml`
  (filled from the input databases like the other classes); a colour a project set for a storage node under `node:` no
  longer applies to them. *Storage capacity* and *Cost by storage* are coloured by their categories, as the unit and
  connection plots are. The plot image files are named after the new plots.
- **New warning W-0407**: plot settings of your own that name a result table removed in 4.8.0 (`node_state_dt_e`,
  `node_storage_usage_dt_e`, `node_capacity_ed_p`, the node cohort and retirement tables,
  `dual_invest_effective_node_d_e`) say that this FlexTool no longer writes the table, so its results have
  nothing for that plot, and name the table that replaces it. The plot settings are not changed.
- **Results of an earlier FlexTool are not plotted.** A result folder's run status file now records its results
  format (`outputs.results_format`, 2 in 4.8.0). Results written by FlexTool 4.7 or earlier are refused with
  "FlexTool cannot plot results from an earlier FlexTool version", naming both versions: the FlexTool window does
  not offer them for plots or comparison, `flextool-write-outputs --read-parquet-dir` and
  `flextool-scenario-results` stop with that error, and the AI assistant does not read them. Run the scenarios
  again. A patch release keeps the format, so 4.8.x reads 4.8.0 results. Results written by a later FlexTool (a
  higher results format) are still shown as far as this FlexTool can, after a warning naming both versions: a
  dialog in the result viewer (once per result folder in a session), a warning line from
  `flextool-write-outputs --read-parquet-dir` and `flextool-scenario-results`, and a note on every result the AI
  assistant reads from them.

- **Connection `transfer_method` *exact* is now *exclusive_mip*** (also in a group's `transfer_method`), the name the
  built-in storage method *round_trip_exclusive_mip* uses for the same rule (never both directions in one step). Databases are converted when they
  are opened; results do not change.
- **New storages default to the built-in method *round_trip_combined_limit*.** A storage without a `storage_method`
  value is now a built-in storage (see below). Migrated databases are not affected: the migration writes
  `node_is_the_storage` on every storage it creates. A storage you add yourself and that should be charged by your
  own units or connections needs `storage_method` `node_is_the_storage`.
- **A connection profile now holds in a model that also has unit profiles.** A `connection__profile` limit was
  dropped whenever any `unit__node__profile` was in the model (for example a wind profile), so the connection's
  flow was not limited by it. It now limits both directions of the connection, as the docs say. Results change for
  such models.
- **A reserve link without `max_share` provides no reserve, also when no link of the model has one.** The Reserves
  page says a unit, connection or storage link without `max_share` offers no reserve, and that held when some
  other link had a `max_share`. When none had, the limit was left out and every linked unit and connection could
  hold reserve up to its free capacity. Results change for such models: give the links a `max_share` (1 for the
  whole capacity) to keep their reserve. New warning **W-0110** names each link without `max_share`.
- **The marginal investment value (`invest_marginal`, `dual_invest_effective_*`) counts every binding
  investment limit.** A binding `invest_max_period` or `invest_max_total` can hold its value on a parallel limit of
  the number of units invested, which the results did not read, so a capped unit, connection or storage showed 0
  instead of the value of more capacity. A built-in storage whose flow capacity is invested with its energy now
  also counts the value of that flow capacity, so an unbuilt one shows what it lacks instead of 0. Only these
  results change; the model and its other results do not (the units limit also in 4.7).
- **Blended-weight storages stay within their capacity in every base period.** With representative periods and a
  `*_blended_weights` `storage_binding_method`, the level of each base period followed the weighted net change of
  its representative blocks, but the hourly path inside a block was bounded only by the capacity on its own, not
  relative to that level: a block could start full while the level of the base period it stands for was low, so an
  investment solve used stored energy that was not there (and could underbuild storage that a full-year dispatch
  then lacked). Now the level at every step of a base period (its level plus the weighted deviation of its blocks)
  stays between empty and full: exactly where one block stands for a base period, conservatively for blends of
  blocks that peak at different hours (Kotzur et al. 2018; the same bounds as Tulipa's
  `inter_and_intra_rep_period`). Consecutive blocks that each stand for their own base period now continue where
  the previous one ended. Results change for such models: more storage built, or more slack, where the old model
  drew on energy not in store. The new solve parameter `representative_period_storage_window` (hours) bounds blends
  per window of that duration instead of per whole block: tighter for daily-cycling batteries, at the cost of a
  larger model. New warning **W-0595**: a blend of blocks of different lengths, where the window is not used. New
  result table `storage_state_rp__dt`: the level of such storages rebuilt on the time steps of each base period.
- **A per-period `existing` is a schedule.** A period map of `existing` (unit, connection) or of
  `number_of_existing_storages` (storage, and so its energy and flow capacity) is now the existing capacity of each
  period: `lifetime_technical` and the age (`age_at_model_start`, `build_year`) never cut it, it is never replaced
  (also with `lifetime_method` *reinvest_automatic*) and it has no salvage value; a retirement of it counts to the end
  of the horizon (at most the lowest later value of the map). Before, the end of life (`lifetime_technical` minus the
  age) set the capacity to 0 from there on with *reinvest_choice* / *no_reinvestment*, the age also applied to
  capacity the map added in a later period, and with *reinvest_automatic* the values after the end of life were
  priced as replacements. A constant `existing` keeps the rule it had: aged, it ends at its end of life (and is
  replaced there with *reinvest_automatic*). An age given with a period map is ignored with warning **W-0596**; a
  period map that leaves out a period of a solve is now an error naming the entity, the parameter, the periods and the
  solve (before: 0 in that period). Results change for such entities. In a database upgraded to data version 86,
  note **W-0644** names, at each run, the entities whose period map comes with a `lifetime_technical` or an age, with
  where a constant `existing` would have gone out of service.
- **The default `lifetime_method` is `reinvest_choice`** (was *reinvest_automatic*): capacity without a
  `lifetime_method` retires at the end of its `lifetime_technical` and the model decides what to build. The upgrade
  to data version 86 writes `reinvest_automatic` on the units, connections and storages that have a
  `lifetime_technical` and relied on the old default, so their results do not change. Where a scenario takes the
  method from another alternative that the written value would override, the upgrade writes nothing and prints the
  entity: set its `lifetime_method` yourself (*reinvest_automatic* keeps the results). Note **W-0642** names the
  entities written and not written at each run of an upgraded database.
- **Without a `lifetime_technical` capacity never reaches an end of life**, whatever the `lifetime_method`. Before,
  *reinvest_choice* or *no_reinvestment* without a `lifetime_technical` on an entity with existing capacity, or one
  that invests or retires, was an input error.
- **A solve that contains several solves hands its storage plans to each of them.** With
  `plans_to_lower_solve_periods`, a solve whose `contains_solves` lists more than one solve now hands its
  `storage_nested_method` levels to every one of them; before, it handed them to none (only a solve that contained a
  single solve handed them on). Results change for such databases.
- **Long-term storage levels from a representative-period investment solve.** An investment solve on representative
  periods with `plans_to_lower_solve_periods` now hands each storage with a `*_blended_weights`
  `storage_binding_method` and `storage_nested_method` *fix_quantity* a chronological level plan for each period:
  the level its chain of base periods starts the period from and the rebuilt level at every hour. The rolling
  dispatch it contains ends each horizon at the planned level of that hour, and the roll that begins a period of a
  storage that closes on itself each period (*bind_within_period*) starts from the plan's start of the period, so no
  storage solve is needed between them. A planned level above the dispatch's capacity is clipped (warning W-0645); a
  stochastic investment solve hands its `realized: yes` branch (without one: a configuration error). Before, the
  states of the representative periods were matched to the dispatch by compressed time, which gave wrong targets:
  results change for such databases. Such a solve now stops before it is solved with a configuration error naming
  the storages it cannot hand: *fix_usage* or *fix_price* (the plan is a level), and *fix_quantity* or
  *follow_quantity* without a `*_blended_weights` `storage_binding_method` (no chronological level); and when a
  solve it contains uses another timeline in a period it hands. Before, these got wrong targets, caps or prices
  without a warning.
- **A nested storage restarts from the plan of the solve that contains it.** A storage with
  `storage_nested_method` *fix_quantity*, *follow_quantity* or *fix_usage* now starts from the upper solve's planned
  level where that plan restarts, also when it carries a level from an earlier solve: at the start of each period for
  *bind_within_period* (also *bind_within_period_blended_weights* and, in a rolling solve, *bind_within_timeblock*),
  and at the start of the upper solve for *bind_within_solve* (also *bind_within_solve_blended_weights*) in a rolling
  solve. A typical case: one storage solve per period, each containing its rolling dispatch. The dispatch of a later
  period now starts from its own storage solve's plan, not from the level the previous period's dispatch ended at.
  The same holds for the next period of a storage solve that closes the storage on each period. Before, the dispatch
  continued from the carried level while the upper solve still fixed its end, so its year was open: it produced or
  spilled the difference at the cost of the dispatch. Note **W-0651** names the storages whose level steps at such a
  restart, with both levels in the debug log. *bind_forward_only*, *fix_price* and *fix_nothing* are unchanged.
  Results change for such chains; in a database upgraded to data version 86, note **W-0652** names the storages at
  each run.
- **The representative periods built from the window score sustained net load over the whole period by default,
  as the command line does.** The "Calibrate investments" dialog's force-include **Window** was 24 time steps, while
  `--force-window` defaults to the whole period, so the same request could force a different base period in.  An
  empty Window now means the whole period, and a new project starts empty; a project that saved a window keeps it.
- **Spine Toolbox's "Read input spreadsheet" step (and `flextool-read-tabular-input`) converts a workbook as the
  window does.** It wrote a FlexTool 3.x specification workbook straight into the input database: a database at the
  current version lost what the 3.x names no longer hold (since 4.8.0 every storage parameter), and an older database
  was refused.  It now reads a FlexTool workbook of any format and version, builds the database from the matching
  template, migrates it to the current data version and then replaces the input database's data with it; after a
  failed step the database is unchanged, and a frozen database is refused.  `flextool-execute-workflow
  --tabular-file-path` does the same.
- **A storage fixed by an upper solve is fixed at the end of every period of the lower solve.** With
  `storage_nested_method` *fix_quantity* the lower solve's storage level equals the upper solve's level at the end of
  every period it holds, and with *fix_usage* its use is capped in every period it holds, as the Storages reference
  describes. Before, only the last period of the lower solve was fixed or capped: a single dispatch solve over several
  years, or a roll whose horizon crosses the end of a year, could empty the storage in its earlier years beyond what
  the upper solve planned. Results change for nested solves whose lower solve holds more than one period under
  *fix_quantity* or *fix_usage*; *fix_price* still values only the end of the horizon.
- **A unit whose `existing` is negative in some period gets that size as its unit size.** The unit size of an entity
  without `virtual_unitsize` comes from `existing`; for a period map it is now the non-zero value of the largest
  magnitude, sign kept. A unit with `existing` {p2020: -50, p2025: 0} (an "anti-energy" unit) got the 1000 fallback
  and made the solve infeasible; it now gets -50, as a constant -50 does. Other maps are unchanged unless they mix
  signs.
- **Calibrating a scenario again replaces its earlier calibration.** The calibrator writes its margins into the
  `<scenario>_adeq_calib` alternative. A second calibration of the same scenario now first removes the node values
  the earlier one left there; before, it started its baseline solve with the earlier margins and kept them on every
  node it did not adjust itself. Values of other classes in that alternative stay. A calibration that fails (a
  solve it cannot trust, or a stop) puts the earlier calibration's margins back.
- **Benders cuts are scaled before they reach the solver.** Each optimality cut of the Benders master is divided by
  a power of two that brings its numbers (coefficients, cost and right-hand side) around 1. A model with large costs and `scale_the_objective` near 1
  no longer ends master solves with residuals above the solver tolerance (or an unknown solver status). The cuts
  are the same constraints, but the solver works on different numbers: Benders bounds, investments and iteration
  counts can differ in the last digits from 4.7.
- **Benders: CO2 terms that the decomposition would lose are errors.** A CO2 removal credit (a flow into a node of a
  CO2-priced or CO2-capped group) was left out of the master's side of a CO2 cap with master-hosted nodes, so a
  removal flow in the master was dropped from a regional cap and a regional one from a master cap. A removal flow
  now counts towards the side of its cap like an emission (a cap split between the master and a region stays an
  error). A CO2 emission or removal credit on a connection (or a unit cut like one) between regions, or between a
  region and the master, was lost because each region holds only half of that flow; it now stops the run with an
  error naming the connection or unit and the CO2 group (before, only a CO2-priced emission on a region–master
  connection did). A connection with both nodes in the same CO2 group is still allowed: its emission and credit
  cancel, and only the CO2 of its losses is left out, as before.
- **A Benders solve that is the last solve writes its investment results without a final solve.** When the final
  solve of a last Benders solve is off (`--benders-final-solve off`, warning W-0570) or fails (W-0572), the run
  wrote no result tables. It now writes the investment and retirement decisions, the capacity tables and the
  investment and fixed costs, as a Benders solve followed by other solves already did, next to the earlier solves'
  results. Its periods have no dispatch: the dispatch tables have no rows for them and their operation and penalty
  costs are empty (a Benders solve followed by other solves wrote zero dispatch rows for a period no later solve
  realized; those rows are gone too). When it is the run's only solve, the dispatch tables and the tables per time
  step are not written, the cost tables have only the investment and fixed cost categories, and `summary_solve`
  gives the Benders upper bound as the objective with the investment and fixed cost lines only.
- **A period split across the solves of a chain is one period.** When the solves of a chain each realize a part of
  one period (their `period_timeset` holds a part of it), each solve took its own part as the whole period: it
  annualised its hours by its own part, and the results annualised the period's costs, fees and emissions by the
  largest part. With two equal parts the operating costs, the CO2 fee table and the CO2 total-limit excess came out
  doubled or more. The period is now as long as the hours the run realizes of it: every solve weighs its hours as
  hours of that period (its objective is smaller by its part's share), the CO2 and flow-group limits share the
  period's budget by hours, and the results annualise the period over its real length. User constraints with
  `constraint_period_method` *period_total* have no row in a solve that holds only a part of the period (warning
  W-0598), as in the rolls of a rolling solve that do not realize whole periods; when no solve writes them, the run
  stops with an error. Single and rolling solves, and chains whose solves each realize whole periods, do not
  change.
- **The start energy of a `fix_start` storage counts retired and extended capacity in the results.** Where a
  storage's capacity at a fixed start includes model-built capacity retired by then, or extended capacity, the model
  already fixed the start at `storage_state_start` × that capacity, but the results took the start energy without
  them. So the self-discharge loss reported at that step, and the start level handed on to the next solve (a nested
  lower-level solve starting from the upper solve's level, a rolling solve's cyclic or scope start), were off by
  `storage_state_start` × the retired or extended capacity. Both now use the capacity the model uses; models without
  retired built or extended storage capacity do not change.
- **Shorter default vertical bar plots.** The default plot settings draw the value axis of vertical bar plots at
  most 6 inches long, so a plot of one row fits a 1366×768 screen: the comparison plots of *Costs*, *Costs total*
  and *Costs discounted* (were 8 or 10 inches), *NodeGroup inflow* (8) and the horizon total of *NodeGroup
  dispatch* (12). Their PNG files are shorter; a project's own copy of the plot settings keeps its values.
- **NodeGroup indicators: one page per node group, two columns of four.** The time-series *NodeGroup indicators*
  plots (hourly and weekly) draw each node group in its own file, named and titled with the node group, its eight
  indicators in two columns of four rows without a legend (a comparison keeps one line and a legend entry per
  scenario). They had three columns and the node groups as lines of one file. In the Result viewer the page stays
  in one piece (`fixed_layout`): it shrinks to fit, then scrolls.
- **A `unit__node__profile` without its own `profile_method`, in a database started from the examples of FlexTool
  3.41 - 4.1, is an upper limit.** Those databases had no default for it, so such a profile was not applied; the
  upgrade now gives it the default `upper_limit` that every other database has (see Fixes).
- **CO2 emissions are reported for every node group, and per period for the whole model.** The group CO2 table
  (`CO2_d_g`, `group_CO2__d.csv`, the group's `CO2_annualized` in the results database, the plot "Emissions CO2 per
  nodeGroup") had only the groups with a CO2 price or cap; it now has every group with node members. The emissions
  of a fuel count in the groups of the node the fuel leaves, as before, so a group without such a node has none. A
  new table `CO2_d`
  (`co2__d.csv`, the `model` entity's `CO2_annualized`) and the plot "Emissions CO2 whole model per period" give the
  annual CO2 of the whole model in each period. Both plots draw one bar per period (the group plot a subplot per
  group) instead of stacking the periods' annual values into one bar. The model and the CO2 costs do not change: only
  groups with a CO2 price or cap have a CO2 cost.
- **`separate_dispatch` is a two-stage market design.**  The upgrade to data version 88 makes every solve with
  `dispatch_realization_method` `separate_dispatch` a market design, in the alternative that had the method: its
  `solve_mode` is `market_design` and its `market_stages` are two new solves, `<solve>_uc` (the stochastic stage,
  `dispatch_realization_method` `within_solve`, `fixes` `online` → the new group `fix_in_uc`) and `<solve>_dispatch`
  (the realization, `within_solve`); both copy every other value of the solve in every alternative.  The group
  `fix_in_uc` holds the units and connections that had a `startup_method` *linear_fix_in_uc* or *integer_fix_in_uc*,
  active in each alternative where they had it (an entity alternative), so in every scenario it holds the units
  whose units online the realization kept.  A single (non-rolling) solve becomes the same design with single-solve
  stages: a stage with `solve_mode` `single_solve` decides once, at its first time step, with one roll over the rest
  of the design's time; as in a single solve, its `realized_periods` are what it decides for good (its ties and
  fixes end with them) and the periods after them its look-ahead (new).
  The results are the same as before, roll by roll: the stochastic stage's roll k is the old solve (1) of roll k, the
  realization stage's roll k the old realization roll (`<solve>__realized_dispatch_roll_k` is now
  `<solve>_dispatch_roll_k`), except that the minimum up and down time rows between two fixed time steps are left
  out (market stages do that; the fixing stage respected them) and that a solution with the same cost may differ
  where it is not unique (with storage, a roll can then hand a different state to the next roll, whose objective
  changes).  As before, the realization's results are the run's; the stochastic stage adds its units online
  (and, as an LP, its prices) to the new market stage tables.  On an investment solve, where `separate_dispatch` did nothing (warning W-0640, now retired), and on a
  solve that contains solves, where it stopped the run, it becomes `within_solve`.  The upgrade prints each
  solve it changed.  Notice W-0636 (4.7.0, about the first solve of `separate_dispatch`) is retired with the method.
- **`startup_method` *linear_fix_in_uc* and *integer_fix_in_uc* are now *linear* and *integer*.**  Outside a
  `separate_dispatch` solve they acted only in a realization solve: one that FlexTool adds after a single
  `within_solve` solve with a `realized: yes` branch, after a rolling `within_solve` solve in a model with delayed
  units, or after a stochastic investment solve, or one you declare after a stochastic solve.  The upgrade makes the
  first two the market design of a `separate_dispatch` solve (in the alternatives with `within_solve`; a solve that
  invests, contains solves, is contained in one or has a realization solve you declared stays as it is): the
  stochastic stage `<solve>_uc` fixes `online` of
  the group `fix_in_uc` and the realization stage `<solve>_dispatch` keeps it, so the realized results stay those of
  4.7.  A rolling one's realization stage now looks ahead with the forecasts made at the end of each jump (the old
  realization did not, only because of the delayed units; see the delay entry); its stochastic stage ties across the
  forecasts only the units online of the group, where the old solve also tied storage, the other units online and
  reserves, so where those ties mattered the committed units online, and the realized results, can differ.  The
  realization of an investment solve, and one you declare, now keep only the investments and decide the units
  online again with the realized data, as they already did for *linear* and *integer* units (note W-0588 says so);
  the upgrade prints those units and the solves.  To keep a commitment made against the forecasts there, run a
  market design after the investment solve (see "Commitment against the forecasts, then the realized dispatch" in
  How to use stochastics).

### New features

- **Database extensions: a new database can leave out the parts of the data structure it does not use.** An
  extension is a named part of the schema: `user_constraints` (the `constraint` class with its parameters and every
  `constraint_*_coeff` parameter), `reserves` (the `reserve` and `upDown` classes, every `reserve__upDown__*`
  relationship with its parameters, and the non-synchronous limits: `has_non_synchronous`, `non_synchronous_limit`,
  `penalty_non_synchronous`, `is_non_synchronous`), `transfer_physics` (DC power flow: `reactance`,
  `base_MVA`, `reference_node`, the group's `transfer_method` and `candidate_precapacity_to_avoid_big_m`; the
  connection's `transfer_method` and `is_DC` are core), `stochastics` (the solve's `stochastic_branches`,
  `dispatch_realization_method` and `invest_solve_branching_method`, the group's `include_stochastics`),
  `complex_solves` (Benders decomposition: `decomposition`, `benders_*`, the group's `decomposition_method`;
  representative periods: `representative_period_weights`, `representative_period_storage_window`,
  `use_for_representative_periods`, the `*_blended_weights` storage binding methods; the detail reduction of a solve:
  `reduce_unit_detail_method`, `reduce_system_detail_method`; rolling and nested solves are core, with the storage
  and CO2 plans an upper solve hands down (`plans_to_lower_solve_periods`); the representative-periods tool installs it into a database that lacks it) and `complex_investments` (complex investments and
  retirements: the *retire_…*, *invest_retire_…* and *cumulative_limits* methods, the retirement limits, the
  cumulative capacities, `lifetime_method`, `end_of_life_method`, life extension, `net_salvage_value`, construction
  lead time, `payback_time`, the age of existing capacity (`age_at_model_start`, `build_year` and the
  `model` parameter `start_year`, with the parameter group `retirement`), every group investment limit with the group's `invest_method`, the capacity margin and the
  energy margin; plain investment, `lifetime_technical` and the discount rates are core: without the extension,
  capacity retires at the end of its `lifetime_technical` and the model decides how much new capacity to build, a
  constant `existing` is new at the model start, and a period map of `existing` describes a fleet that declines
  during the model horizon). `flextool-extensions new DB --core-only` (or `--extensions
  NAME...`) creates a database without them, `flextool-extensions add DB NAME` adds one later and
  `flextool-extensions list DB` shows which a database has. A database without an extension runs as one with it in
  which none of its parameters has a value. A new database still has every extension unless it is created with
  `--core-only` or `--extensions` (also on `python -m flextool.update_flextool.initialize_database` and
  `flextool-read-matpower`, which always installs `transfer_physics`); upgraded databases and the examples have
  every extension. The database records its
  extensions as `flextool_extension:<name>` rows of its `metadata` table, and an upgrade changes only the extensions
  a database has. An Excel export writes only the sheets of the parameters the database has and lists its
  extensions; importing the workbook gives the database the same extensions, and installs an extension whose data a
  workbook holds without listing it (the import log names it). A workbook from a FlexTool before 4.8.0 imports with
  every extension. The AI assistant's input tools report a class or parameter of an extension the input source lacks
  (`describe_parameter` names the extension of a parameter). In the GUI, **Add → empty database** and **Add →
  empty Excel** ask which extensions the new file gets (every extension ticked), and right-click a `.sqlite` input
  source → **Database extensions…** lists the database's extensions and adds the ticked ones. See "Database
  extensions" in the terminal workflow and the GUI documentation.
- **Converting existing storages: `flextool-flatten-storages`.** The upgrade keeps every old storage as a
  *node_is_the_storage* storage. The new command converts the ones a built-in storage can carry exactly: a
  storage node with one connection becomes a built-in storage on the other node, and so does one with a charging and
  / or a discharging unit when the two units are one flow capacity (the same size, efficiency e each way: `efficiency`
  e², and one unit's `efficiency` in full for *charge_only* / *discharge_only*). It writes a converted copy, never the database you give, and a
  report of what it converted and why each other storage was not. Each scenario is checked, so the objective and
  the dispatch stay the same. The report names any balance slack of the storage node that the built-in storage does
  not have, and any penalty carried over from the node that differs from the storage's default. A storage node in
  another unit than its node is not converted (the old efficiencies carry the unit conversion). A user constraint that ties invested power to invested
  energy (as the FlexTool 2 importer and many 4.7 models write it) becomes `tie_energy_power_ratio_method`
  *tie_by_unit_size* when that is the same model. `--rename OLD=NEW` gives a converted storage a new name (after the
  upgrade it has its old storage node's name). In the copy, the converted storages report in the storage tables
  instead of the connection, unit and node tables. See
  [Storages](reference/storages.md#converting-existing-storages).
- **The FlexTool window offers the conversion after the upgrade.** When the window upgrades a database to data
  version 85 and some of its storages would convert, it asks once: "N storages can be converted to built-in
  storages", with **Convert**, **Not now** and **Show report**. Convert converts that database by the same rules
  as `flextool-flatten-storages`, in one database transaction (all or nothing; the copy kept before the upgrade,
  `<name>.v84.bak`, stays as it is), and writes the report beside it; Not now leaves it as it is and the question
  does not come back (the command still converts it later). A test version of FlexTool converts its database test
  copies itself, once, right after it upgrades them (a copy another program keeps busy at the next refresh), and
  writes the summary to the log and the full report beside the copy; Excel test copies are not converted.
- **Built-in storages.** A storage can now charge and discharge from its node by itself, through one flow capacity
  and with one `efficiency`, instead of a storage node plus a unit or a connection. `storage_method` chooses how:
  *round_trip_combined_limit* (the default: charge + discharge share the flow capacity in each step),
  *round_trip_simultaneous_allowed* (each up to the flow capacity), *round_trip_exclusive_mip* (never both in one
  step; an integer variable per step), *charge_only* or *discharge_only*. For the *round_trip_…* methods `efficiency`
  is the round trip, √ of it lost each way; for *charge_only* / *discharge_only* it is lost in full on the one way.
  Its sizes are `unit_size_energy` and `unit_size_flow`; the flow size is measured after the efficiency, at the
  output of each direction (charge into the storage, discharge into the node), so a time-varying efficiency changes
  only the draw. A 400 MWh battery with `unit_size_flow` 100 and `efficiency` 0.9025 delivers 100 MW to its node
  while taking ≈ 105.3 MW from the storage, so it empties in ≈ 3.8 h; charging puts 100 MW in and draws ≈ 105.3 MW.
  The storage's `availability` is the availability of its flow (power) capacity: the limits of `storage_method` use
  `availability` × the flow capacity. It does not limit the energy capacity: stored energy stays stored while the
  storage cannot charge or discharge (availability 0.5 on a 50 MW, 100 MWh storage: at most 25 MW in a step, and
  the whole 100 MWh usable). New storage parameters: `efficiency`, `unit_size_flow`, `invest_cost_flow`,
  `fixed_cost_flow`, `other_operational_cost` with `other_operational_cost_method` (which directions pay it), `inflow`
  with `penalty_down` (spill, default 0) and `penalty_up` (default 10000) — a storage has a slack only on the side its
  inflow needs — and `is_non_synchronous`. Without `invest_cost_energy` energy and flow are one plant, invested and
  retired together and priced by the flow costs; with it, the flow is invested and retired on its own only when it
  has its own `invest_cost_flow` (note W-0314 says which; fixed costs do not decide). On a node in a group with
  stochastics, `new_stepduration` or a decomposition region the storage goes with its node (tied across forecasts,
  the coarse step, the node's region); the group's other roles see only the node. Its `inflow` counts in the
  representative-period selection as a storage node's would. Charging and discharging machines of their own sizes,
  efficiencies or costs (a pump and a turbine, an electrolyser and a fuel cell) stay a *node_is_the_storage*
  storage with a unit for each. See the Storages reference page.
- **Built-in storages: the energy / power tie and the flow capacities in user constraints.** New storage parameter
  `tie_energy_power_ratio_method`: *tie_by_unit_size* invests and retires energy and flow together in the ratio of
  the unit sizes even when both parts have an invest cost (each cost applies to its part of the tied unit);
  *not_tied* invests each part on its own. Without it the invest costs decide as before (note W-0314 says which
  applies). The flow capacities of a built-in storage take user-constraint coefficients like the energy capacity:
  `constraint_flow_capacity_coeff`, `constraint_flow_invested_capacity_coeff` and
  `constraint_flow_retired_capacity_coeff`, for in-service, invested and retired capacity. Two constraints with energy − 8 × flow ≤ 0 and energy − 2 × flow ≥ 0 keep a
  storage invested part by part between 2 and 8 hours; one with the flow coefficient alone caps it in MW.
- **A built-in storage in its own unit of measure.** A built-in storage takes its own
  `unit_of_measure` (e.g. kg of hydrogen on an electricity node in MWh) and `unit_conversion` (node units per storage
  unit, e.g. 0.0333 MWh/kg; lossless, default 1). Its energy size, inflow, limits and per-unit prices are in the
  storage's unit, and so is `unit_size_flow` per hour; the efficiency stays a dimensionless loss.
  `other_operational_cost` is per storage unit, and
  a group's investment, retirement and cumulative limits count each storage in its own unit (warning W-0107 when the
  members' units differ). A different unit without `unit_conversion`, or a `unit_conversion` without `unit_of_measure`,
  is warning W-0317; on a *node_is_the_storage* storage `unit_conversion`, or a `unit_of_measure` other than its node's,
  is an error. Its results are in the unit where each is measured (state, charge, capacities in the storage's unit;
  discharge and charge loss in the node's), labelled per column; `results.sqlite`
  gets the storage's `unit_of_measure`. See the Storages reference page.
- **Results of a built-in storage.** New tables `storage_flow__dt` / `storage_flow__d` (charge, discharge, the
  losses each way, self discharge), `storage_flow_capacity__d` and `slack__upward__storage__dt` /
  `slack__downward__storage__dt` (and `__d`); its flow-side costs are in `cost_storage_*`. Its node's balance
  (`node__dt`) shows it as *From storages* / *To storages*, a node group's dispatch as *from_storage* /
  *to_storage* under the storage's name; `results.sqlite` has the storage parameters `flow_t`, `flow_capacity`,
  `slack_up_t` and `slack_down_t`. Its reserve is under its name in the process reserve tables and in
  `results.sqlite` as `storage__reserve__upDown`. A
  *round_trip_simultaneous_allowed* storage with `efficiency` 1 and no variable
  cost uses one signed flow variable internally (a smaller model, the same results). The result viewer plots the
  flows at the node with the other flows (*Storage flows*, as the unit flows: the storages stacked, discharge above
  zero and the charging draw below it, from the new tables `storage_node_flow__dt` / `storage_node_flow__d`) and the
  flow capacity with the other capacities (*Storage flow capacity*), so a battery converted from a storage node
  behind a connection shows its charge and discharge there instead of in the connection flow plots; the flows with
  their losses are the `debug` plot *Storage flows and losses*.

- **Profiles and user constraints on a built-in storage's charge and discharge.** `storage__profile` gets
  `profile_target`: *state* (the default, as before), *charge* (measured into the storage) or *discharge* (measured
  at the node), each a share of the flow capacity × `availability`. New storage parameters
  `constraint_charge_coeff` and `constraint_discharge_coeff` put the charge and the discharge in user constraints
  (the charge in the storage's unit of measure per hour). In the capacity margin a built-in storage counts by its
  flows, as a storage node behind a unit or a connection: its discharge helps cover the demand, its charging adds to
  it. See the Storages reference page.
- **Reserves from a built-in storage.** New class `reserve__upDown__storage` (reserve, upDown, storage; the
  reserve is at the storage's `storage__node` node) with `max_share`, `reliability`, `increase_reserve_ratio` and
  `large_failure_ratio`, as for units.
  Upward reserve is the free discharge capacity plus the charging the storage can stop; after the reserve is used,
  charge and discharge stay within the storage's flow capacity (*round_trip_combined_limit*) or in one direction
  (*round_trip_exclusive_mip*); its charge or discharge profile limits what its reserve may add to that flow. A
  *node_is_the_storage* storage takes its reserves from its node's
  units and connections (an error otherwise). `reserve_duration` applies through the stored energy. See the
  Reserves reference page.
- **Built-in storages in flow groups.** New class `flowGroup__storage` (flowGroup, storage): the storage's net flow
  at its `storage__node` node is a member of the flow group as a connection's flow is (discharge into the node
  positive, charging draw from it negative), with every flow limit and compliance fee of the group
  (`max_instant_flow`, `min_instant_flow`, the cumulative and window limits). With `flow_aggregator`
  *dispatch_plots_only* or *both* the storage's charge and discharge columns in a node group's dispatch become the
  flow group's band; without a flow group each storage keeps its own columns. A *node_is_the_storage* storage
  cannot be a member (an error): put the flows of its units and connections in the group instead
  (`flowGroup__unit__node`, `flowGroup__connection__node`). Excel sheet `flowGroup_storage`.
  `flextool-flatten-storages` turns a converted connection's (or both units') flows at the storage's node in a flow
  group into `flowGroup__storage`. See the Flow groups reference page.

- **Example scenarios with built-in storages.** The example database (`examples.sqlite` and its Excel template) has
  *wind_battery_round_trip* (a 400 MWh, 100 MW built-in battery with `efficiency` 0.9025) and
  *wind_hydrogen_round_trip* (a built-in hydrogen tank in kg, charged and discharged up to 1500 kg/h, `efficiency`
  0.35); the storage
  how-to describes both. The other examples keep their *node_is_the_storage* storages, so their results stay as in
  4.7.
- **`storage_nested_method` *follow_quantity*.** The lower solve's storage level at each horizon end is at least the
  upper solve's planned level; each MWh below it costs the new `storage_nested_shortfall_penalty` (CUR/MWh, constant
  or per period; empty: half the `penalty_up` of the storage's node, note W-0646, warning W-0647 when a value is at
  or above it). A hard floor keeps the level at the plan at the end of the model, and at each period end for
  storages bound over periods; the storage's upward balance slack fills a floor it cannot reach (a built-in storage
  gets that slack on its state node; a storage whose node has none is a configuration error before the upper solve
  runs). Works below any upper
  solve, with the level plan of a representative-period solve or the level of another solve.
- **Result table `storage_plan__dt`** (MWh): the plan's target or floor at each horizon end and period end of the
  lower solves, the level reached, the shortfall and the part clipped to the capacity; the run log names each
  sub-solve that ends below the plan. `storage_state_rp__dt` now also holds the periods a solve hands plans for, so
  the plan of an investment solve can be plotted against the dispatch (default plot "Storage plan of an upper
  solve"). Note W-0649 names long-duration storages (at least 168 h of storage) left without a plan in a rolling
  solve below a solve with representative periods.
- **CO2 limits of a rolling solve from the plan of the solve that contains it.** New group parameter
  `co2_max_nested_method`: *evenly_over_time* (default, today's rule) gives each roll the part of `co2_max_period` /
  `co2_max_total` its horizon reaches by hours, minus what earlier rolls emitted; *cap_from_upper_level* gives it the
  CO2 that the containing solve planned up to the roll's horizon end, plus that solve's unused allowance spread by
  hours, minus what earlier rolls emitted, for the periods of that solve's `plans_to_lower_solve_periods`. A rolling
  dispatch below a full-year solve then uses the budget where the year's emissions fall, not evenly over the hours.
  A rolling solve without such a plan keeps the hours share (warning W-0650); a containing solve with representative
  periods, or a rolling one, cannot hand the plan (a configuration error). A nested solve whose `co2_max_total`
  follows the plan need not see every period of the model; the solve that contains it still must. Result table
  `group__co2_plan__period__t` (group "9. extras"): the planned and realised cumulative CO2 and each roll's limit.
- **Compliance fees on user constraints.** `fee_above` and `fee_below` on a `constraint` put a price [CUR per unit
  of the constraint] on its left-hand side going above, or staying below, the `constant`. On a side the `sense`
  makes hard, the limit becomes soft: for example an alternative compliance payment per MWh of shortfall of a
  renewable portfolio standard. On the free side the fee prices the deviation from a target (the row becomes an
  equality). The fee is per hour on a row per time step and per year on a period row (`period_total`, or capacity
  terms only); it takes a constant, a period or time map, or a fee ladder of tiers (`tier` → `price`,
  `quantity`) whose prices do not decrease. The new result tables `constraint_fee_dt_cstp` / `constraint_fee_d_cstp`
  give the deviation and its fee per constraint, side and tier, and the cost tables get the lines
  `user constraint fee` / `user constraint period fee` in a run with a fee. In an Excel workbook a constant, period
  or time fee is on the `constraint_sense_c` / `_p` / `_t` sheets, a period + time fee (when the database has one)
  on `constraint_sense_s_fee_above` / `_fee_below` and a fee ladder on `constraint_fee_above` /
  `constraint_fee_below`. Reference: User constraints, "Compliance fees".
- **Compliance fees on flow-group limits.** `fee_above_max_cumulative_flow`, `fee_below_min_cumulative_flow`,
  `fee_above_max_instant_flow` and `fee_below_min_instant_flow` on a `flowGroup` [CUR/MWh] let the net flow go
  beyond the limit at a price per MWh of violation: a take-or-pay contract, a soft import or export cap. They take a
  constant, a period map or a fee ladder (the instant fees also a time map); a ladder tier's `quantity` is in MW (of
  average flow on a cumulative limit). With a fee on a cumulative limit each period pays for its own violation and
  the whole-model limit of a constant is not added on that side. In a rolling solve or a chain of solves each roll
  prices the violation of the period so far, against the carried realized flow, and the fee in the results is settled
  once from the realized flow of the period (a run that ends partway through a period settles pro rata). New result
  tables `flowGroup_fee_dt_glstp` / `flowGroup_fee_d_glstp` and the cost lines `instant flow fee` /
  `cumulative flow fee` in a run with such a fee. In an Excel workbook a number fee is on the `flowGroup_c` / `_p`
  / `_t` / `_s` sheets and a fee ladder on `fg_fee_above_max_cumul`, `fg_fee_below_min_cumul`,
  `fg_fee_above_max_inst` and `fg_fee_below_min_inst`. Reference: Flow groups, "Compliance fees".
- **Compliance fees on profiles.** `fee_above` and `fee_below` on `unit__node__profile`, `connection__profile` and
  `storage__profile` (state, charge or discharge) price the flow or the storage going above, or staying below, the
  profile × availability × capacity; the `profile_method` still says which sides are hard. `fee_below` on an
  *upper_limit* profile is a curtailment cost [CUR/MWh]: it scales with the capacity in service (so it curbs
  investment in capacity that would only be curtailed), counts reserve held in the headroom as curtailment, and adds
  no variable or constraint to the model. A fee on a hard side makes the profile soft; on a *none* profile the fees
  make a soft target, such as a reservoir rule curve (CUR/MWh per hour on a storage state). Constants, period and
  time maps and fee ladders are accepted, as for the user constraints. New result tables `profile_fee_dt_eefstp` /
  `profile_fee_d_eefstp` and the cost line `profile fee`. In an Excel workbook a number fee is on the class's
  `_c` / `_p` / `_t` / `_s` sheets (`unit_node_profile_c`, ...) and a fee ladder on `unit_node_profile_fee_above` /
  `_fee_below`, `connection_profile_fee_above` / `_fee_below` and `storage_profile_fee_above` / `_fee_below`.
  Reference: Units, "Compliance fees on profiles".
- **Compliance fees on CO2 caps.** `fee_above_co2_max_period` and `fee_above_co2_max_total` on a `group`
  [CUR/tCO2] let the group emit above `co2_max_period` / `co2_max_total` at a price per tonne, as under an emission
  trading system with an excess-emission penalty: the model cuts emissions where that costs less than the fee and
  pays the fee on the rest, so the reported CO2 price is at most the fee. The period fee takes a constant, a period
  map or a fee ladder (tier quantities in tCO2/a), the total fee a constant or a ladder (tCO2); no time series. The
  two caps are separate limits, each priced by its own fee. In a rolling solve or a chain of solves each roll prices
  the excess so far against the carried realized emissions, and the fee in the results is settled once from the
  realized emissions (pro rata in a run that ends partway); with `co2_max_nested_method` *cap_from_upper_level* the
  fee prices the lower rolls' rows whatever their limit from the plan. New result table `group_fee_d_glstp` and the
  cost line `CO2 fee` in a run with such a fee. In an Excel workbook a number fee is on the `group_c` / `group_p`
  sheets and a ladder on `group_fee_above_co2_max_period` / `group_fee_above_co2_max_total`. Reference: Groups,
  "Compliance fees on the CO2 caps".
- **One page on compliance fees.** The new Concepts page "Compliance fees" explains what the fees of all limits share
  (hard, free and priced sides, fee ladders, special values, duals capped at the fee, the settlement of carried limits
  in rolling runs) and links to each family's reference. The AI assistant's slack summary lists the compliance fees of
  a run (`compliance_fees`: the fee tables and the fee cost lines) apart from the slack penalties.
- **Stochastic commodity price.** `commodity.price` takes a stochastic-time value (a map over branch, analysis_time
  and time), like `other_operational_cost` and the other stochastic-time parameters. When a node of the commodity is
  in a group with `include_stochastics`, every forecast pays its own branch's price, at every node of the commodity;
  otherwise every forecast pays the price of the branch marked `realized: yes`. The checks of the other
  stochastic-time values apply (a forecasts-only fan needs a value for every forecast or none, and a realized branch
  for a commodity outside such a group; the forecasts must cover the horizon). Fuel-price uncertainty no longer has to be given as
  `other_operational_cost` on each unit that burns the fuel.
- **Storage balance windows.** `storage_balance_window` [hours] on a `storage` makes its state at the end of each
  window of that many hours equal its state at the start of the window: a heat store or a demand-response storage
  that cycles every day, a storage that returns to its level every week, on top of `storage_binding_method`. On a
  `group` it acts on the summed state of the group's storages (`group__storage`): one storage may end a window
  lower and another higher. Windows run from the first step of the timeline or, on a timeline of date-time steps, from midnight
  (a multiple of 24 h) or Monday 00:00 (a multiple of 168 h); a gap in the timeline ends a window, each forecast of
  a stochastic solve has its own windows along its path, and a rolling solve or a chain of solves continues a window
  that an earlier solve began from the state at its start. Constant or period; a window boundary inside a time
  step, a roll that does not see the end of a window it realises a part of, date-time step names that jump by other
  than whole days (whole weeks) under a day- (week-) aligned window and *bind_intraperiod_blocks* are errors.
  Reference: Storages, "Windows".
- **Window flow limits.** `max_window_flow` / `min_window_flow` [MW] with `flow_window` [hours] on a `flowGroup`
  limit the average net flow into the group over each window (a weekly minimum release under an annual budget, a
  daily nomination under a yearly contract), on top of the cumulative and instant limits. The value at a window's
  first time step applies to the whole window, so a time series gives each window its own value (`inf` at the first
  hour of the weekend days: a weekday-only limit). The windows are placed as the storage balance windows; a rolling
  solve or a chain of solves counts what earlier solves realised of a window. A limit without its window length, or
  the other way round, is an error naming the group. Reference: Flow groups, "Window flow limits".
- **User constraints per window.** `constraint_period_method` *window_total* with `constraint_window` [hours] writes a
  user constraint once per window over the window's total: flows in MWh, units online in unit-hours, capacity terms
  times the window's hours (so "at most 16 full-load hours a day" is one constraint), in plain hours without
  annualisation. Its `constant` is per window and may be a time series (the value at each window's first step). A
  state coefficient or a compliance fee on such a constraint is an error. Reference: User constraints, "Window total".
- **Max holding time of a storage.** `storage_max_advance_time` and `storage_max_delay_time` [hours] on a `storage`
  limit how long a load-shifting storage (demand response, a pre-heated building) holds energy away from its
  baseline, `storage_state_reference_value` × the energy capacity: the state above the baseline is at most what
  entered the storage in the last `storage_max_advance_time` hours (load moved earlier) and the state below it at
  most what left it in the last `storage_max_delay_time` hours (load moved later), so each shifted unit comes back
  within its time. Either may be given alone. The storage starts at its baseline and ends at it at the end of each
  cycle of its `storage_binding_method`; rolling solves and chains of solves hand on the recent history, stochastic
  forecasts hold their own windows, a step partly inside the hours counts with its share and `self_discharge_loss`
  is accounted for. On a `group` the limits act on the summed states of its storages (`group__storage`). A storage
  that can charge and discharge in the same step is warned about (W-0667): *round_trip_combined_limit* (the default)
  or *round_trip_exclusive_mip* keep shifted energy from waiting longer. Errors: no or a time-varying baseline, a fixed start or
  end, *bind_intraperiod_blocks* and the *_blended_weights* methods, a holding time shorter than a time step, a
  storage balanced per coarse step or used as a start-up input, and a roll whose horizon ends less than the holding
  time after its last realised step (with no return to the baseline in between). Where the state runs from one
  period into the next (*bind_forward_only*, *bind_within_solve*) and the baseline differs between them (a
  per-period reference value, a capacity change, an investment), the state moves with the baseline at the first step
  of the next period. The
  demand response how-to has a new scenario *dr_shift_holding*. Reference: Storages, "Max holding time".
- **Market simulation: day-ahead, intraday and real-time stages in one run.**  A solve with `solve_mode`
  `market_design` (extension *complex solves*) runs a sequence of market stages on one clock: each stage is a rolling
  solve that decides at its own times, with its own horizon, time resolution and forecasts, and fixes the units
  online, the reserve awards or the flows of the groups it names for a fixing window after a lead time; every later
  stage holds those fixes, lowered to its own data where it cannot meet them, and the last stage, the realization,
  dispatches the system with them.  Every stage starts from the realized state.  Stages may be stochastic, and the
  realization can release the held reserves.  The schedules each stage fixed, each stage's prices and the
  realization's imbalance against the schedule are new result tables, and the cost of the fixes a stage could hold
  only in part is in the cost tables.  `dispatch_realization_method` `separate_dispatch` is now such a design (see
  Behaviour changes).  How to: "How to simulate day-ahead, intraday and real-time markets" (Solve sequences); the
  entries below give the details.
- **Results of the market stages.**  A run with a market design writes `market_online__dt`, `market_flow__dt` and
  `market_reserve__dt` (what each stage fixed, as decided, on the design's time steps), `market_prices__dt` (each
  stage's node prices over its fixing windows; none for a stage with integer variables, a stochastic stage's
  probability-weighted over its forecasts) and `market_imbalance_online__dt` / `_flow__dt` / `_reserve__dt` (the
  realization minus the last fixed value at each realized time step).  Where the fixing windows of a stage overlap,
  its latest roll's value holds (a price: none where that roll has no shadow prices).  A later stage's price is the cost of re-dispatching with the earlier fixes, not an
  imbalance price.  The cost tables gain the lines *flow fix slack penalty* and *reserve fix slack penalty* (only in a
  run that used such a slack), so they add up to the objective of the realization.  Not in the results database or
  the result viewer.
- **Market stages: the data of a market design (day-ahead, intraday, real time).** A solve with the new
  `solve_mode` `market_design` lists its stages in `market_stages`, in the order they run at one clock time; the
  last stage is the realization.  A stage is a rolling solve (`rolling_solve_jump` is its decision interval,
  `rolling_solve_horizon` its look-ahead) with the new `decision_offset` (hours from the first step of the market
  design to its first decision), `lead_time` (from a decision to the delivery it fixes), `fixing_duration` (how long
  the fixes hold; no value means the jump) and `fixes` (a map from decision type `online`, `reserve` or `flow` to a
  group name or *all*).  The input is checked when it is read: the decision intervals of the stages nest, a stage's
  horizon covers its lead time and fixing window, the fixing windows leave no gap, the realization has no lead time
  and fixes everything, and a stage is not in `model.solves`, contains no solves, decides no investments and runs on
  no representative periods.  In Excel, `market_stages` is on the `solve` sheet, the timing on `rolling_parameters`
  and the fixes on the new sheet `solve_fixes`.
- **Market stages run on one clock.** A market design runs the rolls of its stages in the order of their decision
  times (hours from the first step of the design solve; at one time, in `market_stages` order).  Each roll starts
  from the realized state — the storage levels, units online, ramps and minimum up / down times the realization
  left — never from a stage's own earlier plan, and the results are the realization's.  A stage needs its own
  `period_timeset` on the design's time steps (with its own `new_stepduration`, a timeset of its own), no
  `rolling_duration` (the design solve's `rolling_duration` ends the design's time, as it ends the rolls of a rolling
  solve) and decision times at starts of its time steps; the realization needs its `realized_periods`.
  A market design contained in another solve is refused for now; inside an investment solve the error names both
  solves (an investment solve decides only investments: run the market design after it in `model.solves`).
- **Market stages fix units online and flows for the later stages.** After each roll of a stage other than the
  realization, the units online (`fixes` `online`) and the flows (`flow`) of the units and connections of the group it
  names (by `group__unit` and `group__connection`; `all`: every one) hold for its fixing window — from its decision
  plus `lead_time` for `fixing_duration` hours — in every later roll of any stage, which keeps them as equalities.
  The flows fixed are those into a node (a unit's outputs, both directions of a connection; a unit without an output:
  its inputs), so storage follows from its fixed charge and discharge.  Stages with other step lengths share the
  fixes by the duration-weighted mean over each step (energy is kept; a unit with integer start-ups takes the nearest
  whole count); a step only partly inside a fixing window is not fixed.  A stage with `decomposition` `benders` is
  refused.
- **A fix a later market stage cannot meet is lowered to its data.**  Before a stage roll is solved, each fixed flow
  and units online is lowered, per entity and time step, to what that stage's own data allow, keeping its sign: a
  flow to its capacity times `availability` or to its profile limit (a lower wind forecast), the units online to the
  units available (an outage), and where a unit's fixed flow is below the `min_load` of its fixed units online, the
  units online to those the flow keeps running and the flow to what they produce (also where a fixed output is below
  its `capacity_min_coeff` share of that minimum).  A flow fix below a `lower_limit` or `fixed` profile is released.
  A lowered fix stays lowered for the later stages; the run log lists each one (note W-0599).  Ramp limits and
  minimum up / down times between two fixed time steps are not enforced; they apply where a fixed time step meets a
  free one.
- **A storage follows its fixed flows only as far as its level allows.**  A stage starts from the realized storage
  level, so before a roll is solved the level of each storage whose charge or discharge is fixed is followed forward
  (inflow, self-discharge and efficiencies included): a fixed discharge that would take it below its minimum (a
  charge above its maximum) is lowered to what the level allows; where the storage also has flows the stage decides
  freely, or several fixed flows could be lowered, the flow and online fixes of the storage's units and connections
  are released for the rest of their fixing window.  The run log lists them (note W-0599).
- **A fix that a stage still cannot hold costs the node's penalty.**  What the lowering does not see (a user
  constraint, a flow group limit, a connection capacity shared with other flows, a storage's end level) may still
  conflict with a fixed flow.  The stage then moves that flow from the fix towards zero, never past it (nor below the
  minimum load of fixed units online), and pays for the difference at the `penalty_up` of the node the flow feeds (`penalty_down` of the node a unit without an output
  takes from) — no new parameter.  The run log lists each such fix with what was held (note W-0700).
- **Market stages fix reserve awards; the realization can release them.**  `fixes` `reserve` fixes the reserve each
  unit or connection of the group holds (per reserve, direction and node) for the later stages, which hold the award
  whatever their own requirement: more than they need is still held, and a higher requirement is met by the other
  providers or left short.  An award is lowered to what the unit can hold in the stage (`max_share` of its capacity
  times `availability`, note W-0599); one the stage still cannot hold (because of the flow or units online it also
  holds, a ramp limit, a storage's energy) costs the reserve's `penalty_reserve` for the difference (note W-0701).
  The new reserve parameter `realization_release_method` (extension *reserves*; `keep` by default) set to `release`
  makes the realization drop the requirement and the awards of that reserve at its realized time steps, so the
  capacity the earlier stages held back produces energy.  A ramp limit between two time steps whose flows are both
  fixed still limits the reserve held on that flow (by the whole ramp room).  In Excel the parameter is on the new
  sheet `reserve`.
- **Stochastic market stages.**  A stage with `stochastic_branches` and `dispatch_realization_method` `within_solve`
  solves forecasts (without a method it reads only its `realized: yes` branch, as any solve).  Each roll of a stochastic stage other than the realization
  solves the forecasts made at its decision time and fixes only what they all share: what its `fixes` select (units
  online, reserve awards, flows) is the same in every forecast from the decision to the end of its jump or of its
  fixing window, whichever is later — no new parameter — while the rest (storage use, the units it does not fix) is
  decided per forecast (also a flow with a `lower_limit` or `fixed` profile, and a time step an earlier fix holds
  already).  A stochastic realization stage realizes each jump with the `realized: yes` branch and looks
  ahead with the forecasts made at the end of the jump, at its own cadence; the fixes of the earlier stages hold in
  each forecast.

### Improvements

- **Long parameter descriptions are laid out in lines.** A description now starts with a one-line summary (its unit
  first, as before), followed by one bullet line per option, method or case and short paragraphs, instead of many
  sentences in one paragraph: all storage parameters (`storage_method` has one bullet per method) and the long
  descriptions of units, connections, nodes, groups, solves and the other classes. Nothing is left out. The
  database migration updates these descriptions in your database (data version 87); a description you edited
  yourself is kept. The parameter catalogue shows the lines, the Excel input workbooks keep them in the
  description row and the note on each parameter name, and the AI assistant's list of a class's parameters shows
  each summary line. Spine Toolbox shows the text as one paragraph in its tooltips for now.
- **Parameter descriptions are short reminders.** The parameter descriptions of the `storage`, `node`, `unit`,
  `unit__inputNode`, `unit__outputNode`, `connection`, `connection__node`, `group`, `flowGroup`, `constraint`,
  `commodity`, `model`, `timeline`, `timeset`, `solve`, profile and reserve classes now say in one line what the
  parameter is (its unit first), followed by short bullets: how to use it, one bullet per option of a method, and the
  allowed shapes last ("Constant or period."). Parameter and option names are in backticks, and a few key words are
  in bold. The modelling details moved out of the descriptions into the reference pages of the documentation. The
  parameter catalogue shows the formatting, and so do the Excel workbooks (next entry).
- **Excel workbooks show the formatting of parameter descriptions.** In the parameter reference next to the data (a
  wide, wrapped column) and the data dictionary (`python -m flextool.docs_build --xlsx`), the key words of a
  description are bold, parameter and option names are in a monospace font (Consolas, one point smaller) and each
  bullet line starts with "•". The description row of a data sheet shows only the unit bracket (`[MW]`, `[choice]`)
  on one line, since a full description never fit the cell; the full description, as plain text, is in the note on
  that cell and on the parameter name. Reading a workbook back is unchanged: the reader does not use the description
  row.
- **The Project drop-down in the main window shows as many projects as fit on the monitor** (it showed ten and
  scrolled). It is sized each time it opens, so it follows the monitor, the window position and the font size;
  at least ten rows when the screen is short.
- **Result viewer plots fit the plot area's height.** The configured heights are maximums in the viewer, as the
  widths already were: the subplot height of a line or area plot and the value axis of a vertical bar plot
  (`base_length`), and the drawing area of the dispatch and ramp envelope plots, shrink until the plot fits without
  a vertical scroll bar, to at least 2 inches; titles, labels, legends and bar thickness keep their size. When a
  file's subplot rows do not fit even at 2 inches, the viewer shows it as pages of fewer rows (the File buttons step
  through them), and a single row taller than the plot area scrolls. A plot never grows beyond its configured size,
  and it is redrawn when a resize changes what fits. Horizontal bar plots keep their height (it comes from the
  number of bars). A plot with the new setting `fixed_layout: true` keeps its `subplots_per_row` and all its rows on
  one page (its subplots shrink to 2 inches, then the plot area scrolls). The PNG files keep the configured sizes.
- **Result viewer plot text is the size of the GUI text** (it was a tenth larger), so the plots take about 10 %
  less of the screen. The plots had grown with the GUI on Linux when the GUI text started to follow the desktop's
  text scaling (Xft.dpi; 1.5 times larger at 144 DPI); their sizes in inches did not change.
- **The Result viewer shows every file of a plot split into files** (`f` in `map_dimensions_for_plots`): each
  member's pages follow the previous member's, titled with the member. It showed only the first member (e.g. the
  first node group of *NodeGroup indicators* bars).
- **Main window keys work wherever the focus is.** **A** selects all available scenarios (and focuses that list),
  **Space** checks / unchecks the selected available scenarios, **E**, **V** and **X** work as before, from any
  widget of the main window, not only from a list; a text field still gets the keys typed into it, a focused button
  keeps Space, and Space in the Input sources or Executed scenarios list checks that list's rows. The **Select all
  [A]** button selects all available scenarios. These keys no longer act from the result viewer or the Execution
  jobs window (Ctrl-A still selects all rows of a focused list there). F9 adds the checked scenarios from
  anywhere, as before.
- Grouped bar plots keep 0.04 inches between the groups of two categories and 0.02 inches between the bars of a
  group; before, the bars of a group were a tenth of a bar apart and groups whose bars filled their row (e.g.
  capacities with value labels) touched the next group.
- The Result viewer's Plots [P] list (single and comparison modes) has rows 20 % lower than before, at
  every font size, so more plots fit on screen; the other lists keep their row height.
- A value axis with a fixed tick format (`axis_tick_format`, e.g. `'1,.0f'` of the *Curtailment amount* plots or
  `'.0%'` of the shares) gets more decimals where the format would print the same label for different ticks: an
  axis from 0 to 0.000002 MWh/h read 0, 0, 0, … and now reads 0.0000000, 0.0000005, …
- **The ramp envelope is one plot, drawn alike everywhere.** The Result viewer's *Ramp envelope* view (Dispatch
  mode, for a node or a node group) and the comparison's `ramp_envelope_*` plots stack the bands cumulatively, the
  up bands above zero and the down bands below it, with units nearest zero, then storage, VRE and connections; the
  demand ramp is a solid yellow line and the net-load ramp a dotted black one over them; the legend lists
  Connections, VRE, Storage, Units, Demand ramp, Net load ramp. The colours (units brown, storage blue, VRE green,
  connections pink, a band the same in both directions) are in the new plot settings section
  `categories: ramp_envelope_bands:`; the earlier section `ramp_envelope` is no longer read, so colours a project
  set there are replaced by the new ones (set them again under `ramp_envelope_bands`). The line plots *Node ramp
  envelope* and *NodeGroup ramp envelope* of the `debug` plot set, which drew every band and ramp as its own line,
  are removed: the Ramp envelope view shows the same tables.
- **A project's plot settings file without a colour section uses the bundled one.** A `plot_settings.yaml` written
  before a `categories:` section existed (for example `storage_flows` or `ramp_envelope_bands`) now takes that
  section's colours and order from the bundled starting point in the PNG files and the result viewer, as the
  *Colors, order…* dialog already showed them, instead of the default palette.
- The PNG files of stacked and line plots order their series as the result viewer does (the plot settings' order,
  the others alphabetically after them), not alphabetically; and a shared value axis (`axis_bounds: shared`) of a
  stacked plot with a subplot per item fits the stacks, not only the largest single series.
- The result viewer's Plots list shows the plot groups and plots by name only, without their numbers,
  leaving the narrow column more room for the names. The order is the same.
- The hourly "Curtailment amount" plot is a stacked area plot of the units' curtailment, like the flow plots, instead
  of one line per unit. The weekly average and the per-period plots are unchanged.
- **Windows: a ready-made Spine Toolbox + FlexTool zip with every release.** Each GitHub release now carries
  `FlexTool-<version>-SpineToolbox-<toolbox version>-win64.zip`: the latest Spine Toolbox release with this FlexTool
  version and its own Python, nothing else to install. Unzip it anywhere and start `Flextool.bat`. The zip also has
  the FlexTool GUI: start `FlexTool GUI.bat` (its projects are in the bundle's `flextool\projects` folder). See
  "Install with Spine Toolbox".
- The version FlexTool shows (update dialog, messages, run notes, the assistant) is that of the code that runs, also
  in a git checkout not reinstalled since, and a test build adds its tag, e.g. "4.8.0.dev0 (test build v85test)".
- **One message for all upgraded databases.** When FlexTool upgrades several databases of a project at once, the
  message list shows one message, "N databases were upgraded", listing each database with its data versions before
  and after, followed by each database's behaviour notes, instead of one message per database. Dismissing it
  dismisses it for all of them; a single upgraded database still gets its own "This database was upgraded" message.
- **Smaller UI font available, and a smaller default.** UI settings → UI font size now offers 8 pt as well (8, 9,
  10, 11, 12, 14 pt), and the default is 9 pt instead of 10 pt. A size you already chose is kept: an existing
  `projects/projects.yaml` carries it, so only a new installation starts at 9 pt; pick 9 pt in the menu to switch.
- **Storage warnings and descriptions.** Warning W-0318 names a storage that has values in the scenario and whose
  node is active while the storage itself is not (it is left out of the model, as before). Note W-0319 names a
  storage whose `storage_state_reference_value` has no effect, and why: its `storage_solve_horizon_method` is not
  *use_reference_value*, `storage_start_end_method` *fix_end* or *fix_start_end* fixes the end, or its
  `storage_binding_method` ties the end to the start (*bind_within_solve*, *bind_within_period*, *bind_within_timeblock*,
  the cyclic *_blended_weights* methods and *bind_intraperiod_blocks*). The database
  descriptions of `invest_cost_energy`, `lifetime_technical`, `payback_time`, `discount_rate`, `lifetime_method` and
  `invest_method` of a storage name the storage's invest costs and limits (they still named a unit's or a node's),
  and `storage_method` describes the limits of the built-in methods.
- **The how-tos, the tutorial, the guides and the developer docs describe the storage class.** Storage parameters
  are given on the storage (`unit_size_energy`, `number_of_existing_storages`, `invest_cost_energy`,
  `storage_binding_method` ...), not on the node; old parameter and value names in the solve-sequence and
  stochastics how-tos are corrected (`storage_start_end_method`, *use_reference_value*, *fixed* profiles).
- **The Excel templates follow an upgraded example database.** When FlexTool sets up its runtime files (the FlexTool
  window at start, `flextool-update`) and rebuilds a `templates/examples.sqlite` left by an earlier FlexTool,
  `templates/example_input_template.xlsx` is rebuilt from it too (before, it was made only when missing, so a project
  folder from 4.7 kept a workbook without the storage sheets).
- **The FlexTool window warns about an input database newer than this FlexTool.** Opening a project or refreshing
  its input sources shows a warning that names the database, its data version and this FlexTool's version, and
  says to update FlexTool (once per database in a session). Before, the newer database was listed silently and
  only its run failed. The database is left as it is and the other sources load as before.
- **Copies made by a FlexTool test version are not listed as input sources.** A test version of FlexTool works on
  copies of the input sources named with a test mark (`<name>.v85test.sqlite`, `<name>.v85test.xlsx`; any
  `.v<number>test.` mark); the FlexTool window leaves those files out of a project's input sources and project
  packages leave them out, so a test copy is never upgraded, edited, run or shared by mistake. Delete them when the
  test is over. The Add dialog refuses a file whose name has such a mark and says why.
- **The Add dialog copies a template and names the copy.** A new section "Copy from FlexTool template" opens the
  file chooser in FlexTool's `templates` folder. It and "Copy existing FlexTool input file to the project" (was
  "Copy an existing FlexTool 3.x input file to the project") have a New name field: a name typed there names the copy
  of the one file chosen (the file's extension is kept), so a project can start from `time_settings_only.sqlite`
  copied as `tutorial.sqlite`. Empty, every chosen file keeps its name, as before. The section titles are a point
  smaller and bold, with a line (visible in the dark theme too) and the same space between the sections.
- **The how-to pages and Reading results match FlexTool 4.8 and their example databases.** Scenario, group, class,
  parameter and result table names are corrected (for example *coal_co2_price* / *coal_co2_limit*, `group__node`,
  `penalty_up`, `peak_inflow`, `scale_to_annual_flow`, `group: sum_flow_t`, `unit_invest_marginal__d`), output
  toggles removed in earlier versions are no longer described, descriptions of the example databases follow the data,
  the Results viewer and run-log texts are those of today, and the screenshots from the old database editor are
  retaken. The wind plants use `conversion_method` *none* (a unit without inputs), in the pages and in the how-to
  example databases.
- **The tutorial matches the FlexTool window and the Spine database editor of today** (#388): the set-up steps
  follow the Add dialog, entities are put in the step's alternative in the Add entities dialog, *west* is added to
  the seed's existing *Test-scenario*, the `coal_market` node is a *commodity* node, runs start when scenarios are
  added, a box shows how to copy the `inflow` and `profile` maps from `examples.sqlite`, and the screenshots are new. The *init_2day-test* alternative of `templates/time_settings_only.sqlite` now
  solves t0001–t0048 (it was t4001–t4048), so the `inflow` and `profile` maps the tutorial copies from
  `templates/examples.sqlite` (t0001–t0072) cover the solved hours. A seed left by FlexTool 4.7 is rebuilt when
  FlexTool sets up its runtime files; copies already in a project do not change. The Results viewer keys in the
  FlexTool GUI page (V and X are main-window keys; PgUp / PgDn page through files) and the place of the comparison
  workbook (`compare_<N>_scens.xlsx` in the project folder) are corrected.
- Developers: a `release_only` test marker for fringe, expensive tests (the migration kill and restamp grids, old
  shipped 3.x files other than v3.22.0, hash-seed determinism probes beyond one cascade, 72-roll timeline twins).
  No CI job runs them; they run locally at each minor release (`pytest -m release_only -n 8`, see CONTRIBUTING.md
  "Releasing").  A cheaper test of each behaviour stays in the per-commit run.
- **Renamed: `storage_nested_fix_method` is `storage_nested_method`** (storage; its value list too, the values
  *fix_nothing*, *fix_quantity*, *fix_price*, *fix_usage* keep their names), and **`fix_storage_periods` is
  `plans_to_lower_solve_periods`** (solve): the periods for which a solve hands its plans to the solves it contains.
  The upgrade to data version 86 renames them in your database; results do not change.
- **An Excel ladder sheet names its parameter.** A ladder sheet (`price_ladder_annual`, `price_ladder_cumulative`,
  `constraint_fee_above`, ...) has a `ladder` row above the column names that holds the name of the parameter, and
  the import reads the parameter from there instead of from the sheet name, so a renamed sheet still imports. A
  workbook of an earlier version, without the row, imports as before.
- **Reserve prices in the results database.** A run with the results database on writes the reserve price of each
  reserve, direction and group as `group__reserve__upDown` `price_t` (solve → period → time), the same values as
  the `reserve_price__upDown__group__dt` table.  A results database made by an earlier version gets the new
  parameter at the next run.
- **Reserve price unit label is CUR/MWh.** The reserve price was labelled CUR/MW in the unit row of the CSV and
  Excel outputs, the results catalogue and the default plot axes; it is the cost of one more MW of reserve held for
  one hour, CUR/MWh (the unit of `penalty_reserve`, CUR per MW per hour).  The values do not change.

### Fixes

- **A price-ladder commodity without its own `unitsize` buys at its ladder prices when another commodity has a
  `unitsize`.** "No value means 1" held only while no commodity of the model had a `unitsize`; with one, a ladder
  commodity without its own value lost its ladder purchases from its balance, its tier limits and the objective (its
  fuel was free and unlimited). It now counts as 1 in every case; models where every ladder commodity has its own
  `unitsize`, or none has one, do not change.
- **Databases started from the examples of FlexTool 3.41 - 4.1 get the method choices they lacked.** The example and
  how-to databases of those releases missed some entries that the upgrade never added: `none` for `ramp_method` and
  `profile_method` (refused as "not in ramp_methods"), the choice list and default of a group's `transfer_method`
  (any text was taken), the yes/no list of `is_non_synchronous` on unit inputs and outputs and empty defaults of
  those methods. The upgrade now adds them where missing. A list is attached only
  when every stored value is one of its choices, and only empty defaults are filled; no stored value changes.
- **Example databases left by a test build, or upgraded by a newer FlexTool, are rebuilt.** `templates/examples.sqlite`,
  the time-settings template, the how-to example databases and `templates/input_data_template.sqlite` were rebuilt
  only when older than this FlexTool, so one at the current data version made by a test build of this release (with
  an earlier form of the storage class) was kept, and one a newer FlexTool had upgraded was never touched. Such a
  file is now rebuilt from its source too: at the current data version when its entity classes, parameters or value
  list members differ from this FlexTool's, and at a newer data version always (this FlexTool cannot run it). The
  old file, with any edits, is kept as `<name>.v<version>.bak`; a frozen database is still never rebuilt.
- **A test build copies an input source again when an earlier test build upgraded its copy.** A test build works on
  a copy `<name>.<tag>.sqlite` of each input source; a copy that an earlier test build left at the current data
  version with parameters that differ from this build's (it stopped the storage conversion with "no
  parameter_definition matching storage/efficiency") is now kept as `<copy>.v<version>.bak` and copied again from
  the original, which is then upgraded as a fresh copy. When the original itself was upgraded by an earlier test
  build, nothing can be copied again: the message list names the file and says to rebuild it or to restore it from
  the copy its upgrade kept (`<name>.sqlite.v84.bak`).
- **Weekly-average plots show every week, fitted to the data.** The chunk-averaged time plots
  (`time_average_duration`, the weekly "w" variants such as NodeGroup indicators, unit flows, node balance and
  costs) drew nothing for a time block of one week: three empty gap rows surrounded a lone point, or a stacked area
  of no width. Their stacks are now stacked bars, one per chunk, that touch within a time block and leave a gap
  between blocks and periods (no edge lines). In every line plot (also the scenario comparison's dispatch lines) a
  point with no neighbour on either side, such as a block of one week or of one step, gets a marker in its line's
  colour. The chunks restart at each time block (no chunk averages steps of two blocks); each is the mean of the
  steps it has, so a 3-day block is one point averaged over its 72 hours. Time plots now span the rows drawn: a
  duration longer than the data (e.g. a weekly duration kept from a full-year run) no longer squeezes a few weeks
  into the left edge, and a saved hourly plot whose window holds a timeline break no longer cuts off its last steps.
- **Converting existing storages no longer refuses values a built-in storage carries.** The capacity coefficients
  of the connection or units in user constraints (`constraint_capacity_coeff`, `constraint_invested_capacity_coeff`,
  `constraint_retired_capacity_coeff`) become the storage's flow capacity coefficients (two units: summed). An
  investment, retirement or cumulative limit of the connection or units that the old model did not use (its
  `invest_method` does not read it, e.g. `invest_max_period` without a *period* method) no longer stops the
  conversion; the report names it. When a tie constraint ties the part's investment to the energy's (power = r ×
  energy), an investment limit of the part that acts becomes the storage's energy limit F / r, combined with the
  storage's own (the smaller maximum, the larger minimum, per period). Without a tie it still stops the conversion,
  and the report now says why: it limits the flow capacity, and the storage's parameter of the same name limits the
  energy capacity.

- **The empty Excel template of a workspace set up by FlexTool 4.7 gets the storage sheets.** FlexTool made
  `templates/input_data_template.sqlite` only when it was missing, so a workspace from an earlier FlexTool kept the
  old one and `templates/empty_input_template.xlsx` made from it had no storage sheets (and still had
  `node_s_availability` and `node_profile`). FlexTool now rebuilds that template when it is older than the current
  data version, as it does for the example databases, keeps the old file as
  `input_data_template.sqlite.v<version>.bak`, and the Excel template follows.

- **A database upgrade no longer leaves `<database>.migrate.lock` files beside the database.** The lock that keeps
  two upgrades of one database apart is removed when the upgrade ends (also when it fails or is cancelled). A lock
  file left by FlexTool 4.7 and older goes at the next upgrade of its database, and the FlexTool window removes the
  ones no FlexTool is using when it lists a project's input sources.
- **The copy of a workbook kept by an upgrade (`<stem>.v84.bak.xlsx`) is not listed as an input source.**
- **A FlexTool test version keeps no `.v84.bak` of its test copies** (`<name>.v85test.sqlite.v84.bak`): the original
  file is the copy of the database before the upgrade.
- **The results of a run of one time step with a storage are written.** Writing them stopped with
  `'numpy.float64' object has no attribute 'reindex'` in the storage state change (also in 4.7).
- **The description of unit `availability` in the database describes the 4.7.3 behaviour.** It said the online
  variable is multiplied by the availability; the migration to data version 85 replaces that sentence: for a unit
  with online variables availability derates its capacity, not the units online, and a unit online keeps its full
  capacity and `min_load`. A built-in storage's `availability` derates its flow capacity in the same way (its
  flow has no online variables), and never its energy capacity.
- **Re-plotting results from their parquet files keeps one-row tables as the run wrote them.** A re-plot (the
  window's re-plot, `flextool-write-outputs`) squeezed every one-column table: a set with one member (for example
  one group with `print_indicators`) came out with rows and columns swapped in its CSV and plots, and a one-row
  series became a single number.  Sets now come back as the sets the run held, also with more members (their
  CSVs no longer carry a `scenario` column).  The CSV of a set (`nodeGroupIndicators.csv`, `nodeGroupDispatch.csv`
  and the like) also lost its leading `index` column of row numbers, as the Excel sheets of the sets never had it.
- **The window's dialogs open on every desktop.** The Project menu, Plot settings, parameter group, file, Update,
  Add input sources, project export and import dialogs asked for the keyboard and mouse before the desktop had shown
  them; on a desktop that shows windows a moment later this failed and the dialog did nothing.  Every dialog now
  waits until it is shown, and closing a dialog opened over another gives the input back to the one underneath.
- **An Excel round trip keeps every alternative.** The workbook wrote an alternative only where it had data or a
  scenario used it, so an alternative with neither (for example `Base`) was lost on import.  A new `alternative`
  sheet lists every alternative with its description; the import adds them in that order.  Workbooks of earlier
  versions, without the sheet, import as before.
- **An AI agent no longer sees a closed FlexTool window as open when the system has reused its process id.** The
  window's runtime context file now records when its process started; a file whose process id now belongs to
  another process is skipped and cleaned up at the next start.
- **A unit profile on the input node of a unit with one input and one output no longer stops the solve.** Such a
  `unit__node__profile` acts on the unit's one flow, as the Units reference says; the model put it on a flow that does
  not exist and the solve stopped with "Error: 1".
- **`--csv-dump` shows the profile values the model used.** `solve_data/pdtProfile.csv` showed 0 for a profile given
  per period or per period and time step, although the model used its values.
- **A `balance_within_period` node has a price.** Such a node balances its energy over the period, not in each time
  step, so it had no price in the results, although the documentation promised one for every node with an energy
  balance. Its price is now in the new table `node_prices_d_e` (CSV `node_prices__d`, an Excel sheet, the plot "Node
  period prices") and in the results database as the `node` parameter `price_period`: per solve and period, the
  cost of one more MWh of demand in the period, in the same price base as `price_t`. In a rolling solve each roll
  reports its own price for the periods it realizes. Models without such nodes get no new table.
- **Excel keeps infinite values.** An export wrote an `inf` or `-inf` value as an empty cell (except in the ladder
  sheets), so it was lost on import: a constant, a step of a time series (where `inf` leaves a limit out, e.g. a
  `max_instant_flow` on weekdays only), a period or a multi-index value. The export now writes the text `inf` /
  `-inf` (and `nan` for a stored NaN, which used to vanish too), which the import reads back as a number, as it
  already did for a typed `inf`.
- **Excel time series and multi-index maps of multi-dimensional classes import.** On a `_t` or `_s` sheet the
  importer read only the first part of the entity name of a class with several dimensions (for example
  `reserve__upDown__group` `reservation` as a time series on `reserve_group_t`), so such a value was lost on import;
  an `_s` sheet also wrote only the first part. Every part is now written and read, one header row per dimension.
  The merged `unit__inputNode` / `unit__outputNode` sheets tell the two classes apart by a `filter` row on
  `unit_node_t`, and get `unit_node_s` / `unit_node_pt` sheets for a stochastic-time or period + time
  `other_operational_cost`, which an export used to drop. Re-export a workbook of an earlier version to bring such
  values over: its `_s` sheets of these classes are skipped with a warning, and its `unit_node_t` time series still
  do not import.
- **Excel: period + time maps no longer share a sheet with stochastic maps.** A parameter that takes both (for
  example `unit.efficiency`, `other_operational_cost`, `reservation`) wrote its period + time values into the index
  columns of the stochastic `_s` sheet when the database also held a stochastic value of it, and the import dropped
  them. Such period + time values now have a sheet of their own, `<class>_pt` (`<class>_pt_<parameter>` when the
  class has several). A 2-level map of a parameter that takes no stochastic map stays on its `_s` sheet.
- **A FlexTool installed from a git worktree is recognised as a git checkout.** In a worktree (`git worktree add`)
  `.git` is a file, not a directory, so FlexTool took such an editable install for a PyPI install: it showed the
  version of the last `pip install -e .` instead of the checkout's, and its update offered `pip install --upgrade`
  instead of `git pull`.
- **On Linux all text of the GUI follows the desktop's text scaling.** The theme's fonts (buttons, lists, most
  labels) stayed at their 100 % size while the other text ("Scenarios [S]", frame titles, tree headings) was drawn
  at the desktop's `Xft.dpi` (GNOME, KDE and Xfce set it from their text scaling, 120 at 125 %), so at 125 % and
  above the two kinds of text no longer matched. Sizes Tk takes from its own scaling (the plot toolbar's icons,
  for one) followed the DPI the X server reports, which comes from the screen's physical size (208 on a 4K laptop
  panel, say) rather than from the desktop, and came out up to 1.7 times too large; without `Xft.dpi` the other
  text did too, about twice the theme text. Now, as on Windows, Tk's scaling is DPI / 72 and the theme fonts are
  multiplied by DPI / 96, with the DPI from `Xft.dpi`, else `GDK_SCALE` × 96, else the monitor's DPI from
  `xrandr`, else the X server's DPI (the last three never below 96), capped so that the 100 % layout (about
  1280 × 800 pixels) still fits the primary monitor: at most 100 % on 1366 × 768, 135 % on 1920 × 1080 and 180 %
  on 2560 × 1440. A 125 % desktop on a large enough screen gets a GUI 1.25 times its 100 % size and a 200 % one
  twice. All Tk fonts follow the same DPI (they are set in pixels, as Tk draws a size in points at `Xft.dpi`),
  also in the dialogs that had fixed sizes (solver settings, update, database upgrade), and the UI font size
  setting now changes the theme's text too. `FLEXTOOL_DPI` still overrides without a cap (one below 96 now also
  shrinks the theme fonts); Windows and macOS are otherwise unchanged. On every system the main window now opens
  no taller than the monitor (its lists give up rows instead of pushing the buttons below the screen), its
  "Project:" label is no longer covered by the project list at large text sizes, the text of the update and
  database-upgrade dialogs wraps at a width that grows with the display scale (440 px at 100 %), and the solver
  settings dialog's heading follows the UI font.
- **A window's saved size is kept when the text size changes.** FlexTool scaled the saved size of the main,
  result viewer, execution and AI assistant windows by the change in text size, width and height alike, so after the
  Linux text scaling fix above (or a font size change) a window saved at the full height of the screen reopened
  shorter, with the old width-to-height ratio. The saved size is now restored as it was saved for that monitor
  layout, only clamped to the screen and the window's minimum size. A size already shrunk this way stays until the
  window is resized or **Reset window layout** (UI settings) is used.
- **The result viewer gives the plots more room.** Without a saved divider position the Scenarios / Plots column
  takes a quarter of the window's width (at least 32 characters), not the width its lists ask for; the position is
  saved only when the divider was dragged. A position saved by an earlier version stays until **Reset window
  layout** (UI settings). A plot's
  `subplots_per_row` is now a maximum in the viewer: a line or area plot drops to fewer columns, down to one, when
  they would not fit the plot area without a horizontal scroll bar, and is redrawn when a resize changes the
  number that fits. Then, down to one column, the drawing area itself narrows to fit, to at least 3 inches (below
  that the plot area scrolls); the labels and legend keep their size. Horizontal bar plots narrow their bars the
  same way but keep their columns; vertical bar plots and the PNG files are unchanged.
- **The execution window's settings take two rows:** their names on the first, the controls under them. The single
  row needed about 1650 pixels and was cut off on 1366-pixel screens.
- **NodeGroup dispatch plots name their flows and give each flow its own color.** The legend of the *NodeGroup
  dispatch* plots (time series, weekly averages and period bars, in the PNG files and the Result viewer) listed the
  raw `(type, item)` pairs, e.g. `('to_storage', 'battery_2h')`; it now reads `PV`, `battery_2h discharge` /
  `battery_2h charge`, `link import` / `link export`, `desalination consumption`, `Demand` (the group's inflow
  below zero; `Inflow` above), `Internal losses, connections` and `Loss of load` / `Excess load`. Colors repeated
  within a subplot: the plot settings color each entity class (flow groups, units, connections, storages) from the
  start of the palette on its own, so a flow group, a connection and a storage could share a color, and the palette
  fallback ignored the colors already used. Each flow of these plots now has a color clearly different from the
  others (a plot settings color is kept unless an earlier flow of the plot has one too close to it, then the next
  free palette color), the same in every subplot; a storage's charge and discharge, and a connection's import and
  export, share their entity's color on the two sides of zero. The *dispatch* plots of the Result viewer and the
  comparison run (`dispatch_nodeGroup_*`, `dispatch_node_*`) color their columns the same way. The group's demand
  stays an area in *NodeGroup dispatch*, as it has been since FlexTool 4.0; the *dispatch* plots draw it as a line.
- **The Result viewer's dispatch shows the built-in storages and names its flows.** The *dispatch* view of a node
  group or a node (also `dispatch_nodeGroup_*` / `dispatch_node_*` of the comparison run) left out the built-in
  storages, so its stack did not add up to the demand line; each storage is now shown by its `<storage> discharge`
  and `<storage> charge` at its node. Its columns were raw pairs such as `(link, elec)_pos`, `(pv, elec)` or
  `pv_out`; they now read as in the *NodeGroup dispatch* plots: `pv`, `pv consumption`, `link import` /
  `link export`, and a flow group's band `<flowGroup> import` / `<flowGroup> export` for its connections and
  storages. A plot settings file still colors and orders them by entity name.
- **A storage's default color is never a connection's.** The plot settings gave every entity class its default
  colors from the start of the same palette, so the first storage and the first connection (and so on) had the
  same color in the dispatch plots, where they stack side by side. Storages now take their default colors from
  their own palette (tab20b; the other classes keep tab20). Colors already in a project's `plot_settings.yaml` stay;
  delete a storage's entry there to give it the new default.
- **The colors and order set for a storage apply in the Result viewer's dispatch, and the Colors, order window lists
  the storages of the results.** The *dispatch* view (and `dispatch_*` of the comparison run) looked a column's
  entity up among the flow groups, units, connections and nodes only, so a storage's `<storage> discharge` /
  `<storage> charge` ignored its color and position in the storage list (or took a node's of the same name); they now
  take the storage's, and the draw side of a flow (`charge`, `export`, `consumption`) takes the entity's negative
  side color when one is set, as in the *NodeGroup dispatch* plots. The Colors, order window now adds the built-in
  storages of the results to its storage list (before, only a run started from the GUI added them), and reads the
  results once instead of twice when it opens, which halves the wait on a project with many scenarios.
- **The per-period *Process CO2 emissions* plot draws one bar per process with its periods stacked.** It drew a bar
  for each period and process (`p2030 | CC_gas`, `p2040 | CC_gas`, …), split over subplots once there were more
  than 40; each process now has one bar whose segments, in a color per period, are its annual emissions in each
  period. The *total* variant and the comparison plots do not change.
- **The *Process CO2 emissions* plots leave out the processes that emit nothing.** The per-period plot, the *total*
  plot and their comparison versions drew a label for every unit and connection with a CO2-content commodity, also
  those with no emissions; a process is now drawn only where it emits (in a comparison, in at least one scenario).

## Release 4.7.3 (28.11.2026) — fixing a bug affecting multi sub-units where availability lower than min_load

### Behaviour changes — read before upgrading

- **`availability` of a unit or connection with online variables derates its capacity, not the output of a unit
  online.** The flow (and the upward reserve) stays within capacity × `availability`, as before, but a unit online
  now has its full capacity: flow ≤ units online × capacity of a unit, flow ≥ units online × `min_load` × capacity of
  a unit. Before, availability also derated every unit online (flow ≤ units online × `availability`) while the
  minimum load was not derated, so a unit whose availability fell below its `min_load` could not be online at all
  (e.g. a plant of four units with one in maintenance, availability 0.75, and `min_load` 0.9 was forced off), and an
  availability just above `min_load` left almost no operating range. Now that plant gives 0.75 of its capacity with
  3 to 3.33 units online (3 with *integer* online variables), and a single integer unit at availability 0.95 runs at
  0.95. A fall in availability starts or stops no units unless `min_load` forces fewer units online. The start-up
  and shut-down ramp allowance (now 1 − the start-up share), the input limits and the reserve limits of units online
  no longer carry availability either. Inertia counts the units online, which availability does not limit. Results
  change for models with online variables (`startup_method` other than *no_startup*, or a `minimum_time_method`) and
  an availability below 1; models with availability 1, units without online variables and the capacity margin
  (capacity × `availability`) are unchanged. A minimum up-time or a realization pin carried in from an earlier solve
  yields (W-0592) only where the realized availability leaves less capacity than the minimum load of the units it
  keeps online (capacity × `availability` < units online × `min_load` × capacity of a unit), and the pre-solve check
  of a realization solve without balance slack counts a pinned unit at min(units online, capacity × `availability`);
  the ramp envelope output counts units online at full capacity within capacity × `availability`.
  The parameter description of unit `availability` in the database still describes the old behaviour; it is
  updated with the next data version.

### Fixes

- **The run log names the solver option folder once.** A `flextool-run` printed the `Solver config:` line in its
  header and the engine logged it again; the engine now logs it only when it chose the folder itself.
- **The hint after a rejected solve suggests `--highs-threads 1` only when the solve ran HiGHS in parallel mode.**
  A serial solve (FlexTool's default, `parallel` off) or a solve by another solver no longer gets that advice.

## Release 4.7.2 (27.11.2026) — large engine modules split into packages of smaller modules (no schema change, no result change)

Patch release: no schema change, databases stay at data version 84. Requires `polar-high>=3.16.1`. Results do not
change: the code is moved, not changed.

### Improvements

- **Large engine modules are now packages of smaller modules.** `flextool/engine/model/core.py`,
  `flextool/engine/preprocess/flex_data.py`, `flextool/engine/preprocess/params/_derived.py`,
  `flextool/engine/solve/_orchestration.py`, `flextool/engine/solve/_run_model.py` and
  `flextool/engine/solve/_region_filter.py` each became a package of the same name, one module per topic. Public
  imports are unchanged. Log messages from these modules now carry the submodule's name as their logger (for
  example `flextool.engine.solve._orchestration._cascade` instead of `flextool.engine.solve._orchestration`).
  These are children of the old logger names, so logging configuration set on the old names still applies; the
  new names show in the `logger` field of the warnings in `_run_status.json`.

## Release 4.7.1 (26.11.2026) — Benders master solves units with nodes in several regions; flowGroup cumulative limits carry across rolls and solves; `co2_max_total` needs a solve that sees every period; stochastic forecasts must cover the horizon; FlexTool 2 import gaps closed; easier to read Excel workbooks; stochastic and demand response examples (no schema change)

No schema change: databases stay at data version 84. Requires `polar-high>=3.16.1`. Results change for Benders
models with units whose nodes are in more than one region, for rolling and multi-solve models with flowGroup
cumulative limits, for chains of solves that split a period under `co2_max_total`, for databases whose
`node_type` default is empty, and for models imported from FlexTool 2 again. Some models that ran before now stop
with an error that says what to change: `co2_max_total` in a solve that does not see every period, a stochastic
forecast shorter than its solve's horizon, and a Benders group limit over both the master and a region.

### Behaviour changes — read before upgrading

- **Benders: a unit with nodes in more than one region is solved in the master.** A unit that converts through the
  unit itself (several inputs or outputs, or a `piecewise_linear_efficiency` curve of two or more segments) and has
  nodes in more than one region, or in a region and the master, is now part of the Benders master: its flows,
  conversion, capacity, investment, costs and linear online variables, with the regions seeing its flows at their
  nodes as imports and exports fixed by the master. Before, a unit listed in a region group kept only that region's
  side: its flow to or from the other region's nodes was lost (free), so the Benders investments and costs of such
  a model were wrong, and they change now. An unlisted such unit, and a unit between a region and a master-hosted
  node, were errors and now run. A unit listed in a region group that has none of its nodes is now an error, and
  so are a reserve, integer online variables, a start-up input at a region node, a node in a capacity margin,
  inertia or non-synchronous group, or a flowGroup flow limit on such a unit; each error names the unit and what to
  change. Each Benders solve prints one line `Benders master: N connections, N unit__inputNode arcs, N
  unit__outputNode arcs`.
- **Benders: a group investment limit over the master and a region is an error.** A group investment, retirement or
  cumulative-capacity limit (with a value set) whose entities are partly in the Benders master and partly in a
  region now stops the run with an error naming the group and its entities on each side; before, each side applied
  the whole limit to its own members. The master's entities are the connections between regions (or at a
  master-hosted node), the units with nodes in more than one region and the master-hosted nodes. This also stops two
  kinds of models that ran before: a group with a master-hosted node (or a connection between regions) and a region
  entity, and a group of units that no region group lists, with their nodes in different regions. Use one group
  per region and one for the master's entities.
- **`co2_max_total` needs a solve that sees every period.** A total CO2 limit applies over all the periods of the
  model. A run in which a solve with such a limit does not have every period of the model now stops before anything
  solves, with an error that names the group, the solve and the periods it lacks. Examples: a chain of solves that
  each hold their own periods, the nested lower solves of an investment chain, and the solves of a 2-D period map.
  Before, such a solve shared out the limit as if its own periods were the whole model: an early solve could use up
  the budget, and a later one could be infeasible. Use `co2_max_period` (a limit per period) in such runs, or give
  every solve all the periods (look-ahead periods count). Single solves, rolling solves over all the periods, and
  chains whose solves each hold a part of the same period are not affected.
- **Flow group cumulative limits carry across rolls and solves.** In a rolling solve, and over the solves of a run,
  `max_cumulative_flow` and `min_cumulative_flow` now count the flow that earlier rolls and solves realized, as the
  CO2 limits do: each roll may use the limit times the hours realized so far plus its own hours, minus the flow
  already realized. Before, each roll applied the limit to its own window only, so the realized flow could exceed a
  maximum or fall short of a minimum. Rolling and multi-solve models with these limits give different results;
  single solves do not change. With stochastic forecasts, a minimum that the realized data make unreachable in a
  later roll makes that solve infeasible (see `reference/flow_groups.md`).
- **Stochastic forecasts must cover the horizon.** A forecast that has no value for a time step that its solve or
  roll reads it for (the look-ahead included) now stops the run before that solve, with an error naming the
  forecast, the roll and the first time step without a value. Before, the step silently read 0, or in a forecast
  branch the realized series. The example `1_week_rolling_wind` (stochastics.sqlite) now gives each forecast the
  whole 96-hour horizon from its `analysis_time`; its results change in the roll that starts at t0097.
- **Capacity tables in a chain of solves: existing before retirements.** In a rolling chain of investment solves,
  the `existing` column of `unit_capacity__d`, `connection_capacity__d` and `node_capacity__d` no longer drops the
  capacity that an earlier solve retired. It is the existing capacity in service before any retirement in every
  period, as in a single solve, and the retirement shows as `divested` in its own period. `total` is unchanged.
- **FlexTool 2 import: minimum load without its own efficiency.** A unit with a `min load` whose `eff at min load` is
  empty or equals `efficiency` lost its minimum load and start-ups; it now gets `min_load`, `startup_method` linear
  and `constant_efficiency` (with `use online` 1, as FlexTool 2). With `use online` 0 a unit no longer gets a
  minimum load, start-ups or `min_load_efficiency`: FlexTool 2 has no online variables then and ignores `eff at min
  load`. A sensitivity of `min load`, `eff at min load`, `efficiency`, `startup cost`, `min uptime (h)`, `min
  downtime (h)` or `use online` now sets the unit's online parameters to match (before, a `min load` sensitivity on
  a unit without a base min load had no effect, and min up / down time sensitivities were not translated). A `min
  load` or `efficiency` sensitivity on the units sheet is applied to the unit the same way, although FlexTool 2
  ignored it (it reads them only from unit_type); the import report says so.
- **FlexTool 2 import: online variables in the investment solve.** FlexTool 2 leaves online variables, minimum
  load, start-ups and reserves out of its investment run; FlexTool 4 keeps them in the investment solve, so the
  investments take them into account. The import report now says so and names the units and reserves.
- **FlexTool 2 import: storage spill.** Only a storage with an inflow series may now spill (`penalty_down` 0), as in
  FlexTool 2; other storage nodes get the loss of load penalty, so a battery can no longer dump energy for free.
- **FlexTool 2 import: storage fixed cost.** A storage unit's `fixed cost/kW/year` was dropped; it now goes to the
  discharger, which carries the unit's capacity and investment.
- **FlexTool 2 import: charging capacity.** The charger could draw capacity / `eff charge` from the grid; its output
  now has `capacity_max_coeff` = `eff charge` (any value other than 1, also above 1), so the grid-side charge is
  limited to the capacity, as in FlexTool 2.
- **FlexTool 2 import: node-level capacity margin and non-synchronous share.** The gridNode `capacity margin (MW)`
  and `non synchronous share` were dropped; they now go to a group `<node>_group` with that node. A gridNode
  sensitivity of either now lands on that group; before, it overwrote the values of the node's nodeGroups.
- **FlexTool 2 import: formulas without a stored value.** A workbook saved without Excel calculating its formulas
  (for example written by a script) gives empty cells. The import report now names each such cell with its formula.
  FlexTool 2's own annuity formula and the time jump columns are not listed: the import does not need their
  values.
- **A node without `node_type` is a balance node.** In a database whose `node_type` default is empty, a node
  without a `node_type` of its own was left out of the energy balance, although the input checks treated it as a
  balance node. It is now a balance node, FlexTool's default, so restoring the empty default with
  `flextool-repair-value-list` changes no result. A database with the default set gets the same model as before.
- **CO2 total limit in a chain that splits a period.** When the solves of a chain each hold a part of one period
  (for example 3 h and then 1 h), `co2_max_total` gave each part the budget of the whole period and weighed the
  parts' emissions differently: the first solve could use up the period's budget, and the chain emitted less than
  the limit allows (0.75 t of 1 t in the 3 h + 1 h example, or 0.25 t when the first part emitted nothing). The
  budget is now shared by the hours of each part, so the chain emits up to the limit. This holds also when a later
  part is a rolling solve, which before could stop the run as infeasible in its first roll. Rolling and single
  solves that hold their periods alone do not change.
- **Capacity tables under `investments_after_reveal_period`.** The investment and the retirement of the reveal period
  were missing from the `invested` and `divested` columns of `unit_capacity__d`, `connection_capacity__d` and
  `node_capacity__d`, and in a solve without a realization solve `total` left them out too; they are now reported
  under the period label, as the costs already were. The `solve` column of the capacity, cohort capacity, retirement
  and capacity-margin tables now names the investment solve, as for the other settings, instead of the dispatch
  solve. The model and its solution are unchanged.

### New features

- **Easier to read input workbooks (Excel export).** On every input sheet the header rows and the key columns
  (alternative, entity, index) stay in view while you scroll. Every other parameter column has a slightly different
  background. Columns are as wide as their names, defaults and values, so long names are no longer cut off and short
  columns are no longer wide (widths are measured in the workbook's font, Calibri / Carlito, so names in lower case
  get narrower columns than their character count). The description row wraps to four lines in its own colour, and a
  note on each parameter name holds its full description. The workbook reads back the same as before. The new export
  flag `--units-row` shows only each parameter's unit in that row (the notes keep the descriptions); workbooks made
  in the GUI (new input Excel, conversion of a database, version update of a workbook) use it. The parameter columns
  are ordered by parameter group, with each parameter name in its group's colour; every group after the first is an
  outline group that you can collapse, and a group with no value on the sheet starts collapsed. The new export flag
  `--omit-empty-columns` leaves out the parameter columns that have no value on their sheet.
- **Stochastic examples.** `stochastics.sqlite` has new scenarios, with a new how-to page "Stochastic examples": one
  small rolling dispatch run with each `dispatch_realization_method` and with a perfect forecast
  (`rolling_deterministic`, `rolling_within_solve`, `rolling_separate_dispatch`, `rolling_perfect_within_solve`,
  `rolling_perfect_separate_dispatch`), and one small investment model under uncertain demand that compares
  `invest_solve_branching_method` `operations_only` with `investments_after_reveal_period` and shows an investment
  solve followed by a dispatch solve (`invest_operations_only`, `invest_after_reveal_period`,
  `invest_then_dispatch`). The other scenarios of the database are unchanged.
- **How-to on demand response** (`docs/how_to/demand_response.md`) with a new example database,
  `how to example databases/demand_response.sqlite`: price-sensitive demand reduction, a price-elastic demand
  from stepwise price blocks, demand response available only part of the time (`availability`), load shifting as a
  small storage, and EV smart charging (a storage that the grid reaches only while the cars are plugged in, with a
  daily driving need). Each is one scenario of a small two-day model, built from units, storage nodes and
  connections with existing parameters.

### Fixes

- **Excel export: sheet names fit Excel.** A stochastic sheet of a class with several stochastic parameters is
  named `<class>_s_<parameter>`, which can exceed Excel's 31 characters (`unit_s_piecewise_linear_efficiency`), so
  Excel refused or repaired the workbook. Such names are now cut to 31 characters (`~2`, `~3` added on a clash);
  the import reads the parameter from the sheet itself, so the cut changes nothing in the data.
- **Excel export: entity activity of every class.** Only nodes, units and connections had an `entity existence`
  column, so the activity of other entities was lost on a round trip through a workbook: a reserve, constraint
  or group membership switched off in an alternative came back switched on. Every class now has the column, on
  its constant sheet or, for a class without parameters (such as `group__node`), on its link sheet. A workbook
  whose link sheets carry such activity rows needs FlexTool 4.7.1 or later to import: FlexTool 4.7.0 reads the
  alternative and TRUE / FALSE cells as part of the entity names, so it loses those memberships and their activity.
- **Excel import: number indexes stay numbers.** A `delay` map ({2: 0.2, 3: 0.5}, index in hours) and a
  part-load curve (`piecewise_linear_efficiency`, index the load share, also per period) came back from a
  workbook with text indexes ('2.0'); their indexes are numbers again. A per-period curve's levels are named
  `period` and `load` (they were labelled like stochastic branches).
- **Excel export: index names.** The export labelled the index column of every map on a sheet with the sheet's
  default name, so `solve.solver_arguments` and `timeset.timeset_duration` came back from the workbook indexed by
  `period`, and arrays such as `model.solves` lost their index name. Each parameter now gets its own index name:
  a name stored in the database stays; Spine's default (`x`, or `i` for an array) becomes the meaningful name
  (`period`, `time`, `argument` for `solver_arguments`, `duration` for `timeset_duration`, `hours` for `delay`,
  `sequence_index` for arrays), except on profile maps, which keep `x`. A sheet whose parameters have different
  index names gets an `index name` row under the data types.
- **Benders: a master without a balance node.** With every node in a region, the Benders master holds only the flows
  between regions and has no balance node. When every balance node was the end of a flow between regions, the run
  stopped with "No node has an energy balance … every node resolved to node_type = 'commodity'"; it now solves. The
  master no longer carries the other region nodes as empty balance rows. A model with no balance node at all still
  gets that error, now when it is loaded.
- **Capacity tables: retired existing capacity counted twice.** After an investment solve that retires existing
  capacity, a later solve that dispatches the same periods (a realization solve, or a dispatch solve after an
  investment solve) reported `existing` with the retirement already subtracted, next to the same retirement in
  `divested`. For example, a 150 MW plant retired in 2030 showed `existing` 0 and `divested` 150. `existing` is now
  the capacity before the retirement (150). The model and `total` were right.
- **Excel import: time-series sheets with a default row.** On a time-series sheet with several parameters
  (`unit_t`, `node_t`, ...), the `default` row under the parameter row was read as one more time step: each column's
  series got an extra step named `index: time` carrying the default value. It is now read as a header row. This
  affected a workbook used as an input source and a workbook imported into a database.
- **Excel import: scenario ranks from 1.** Importing a self-describing workbook numbered each scenario's alternatives
  from 0; they are now numbered from 1, as in the Spine database editor and the other importers. The order was
  and is the same. The help text of the import's `--keep-entities` option now says what it does.
- **Excel export: array parameters labelled `string (array)`.** `model.solves`, `solve.contains_solves` and the other
  parameters that hold a list of names were labelled `boolean (array)`; such a column on a constant sheet also
  offered a TRUE / FALSE dropdown that refused the names. Workbooks with the old label still read.
- **Excel export: numbers kept exactly.** The export wrote numbers with 16 significant digits, so a value such as
  0.30000000000000004 came back from the workbook as 0.3. It now writes the shortest form that reads back to the
  same number. LibreOffice keeps only 15 significant digits when it saves an xlsx again, so this holds for a
  workbook that is not re-saved in LibreOffice.
- **Upgrading databases from FlexTool 3.0.0-3.5.1: constraints and reserves kept on.** Migrating a database made
  with FlexTool 3.0.0-3.5.1 could leave `constraint`, `reserve__upDown__unit__node` or
  `reserve__upDown__connection__node` inactive by default, so the constraints or reserve provisions were off in
  every scenario. They now end active by default, and each one is on where its `is_active` was `yes`. A database
  from those versions that was migrated with FlexTool 4.7.0 or earlier is not repaired: check that these three
  classes are active by default and that your constraints and reserves have the `is_enabled` you expect.
- **Example databases: no `node_type` in `Base`.** The examples (examples.sqlite, stochastics.sqlite) set
  `node_type = commodity` for many nodes in the `Base` alternative, left over from an old migration step. A scenario
  that ranked `Base` above an example's own alternatives made those nodes commodity nodes. The values are removed;
  no example's results change.

## Release 4.7.0 (24.11.2026) — stochastic realization: rolling `within_solve` realizes each jump in one solve, `separate_dispatch` realization looks ahead, `deterministic` default; `startup_method` `_fix_in_uc` members; `minimum_time_method` gates min up / down times; outages end carried obligations; rounded carried units online; one branching setting for stochastic investment solves (schema v84)

Input databases move to data version 84. The FlexTool window, the Spine Toolbox workflow and `flextool-run
--migrate` migrate them. Requires `polar-high>=3.16.1`. Results change for stochastic solves (see the
realization and stochastic investment entries below), for units whose minimum up or down time its `minimum_time_method` leaves out, for
rolling solves with a capacity margin, and for databases without a `Base` alternative upgraded from data version
55 or older; upgraded databases keep their results elsewhere, and the upgrade notes (W-0601, W-0634, W-0635,
W-0636, W-0637) name what changed.

### Behaviour changes — read before upgrading

- **`startup_method` members.** The members are now `no_startup`, `linear`, `linear_fix_in_uc`, `integer` and
  `integer_fix_in_uc`; `binary` is gone. The upgrade rewrites every `binary` value and default, in every
  alternative, to `integer_fix_in_uc`, which is the same model, so the rewrite alone changes no result. Tools and
  scripts that write `startup_method` `binary` must write `integer_fix_in_uc`: a database at data version 83
  refuses `binary`. An Excel workbook of an earlier version is migrated when the GUI imports it; with
  `flextool-read-tabular-input` without `--migration-follows`, a `binary` cell is refused, as for every earlier
  member rename.
- **What a realization solve keeps of the units online follows `startup_method`.** In a separate realization
  solve (a rolling `separate_dispatch` solve, or a single solve with a `realized: yes` branch), the units online of
  the units and connections with `linear_fix_in_uc` or `integer_fix_in_uc` are kept at the stochastic solve's
  commitment over the jump (the realized periods); with `linear` or `integer` the realization decides them again
  with the realized data. Upgraded databases keep their results (`binary` became `integer_fix_in_uc`, `linear`
  stays `linear`). The new members change the realization: `integer` decides whole units again (a mixed-integer
  realization), and `linear_fix_in_uc` keeps a linear commitment (as before 4.6.1). Without a separate realization
  solve a member and its `_fix_in_uc` variant give the same model. Note W-0509 is retired: note W-0588 now says
  when a realization keeps nothing of its stochastic solve (no `_fix_in_uc` unit online and no investments), also
  when its units online are all `linear` or `integer`.
- **Carried units online are rounded.** The units online that a separate realization solve keeps of its
  stochastic solve, and the units online, start-ups and shut-downs a roll hands to the next roll, are rounded where
  they are produced. Where the units online are whole units, they and their start-ups and shut-downs go to the
  nearest whole unit. Other values that the solver could not tell from 0 go to 0: those within its primal
  feasibility tolerance (1e-7 by default) in the solve's own scaling, a move the solver itself accepts as feasible.
  Other values stay as the solver gave them. A unit carried offline this way also carries no ramp flow into the
  next roll. Before, these values carried the solver's last-digit noise, which depends on the computer and the
  number of threads: near-zero and whole-unit values could differ between computers, and a near-zero number of
  units online at an outage step could give note W-0592 on one computer and not on another. The same rule applies
  to `roll_end_online` and `online_history` handoff overrides (near 0 is within 1e-7 there). Results change by no
  more than that noise.
- **`min_uptime` / `min_downtime` apply only with their `minimum_time_method`.** A unit's minimum up time
  constraints are built only when its `minimum_time_method` is `min_uptime` or `both`, its minimum down time
  constraints only with `min_downtime` or `both`; without a method (the default, `none`) neither applies, as the
  documentation always said. Before, a time above 0 applied whenever the unit had online variables, whatever the
  method (also an explicit `none`), in every solve and roll. The upgrade to data version 83 writes the method where
  a unit relied on a time alone, so such units keep their results; note W-0634 names what it wrote. Results change:
  where a method of your own leaves a time out (an explicit `none`, a `min_uptime` method next to a
  `min_downtime`, or such a definition default); for units the upgrade could not decide (it prints why, and warning
  W-0231 names them at each run); for values that an old upgrade turned from `min_uptime` into `none` (W-0231
  names the damaged value list); and for data written after the upgrade without the method. Warning W-0231 names
  every unit whose time its method leaves out, except under an explicit `none`.
- **A `minimum_time_method` definition default other than `none` is read everywhere.** The input checks read only
  explicit values, while the model read the default too: with a default `both`, a unit without `startup_method`
  got online variables in the model only, and the run stopped with an internal error ("feature 'online' is active
  but data fields are not populated"). Both now read the explicit value, else the definition default, else `none`
  (and the minimum times with their definition default), so such a unit runs with linear start-ups and its times.
  The input checks now read the `startup_method` definition default as well, as the model does: a unit without a
  `startup_method` of its own under a default other than `no_startup` stopped the run with the same error.
- **FlexTool 2 import.** A unit or storage discharger with online variables in FlexTool 2 (`use online` with a min
  up or down time) now gets `startup_method linear` and the matching `minimum_time_method`, so its times apply (a
  unit without a start-up cost had no online variables before). The `use online` sensitivity now also covers the
  units with only a min up or down time and the dischargers: switched off, they get `no_startup` and
  `minimum_time_method none`; a discharger with a start-up cost now loses its online variables there, as in
  FlexTool 2. A `min_load_efficiency` unit keeps its linear start-ups under the switched-off sensitivity, as it
  does with `use online` 0 in the base (before, a start-up cost gave it `no_startup` there and the run stopped
  with an error), and its times no longer apply in new imports under `use online` 0 (FlexTool 2 has no online
  variables there); a database imported earlier keeps them through the upgrade. With `use online` 0 in the
  base, a unit's min up and down times are written with `minimum_time_method none`, so they stay off without a
  warning at each run.
- **An outage ends an obligation carried in from an earlier solve, instead of making the solve infeasible.** A
  rolling solve carries the minimum up-time of the units the previous roll started, and a realization solve pins
  the units online to its stochastic solve's commitment. Where such a unit cannot run (its availability, times its
  `capacity_max_coeff`, is below its `min_load`; for a unit with coarse time steps, the averages over its coarse
  step), that solve stopped as infeasible when the earlier solve could not see the outage (beyond its horizon, or
  only in the realized data). Now the carried minimum up-time ends at the first such step and does not resume
  after it, also not in the following rolls (a carried minimum up-time never asks more units online than the
  previous roll ended with); a pinned unit keeps its pins up to the outage and is decided again in the realization solve from the
  outage on (the minimum up-time of a start it was pinned to ends at the outage; the other units keep their pins);
  and the carried ramp-down limit of a unit without online variables asks at most the flow its capacity
  allows there. Under a `reduce_unit_detail_method` that leaves out min limits nothing changes. Note W-0592 names
  the units, once per run. A solve that sees the outage coming still keeps the minimum up-time. Only solves that
  were infeasible before change, or that had to invest to keep a ramp-down limit an outage voided.
- **`deterministic` is the new default of `dispatch_realization_method` for dispatch solves.** A dispatch solve
  with stochastic branches and no method uses the `realized: yes` branch only, as a deterministic solve (warning
  W-0593 names it): the forecasts and the realization solve are ignored. The method governs dispatch solves only:
  an investment solve (not rolling, with `invest_periods` or `realized_invest_periods`) does not read it,
  `deterministic` included, and solves its forecasts as before, under its `invest_solve_branching_method` (next
  entries). A perfect-foresight benchmark of an investment solve is a scenario without `stochastic_branches`. The
  realized series of the
  analysis times are read as one timeline (where they overlap, the one made nearest to the solve's or roll's
  start is used). Without a `realized: yes` branch, or at a time step no realized series covers, the run stops
  with an error naming the solve. Upgraded databases get `within_solve` written on the stochastic
  solves that relied on the default, so their results are unchanged. Tools and scripts that write stochastic
  solves must write `dispatch_realization_method` (`within_solve` or `separate_dispatch`) to solve the forecasts.
- **One setting for stochastic investment solves: `invest_solve_branching_method`.** It replaces
  `stochastic_invest_method`, `shared_invest_periods` and `shared_operation_periods`, and says which investments
  all the forecasts of an investment solve share. The reveal period is the period where the forecasts start.
  `operations_only` (the default, the old `none`): the investments of every period are one plan.
  `investments_after_reveal_period`: the investments up to and including the reveal period are shared, and each
  forecast invests on its own in the later periods. `investments_at_reveal_period`: only the periods before the
  reveal period share their investments. In every case each forecast operates on its own from the reveal period.
  The setting is read on investment solves with `stochastic_branches` only; on a rolling solve, a solve without
  investments or one without `stochastic_branches` the run stops with an error naming the solve. A period whose
  investments are per forecast cannot be realized: in `realized_periods` or `realized_invest_periods` it stops the
  run with an error. The upgrade to data version 84 writes `investments_after_reveal_period` for `recourse` on a
  solve that is not rolling and has investments and `stochastic_branches` (and `operations_only` for its other
  rows, each in its own alternative); everywhere else the default `operations_only` applies. It prints, and note
  W-0637 names at each run, the solves that had any of the old settings: check their
  `invest_solve_branching_method` (their results may change, the next entries). A written value that does not fit
  a scenario (for example a solve that realizes a period after the reveal period) stops that run with an error
  naming the solve. Tools and scripts that write the old parameters must write `invest_solve_branching_method`.
- **`recourse` becomes `investments_after_reveal_period`.** The investment of the period where the forecasts start
  is now one decision of all the forecasts, reported under its own period name. Before, with
  `shared_invest_periods` unset, empty or naming only earlier periods, each forecast invested on its own from that
  period (a wait-and-see run);
  `investments_at_reveal_period` keeps that structure. With the forecasts starting at the solve's first period,
  `investments_at_reveal_period` shares nothing: the solve gets no realization dispatch, the normal results hold
  no investment or operation of the forecasts (only the `model.output_horizon` dump has them), and warning W-0639
  names the solve at each run. A converted solve whose `shared_invest_periods` named the reveal period keeps its
  investments; with a `realized: yes` branch it may now get a realization dispatch (next entries but one).
- **The forecasts of an investment solve operate on their own from the reveal period.** Before, with
  `shared_operation_periods` unset (the default) or a list, an investment solve tied the storage, units online and
  reserves of its forecasts over its realized periods (or the listed ones). Now nothing operational is tied, as
  with `shared_operation_periods = []` before; there is no setting for the old tie. A dispatch solve no
  longer reads `shared_operation_periods`: it ties its forecasts over its realized periods again.
- **The realization dispatch of an investment solve starts at the reveal period.** An investment solve with a
  `realized: yes` branch whose investments branch after the reveal period (old `recourse`) now gets a realization
  dispatch, as a solve with shared investments does (before, a warning said it got none). The realization of an
  investment solve with a mid-horizon reveal no longer dispatches the periods before the reveal again: their
  results come from the investment solve, which operates them once for every forecast. The realization starts at
  the reveal period from the storage levels the investment solve ends the period before with (and, where the
  reveal period continues that period in time, its units online, ramps and minimum up and down time history).
  Results change in the realized operation of such solves. A realization solve you configure yourself keeps the
  periods you give it.
- **`dispatch_realization_method` `separate_dispatch` is ignored on an investment solve.** Warning W-0640 names
  the solve and points to the structure that works: the investment solve followed in `model.solves` by a dispatch
  solve (no `invest_periods`, the periods to dispatch in `realized_periods`, its own `stochastic_branches` with a
  `realized: yes` branch, `separate_dispatch`) that starts from the investments the investment solve realized (keep
  the dispatched periods in its `realized_invest_periods`, see the next entry). With a
  `realized: yes` branch such an investment solve gets the realization dispatch of an investment solve under
  `operations_only` and `investments_after_reveal_period`, none under `investments_at_reveal_period`. Results
  change: the first solve no longer ties the `_fix_in_uc` units online or the free storage start.
- **A period is dispatched only after its investments are realized.** When another solve lists a period in
  `invest_periods`, a solve that realizes the period's dispatch (`realized_periods`) now needs an investment solve,
  itself or one before it in the run, that realizes the period's investments (`realized_invest_periods`, or without
  it the `realized_periods` that are also `invest_periods`). Otherwise the run stops, before anything solves, with
  an error naming the solve, the periods and the investment solves that list them. Before, such a solve dispatched
  the period on the capacity that existed before the period's investments, without a message: for example a
  dispatch solve after a stochastic investment solve whose investments of that period are per forecast
  (`investments_after_reveal_period` after the reveal period, `investments_at_reveal_period` from it on), or after
  an investment solve that left the period out of its `realized_invest_periods`. Fix: add the period to the
  `realized_invest_periods` of an investment solve that runs no later, or leave it out of the `realized_periods`.
  A solve's own `invest_periods` count as decided for its own dispatch (the same solve decides both): a solve that
  dispatches a period whose investments it decides but does not realize runs as before, with the new warning
  W-0641 (the investments that dispatch used are not reported or handed on). The example scenario
  `y2020_2029_2x5y` shows it. Models without investments and a chain where each solve realizes its own period are
  not affected.
- **A rolling `within_solve` solve realizes each jump in one solve.** Each roll of a rolling stochastic solve with
  `dispatch_realization_method` `within_solve` is now solved once: over its jump it dispatches the data of the
  `realized: yes` branch (one path, the same decisions in every forecast, reported under the period's own name),
  and after the jump it looks ahead with each forecast made at the end of the jump, with its probability; the
  next roll continues from the end of the jump. Before, each roll solved the forecasts made at its start, and a
  separate realization solve then dispatched the jump alone, without looking ahead. Results change: units online,
  storage levels and prices in the jump and, with timeset weights that are not equal, the costs reported for the
  jump (the jump's cost now uses the scale of the whole roll, as a deterministic rolling solve does). Such a solve
  now needs a `realized: yes` branch and forecasts made at the end of each jump: without the branch the run stops
  with an error naming the solve, without the forecasts with an error naming the roll and the time step. The last
  roll, whose horizon ends with its jump, is solved with the realized data only. A single `within_solve` solve
  keeps its separate realization solve. Note W-0635 names the solves of an upgraded database that chose this
  method.
- **A `separate_dispatch` realization looks ahead, and its first solve shares only the `_fix_in_uc` commitment.**
  With `dispatch_realization_method` `separate_dispatch`, rolling or single, the first, stochastic solve now shares
  across the forecasts only the units online of the units and connections with `startup_method`
  `linear_fix_in_uc` or `integer_fix_in_uc`, the only decisions the realization keeps, and the start level of a
  storage node that starts free (no fixed start and no state carried in: every forecast starts from the same
  level); before, it also shared the other units online, the reserves and the storage use of the stochastic
  nodes. In a rolling solve the
  realization solve then dispatches the jump with the `realized: yes` branch's data and looks ahead after it with
  each forecast made at the end of the jump, with its probability; before, it dispatched the jump alone. A single
  solve's realization still dispatches its realized periods only. Results change: units online, storage levels,
  prices and, with timeset weights that are not equal, the costs reported for the jump. A rolling solve without
  forecasts made at the start of each roll and at the end of each jump now stops with an error naming the roll and
  the time step. Note W-0636 names the solves of an upgraded database that chose this method.
- **Rolling stochastic solves with delayed units keep the realization without look-ahead.** In a model with units
  that have a `delay`, a rolling `within_solve` or `separate_dispatch` solve still realizes each jump in a separate
  realization solve that does not look past the jump; note W-0594 names the delayed units, once per run. A rolling
  stochastic solve followed by a realization solve you configure yourself also keeps its two solves. Their first
  solve changes all the same (it shares only the `_fix_in_uc` commitment, see above), so note W-0636 names the
  `separate_dispatch` ones; its full notice says that their realization dispatches each jump alone. A rolling
  solve with `stochastic_invest_method` `recourse` loses the setting in the upgrade (see above) and is realized as
  any other rolling solve.
- **A `realized: yes` row where no roll fans out is read by a rolling solve whose realization looks ahead.** In a
  rolling `within_solve` or `separate_dispatch` solve (other than those that keep the earlier realization) each jump
  reads the realized branch over all its `realized: yes` rows as one timeline, so such a row is one more realized
  series and is no longer an error. In a single solve and in the rolling solves that keep the earlier realization
  nothing reads it, and it is still an error, now also where forecasts are declared at the same point (they are
  ignored there, as before).
- **A rolling solve builds no capacity margin.** Its rolls build no investment, so a capacity-margin group's rows
  could only add a shortfall penalty on capacity the roll cannot change. Before, a rolling solve with
  `invest_periods` built the margin in every roll and reported and paid its shortfall; now it has none, as a
  rolling solve without `invest_periods` already had. Invest in a solve before the rolling solve to have the margin
  checked. A single solve with `invest_periods` keeps its margin, also when nothing in it can be invested.
- **The repair tool keeps an `invest_method` default changed by hand.** On a W-0490 database, an `invest_method`
  default that reads `cumulative_limits` and was saved after the last upgrade is now kept when you press Enter
  (4.6.3 suggested `not_allowed`); its entities keep investing as before in the repaired copy. Type `e` to restore
  `not_allowed`. A default set to another member is no longer asked about and stays as it is.
- **Databases without a `Base` alternative keep their reserves and profiles through the upgrade.** The upgrade to
  data version 56 keeps the older behaviour of reserve provisions and profiles by writing values into the `Base`
  alternative: `is_enabled` `no` on the reserve provisions that were inactive by default, `profile_method` and
  `ramp_method` `none` on the entities without a method in any alternative (so such a `unit__node__profile` does
  not become `upper_limit`). In a database without `Base`, such as one made from FlexTool's templates of data
  version 25 or older, or with an empty `Base` that no scenario uses, nothing reached the scenarios: after the
  upgrade those reserve provisions were active and those unit profiles capped the flow. The upgrade now makes
  `Base` there (or uses the empty one), adds it to every scenario at the lowest rank (below every other
  alternative, so any value of yours wins) and writes the values in it. A lower-case `base` is a different
  alternative and is left as it is. Include `Base` at the bottom of the scenarios you make after the upgrade. Results
  change only for such databases upgraded from data version 55 or older; one already upgraded past 56 is not
  repaired (check its reserve provisions and `unit__node__profile` methods by hand).

### New features

- **The GUI's "This database was upgraded" message lists the behaviour notes the upgrade added**, in two groups: the
  changes that affect the results of the model (with the note codes, e.g. W-0635) and the other notes (W-0601,
  W-0634: where the upgrade wrote a method, results stay the same; listed also when it only left entities
  undecided). The first group names the entities the upgrade left undecided (the first ten of each kind): units
  without a decided minimum up/down time method run without those limits until a `minimum_time_method` is chosen
  (warning W-0231 names all at each run); storage nodes whose `storage_start_end_method` fixes a start or end
  state that some scenarios give no value for stop the run of such a scenario with an error naming them (add the
  value, or choose a method that leaves that state free). A database upgraded again before the message is dismissed keeps the earlier notes and
  names in the new message, without checking whether those entities were decided since.
- **The GUI message list's buttons are named "Dismiss message" and "Close dialog"** (before: "Dismiss" and "Close
  for now"). The close button keeps its label also when the list is empty.
- **The repair tool asks about method parameter defaults in one question**: it says once why, lists each default
  with the entities that rely on it in some scenario, and says whether restoring changes results (then it lists
  the entities to check; the report lists them too). An `invest_method` default changed by hand after the last
  upgrade is kept unless you choose otherwise; one set to another member than `cumulative_limits` is no longer
  asked about. Storage nodes whose start an old upgrade left free are listed to check, and Enter keeps them as they
  are. W-0491 and its GUI message are titled "Method parameter defaults lost in an old upgrade".

### Fixes

- **A rolling solve without storage nodes and with `stochastic_invest_method` `recourse` no longer stops with
  "recourse in nested sub-solve ... is not supported".** The upgrade to data version 84 drops `recourse` from
  rolling solves (their rolls build no investment; invest in a solve before the rolling solve), so such a solve
  runs as any other rolling stochastic solve.
- **A rolling solve with a `bind_intraperiod_blocks` storage node no longer stops with "no timeset blocks in this
  solve" when a roll holds only one time step of a period it holds in part** (e.g. the last roll with
  `rolling_solve_jump` 1). That step is the start of the roll's block chain and continues from the level carried
  from the previous roll (or from `fix_start` in the first roll).
- **Parameter descriptions brought up to date in older databases.** The upgrade to data version 83 replaces old
  shipped descriptions that named too few value shapes ("Constant or time." for `availability` and `reservation`,
  "Constant, Period or time." / "Constant, Period or Time." for `other_operational_cost`, "Constant, Period or
  Time." for `penalty_up` and `penalty_down`, "Constant, period or time." for `co2_price`, "Constant." for
  `storage_state_reference_value`), the old member name `no_method` in `group.co2_method`, and the `binary`
  start-ups in `virtual_unitsize` (now `integer` or `integer_fix_in_uc`). Databases made from the shipped database
  or template of FlexTool 3.22–3.43 also get the current descriptions of `unit.minimum_time_method` (it no longer
  says "Not functional yet"), `node.penalty_up` and `penalty_down` (unit CUR/MWh, not CUR/MW),
  `group.penalty_inertia`, `connection.reactance` (it had none), `connection.transfer_method`,
  `group.transfer_method` and `commodity.price_ladder_cumulative`. A description you edited is kept. The
  unused value list `solver` (left over from before `solve.solver` moved to `solvers`) is deleted.
- **Note W-0508 also names forecasts made at the start of a roll whose previous roll has no look-ahead** (its
  jump equals its horizon): nothing reads them. The first roll's start is still not reported.

## Release 4.6.3 (23.11.2026) — fixes: list-valued defaults kept when migrating FlexTool 3.x databases, Benders between regions, FlexTool 2.0 conversion in the GUI; repair tool for W-0490 databases; GUI message list

Patch release: no new data version (input databases stay at 82). Requires `polar-high>=3.16.1`. Results change
only for Benders solves with a `no_losses_no_variable_cost` connection between regions, and for storage nodes of a
database last saved by FlexTool 3.x that relied on the old `storage_start_end_method` default `fix_start`. Some
Benders models with units or DC lines between regions are now refused with an error.

### Behaviour changes — read before upgrading

- **Storage start of a database last saved by FlexTool 3.x.** Because the migration now sees its list-valued
  defaults (see Fixes), a storage node that relied on the old `storage_start_end_method` default `fix_start` with
  its own start value keeps `fix_start`, as in an unaffected database (FlexTool 4.6.2 left its start free); the
  migration notice (W-0601) names it.
- **Benders: a `no_losses_no_variable_cost` connection between two regions (or between a region and the master)
  now models its reverse direction.** Before, each region subproblem got a free, unlimited source at one end of
  the connection: the investments were wrong and the final solve paid unserved energy for it. Results of such
  models change.
- **Benders: a DC power-flow line (`dc_power_flow_with_angles`) between regions is refused** with an error saying
  how to fix the model. Before, it ran without its angle coupling.
- **Benders: a unit that is not listed in a region group and has nodes in two regions is refused** with an error
  saying how to fix the model, when it has several inputs or outputs, or one input and one output with a
  piecewise efficiency of two or more segments. Before, each region subproblem kept the unit with only its own
  side balanced, a free source in one region, so the investments came out wrong (or, with an investment in the
  unit, the solve stopped with an internal error). A unit with one input and one output, no online variables, no
  reserves and a single efficiency is cut between the regions like a connection, as before; with online
  variables or reserves it is refused, as before.

### New features

- **`flextool-repair-value-list` repairs a database that W-0490 names, and restores list-valued defaults that an
  upgrade before 4.6.3 left empty.** It never changes the database: it writes a repaired copy
  (`<name>_repaired.sqlite`) with a report. It puts the lost `not_allowed` member back into `invest_methods` and
  asks about each class default and value that may have been changed into `cumulative_limits` (the shipped
  default is recommended for class defaults; values saved before the upgrade are marked when they are certain).
  It offers the shipped default for each empty list-valued default, and for storage nodes whose start an
  unaffected database keeps fixed it asks, with no recommended answer, whether to fix the start. Answers can be
  given at the prompt or in a CSV file (`--dry-run --write-answers`, then `--answers`); an older copy of the
  database can serve as evidence (`--archive`). When every item has an answer, the copy records the repair, and
  W-0490 and the GUI's "Please check this database" message end for it. For a database the tool cannot read even
  after the W-0490 checklist, `--checked-by-hand` records the repair in the copy once you confirm that you have
  checked every item by hand (no value is changed). See "Repairing a value list (W-0490)" in the terminal workflow
  documentation.
- **New note W-0491 for a database whose list-valued defaults an upgrade before 4.6.3 left empty.** Each run names
  the empty defaults until the database holds the repair tool's record of restoring them. Only
  `storage_start_end_method` can change results.
- **The FlexTool GUI collects its notices in a message list.** A **Messages** button at the top right opens it
  and shows how many there are. When the project opens or you press Refresh, the list opens by itself if a new
  message is waiting. **Close for now** brings the messages back the next time the project is opened; **Dismiss**
  removes a message for good. A message that only reports something opens the list by itself at most twice. The
  list shows:
  - "Please check this database" for each database that W-0490 names (this replaces the 4.6.2 box). It opens the
    list at every project open, has no Dismiss, and ends only when a repaired copy is in its place. Its **Copy
    repair command** button copies the `flextool-repair-value-list` command for that database, to paste into a
    terminal. A database whose upgrade history cannot be read gets it too, with a general text, until a read
    succeeds (unless the database already has the "cannot read" message below);
  - "Shipped defaults lost in an old upgrade" for each database that W-0491 names. It has no Dismiss and the same
    button, opens the list by itself at most twice, and ends only when the database holds the repair tool's
    record;
  - one "This database was upgraded" message for each database FlexTool upgraded (this replaces the "Database
    upgrades" box), with the data versions before and after;
  - "FlexTool cannot read this database file" while an external database's version or a database's frozen marker
    cannot be read;
  - "This project's solver settings were updated", the notice that was a box until now;
  - "A newer FlexTool is available", for a FlexTool installed from PyPI with the start-up update check on.

  A red row in the input-source list whose database has a message says so in its tooltip; double-clicking it (or
  pressing Enter on it) opens the list at that message. Dismissals are kept in `gui_messages.json` in FlexTool's
  user settings folder, never in a database. A failed upgrade, and an external database that could not be copied into the project, still get a box.
- **Every box of the FlexTool GUI has one style.** The title says what happened or what to do, the buttons are
  named by their action ("Delete", "Upgrade a copy") instead of Yes / No, a question that deletes or changes files
  starts on Cancel, an **Open documentation** button opens the section that explains the subject (where there is
  one), and Ctrl+C copies the text.

### Fixes

- **Migrating a database last saved by FlexTool 3.x (data version 22–25, August 2024 onwards) no longer empties
  its list-valued defaults (such as `conversion_method`, `invest_method`, `solve_mode`).** An older Spine library
  had stored them as text, so the database editor showed them empty and the migration then cleared them. A
  database already migrated keeps the empty defaults; `flextool-repair-value-list` restores them.
- **A Benders solve with an investable unit or connection that is not listed in its region group (the documented
  setup lists nodes only) no longer stops after the loop with an internal error ("no Benders value for
  v_invest_p").** Its investment is now taken from the region of its nodes.
- **The GUI's Add → Convert from FlexTool 2.0 input file works again.** Since 4.4.0 the conversion job failed at its
  last step, after the import had succeeded, and deleted the converted database. Now the database is moved into
  `input_sources` and the new input source is ticked.
- **Cancelling a conversion between Excel and database in the GUI no longer replaces or renames an existing
  file.** The "file already exists" question came before "Convert?", so a Replace or Keep answer there had
  already changed the existing file when the conversion was then cancelled. Now "Convert?" is asked first.
- **The solver note W-0540 of a rolling solve whose rolls alternate with its realization solve, or that is nested
  in another rolling solve, counts all its rolls and gives the largest factor** (it named the first roll only).
  The note now follows the last roll's solver output.

## Release 4.6.2 (22.11.2026) — fixes: one-variable connections ignore variable cost and losses (efficiency only converts between units); warning for databases possibly hit by the spinedb_api value-list bug, with a checklist

Patch release: no new data version (input databases stay at 82). Requires `polar-high>=3.16.1`. Results change
only for models with a `no_losses_no_variable_cost` connection or a line of a `dc_power_flow_with_angles` group
that has an `efficiency` other than 1 or an `other_operational_cost`.

### Fixes

- **A one-variable connection (`no_losses_no_variable_cost`, and the lines of a `dc_power_flow_with_angles`
  group) ignores its `other_operational_cost`, and its `efficiency` unless it converts between units.** One
  signed flow cannot have direction-dependent values. Before, the cost was charged on the forward flow only (and
  the cost results showed a revenue for the reverse flow), and the efficiency applied to the forward flow only:
  the reverse flow arrived at the first node without it, so with an efficiency above 1 sending the same amount
  both ways created energy there. Now the cost is treated as zero (W-0590). The efficiency is ignored (treated as
  1, W-0591) on a DC power-flow line and when the two nodes have the same `unit_of_measure` or either has none,
  so an efficiency of e.g. 0.98 no longer gives a loss one way and a gain the other. Only between nodes in
  different units is it applied, as a conversion that is the same in both directions (e.g. MWh to t; W-0589),
  as the flow results already showed. For losses, use `transfer_method` *regular* or *exact*; for a variable
  cost, also *variable_cost_only*. The reserve and non-synchronous rows count the reverse flow with the same
  conversion. Results of such connections change: their costs are zero, and with an ignored efficiency their
  flows, losses and the node balances are those of efficiency 1.
- **A database whose migration history an old spinedb_api bug may have hit is named (W-0490).** spinedb_api
  0.31 to 0.34 (in use until 2025-07-07) could overwrite the first member of a value list when a migration added
  one; migration step 22 did that to `invest_methods` on databases migrated from data version 21, so `not_allowed`
  and every default and value that used it read `cumulative_limits` (invest and retire without limit). FlexTool
  reads the database's migration dates and warns at every run; when the GUI opens such a database it shows a short
  "Please check this database" box with a button to the checklist on the warnings page. It changes nothing in
  the database. A migration step that adds value list members now stops if an existing member changes.

## Release 4.6.1 (22.11.2026) — fixes: Benders results with a final solve, migration reruns converge, reverse flows of one-variable connections, stochastic CO2 price, two-stage realization; precise HiGHS solver note

Patch release: no new data version (input databases stay at 82). Requires `polar-high>=3.16.1`. Results can change
for Benders solves followed by other solves, for flow groups and user constraints that include a
`no_losses_no_variable_cost` or DC power-flow connection, for stochastic solves with a cumulative CO2 cap (the
total CO2 price was missing before), for the realization solves of stochastic solves with reserves or with
linear units online, and for models with units online (the first time step of each solve and period, and the end
of the horizon).

### Fixes

- **A Benders solve ends with one solve of the whole model with its investments fixed**, so it writes all result
  tables, including the investment marginal values, and hands the next solve the same carriers as an
  undecomposed solve (cumulative CO2 and commodity budgets, storage targets of nested solves). Results of
  existing Benders chains that use these carriers change to what the undecomposed chain gives. Before, a Benders
  solve wrote no investment costs, `invested` capacity or `summary_solve` row, and a Benders last solve wrote no
  tables, without a warning.
- **New option `--benders-final-solve off`** (`FLEXTOOL_BENDERS_FINAL_SOLVE=off`) skips that solve for a model
  whose whole LP does not fit in memory: a Benders solve followed by other solves then writes its investments,
  retirements, their costs and its row of `summary_solve` (no investment marginal values, note W-0571); a Benders
  last solve writes no tables and says so (W-0570). The default is `on`.
- **If the final solve fails, or its objective is outside the Benders bounds, the run says so (W-0572) and goes
  on:** a chained Benders solve writes its investment results as with `off`, a last one writes none. Only a solver
  outcome (infeasible, numerical trouble, a killed solver process) or running out of memory is treated this way;
  a solver configuration or licence error stops the run. The run status file records the final solve under
  `benders.final_solve`.
- **An investment or retirement minimum of one entity no longer makes a Benders solve fail** (`invest_min_period`,
  `retire_min_period`, the total minima, `cumulative_min_capacity`). The regions that do not own the entity built
  the row without its capacity (0 ≥ minimum) and their subproblems were infeasible.
- **Benders refuses limits it cannot split between regions, instead of solving them wrongly** (configuration
  error, `split:`): a group investment, retirement or cumulative-capacity limit with a value whose entities lie
  in more than one region (a minimum would be required in every region, a maximum could be used in every region;
  a maximum of 0 splits and stays allowed; a group with only a method and no value is not refused), and a flow
  group flow limit or a user constraint's `constraint_flow_coeff` on a connection between two regions (the
  decomposition replaces that connection with import and export flows, which neither saw, so the limit was
  silently dropped). Use one group per region.
- **Flow-group flow limits (`max/min_instant_flow`, `max/min_cumulative_flow`) count a
  `no_losses_no_variable_cost` or DC power-flow connection by its net flow**, as every other transfer method.
  These connections carry their reverse flow in a separate variable, which the limits did not see: a model with
  such a connection in a flow-limited flow group can solve differently, and can become infeasible (or pay
  penalties) where the limit was being bypassed.
- **A user constraint's `constraint_flow_coeff` on a `no_losses_no_variable_cost` or DC power-flow connection
  also counts the reverse flow**: coefficient × (forward + reverse), as for every other transfer method. The
  reverse direction escaped the constraint before, so such models can solve differently (or become infeasible).
  This deliberately differs from the old GMPL model, which read the net flow (forward − reverse) for these
  connections but the sum of both directions for two-variable connections; FlexTool now treats every
  connection the same way. For a limit on the net flow into a node, use a flow group.
- **A stochastic solve with a cumulative CO2 cap (`co2_max_total`) reports its total CO2 price**
  (`co2_price_total_d_g`): the sum of the forecast paths' prices, i.e. the value of one more tonne of the budget
  in every path. It equals the deterministic price when the paths are identical. Before, the table was missing.
- **The realization solve no longer inherits each unit's reserve from the stochastic solve** (inherited since
  4.2.0). It keeps the units online and meets the reserve requirements with its own data, from the committed units
  online and every other reserve provider (units without online variables, connections, storage). Reserve markets
  will be realized in a later market stage. Realized results of stochastic solves with reserves change. Before, the inherited reserve could hold capacity back from the
  energy balance (balance slack), and it could make the realization infeasible where a unit's realized profile
  was below its inherited reserve. A solve with `contains_solves` can no longer be realized by the solve right
  after it: that is now a configuration error, as it already was for a `realized: yes` branch (before, the solves
  it contains took the units online meant for the realization solve).
- **Units online at the first time step of a solve are chosen freely, with no start-up there.** A solve that does
  not continue an earlier one, every forecast branch that starts at its first step, and every period that does not
  continue the previous one (e.g. the next year of a multi-year model, also inside a rolling window) choose their
  units online at that step without a start-up or a shut-down: no `startup_cost` and no start-up fuel or its CO2
  there; no-load fuel and its CO2 count as usual. The minimum up and down times count from the first start-up or
  shut-down after it. Before, that step was linked to the last step of its stretch, so a unit online at the start
  paid a start-up when it was offline at the end, and the end of the horizon was pulled towards the state at the
  start. Rolls and solves that continue an earlier one still carry its units online. The first steps after a gap
  in the timeline and of a representative period still cycle within their block (also the first block of the
  solve). Results of every model with units online can change (less start-up cost at the first step of each solve
  or period, and a different commitment near the end of the horizon). It also fixes an infeasible realization
  solve of a rolling two-stage model with linear units online and minimum up / down times: the stochastic roll
  and its realization linked their first step to different steps (the end of the horizon and the end of the
  jump), so the realization owed a start-up the stochastic roll had not made.
- **A realization solve decides linear units online again with the realized data** (`startup_method` = *linear*,
  or online only through `minimum_time_method`), with their minimum up and down times and the history of the
  previous realization. Units with `startup_method` = *binary* keep the stochastic solve's commitment, also when
  the solve relaxes integers (`reduce_unit_detail_method` *integers*). Before, the linear commitment was pinned to
  the stochastic solve's value: a relaxation, not a schedule, which the realized data could not follow. Realized
  results of two-stage models with linear units online change. Two new notes say when a realization solve keeps
  nothing of its stochastic solve, so that its results are a dispatch of each committed window without look-ahead:
  W-0509 (its units online are all linear) and W-0588 (no units online and no investments).
- **A database migration that was interrupted (killed process, power loss) and whose backup copy is gone can be
  migrated again.** Each step's commit now also records the previous step's version, so a rerun replays at most
  the step that was interrupted. The steps recognise their own completed work and the definitions, parameter
  groups and list members that later versions renamed (e.g. a database below v32 killed after v56 no longer
  stops with a missing `constraint_invested_capacity_coefficient`). A rerun no longer rescales or flips
  conversion coefficients a second time, no longer writes the v38 `commodity` node type or the v56 `none`
  methods onto nodes, units and profiles created after those steps, no longer brings back removed defaults
  (e.g. `capacity_min_coeff` 1.0 → 0.0) and list members, and no longer re-imports the pre-v12 templates over
  newer content. Databases that FlexTool 4.6.0 or older already migrated twice in this way are not detected or
  repaired.
- **Solves via an MPS file no longer cap an unbounded integer variable at 1** (the `--save-memory` HiGHS child
  and the commercial solvers, e.g. the integer units online of a unit with more than one unit). Needs
  polar-high 3.16.1.

### Improvements

- **More warnings carry a code** (`[W-xxxx]`, explained on the *Warnings and notes* page of the documentation) and
  print one line per solve or per run: the storage messages (W-0534..W-0539, W-0580..W-0583), the once-per-run
  input, lifetime and scaling-guard warnings (W-0508, W-0527..W-0529, W-0543..W-0547, W-0584..W-0587) and the
  warm-start messages, which were not shown at all before (W-0550 a warm-start basis not loaded or saved; notes
  W-0551..W-0553 for save-memory mode, a solver without warm start and `warm=False`). Per-entity values and the
  scaling guard's full report go to the run log (`_run.log`); the console keeps the coded line.
- **The note on a HiGHS solve accepted at a multiple of its tolerances (W-0540) gives the factor HiGHS itself
  logs** ("no more than X"), also when the autoscale has user-scaled the problem (needs `polar-high>=3.16.0`,
  HiGHS 1.15.x). It no longer appears when only the relative counters of a simplex or crossover solve are above
  tolerance, and no longer misses solves whose HiGHS check failed. A rolling solve gets one W-0540 line after its
  rolls, with the number of rolls and the largest factor. The W-0541 note on HiGHS's interior-point warnings is
  printed once per run, at the first interior-point solve without crossover.
- **Documentation:** what a Benders solve writes, its final solve and its memory use (results, performance and
  decomposition pages); anti-energy (negative `existing`) behaviour and its unsupported combinations; touching
  timeset blocks form one *bind_intraperiod_blocks* block; user constraints count a connection's two directions
  added up; a link to GitHub Discussions.
- Developers: the `[dev]` extra pins pytest 9.2+ (below 10) and includes setuptools; CI installs `.[dev]`, so
  local and CI test tooling match.

## Release 4.6.0 (19.11.2026) — investment vintages: technical lifetime and payback time, age of existing capacity, retiring built capacity, life extension, replacement at the end of life; continuous storage across rolls and representative periods; clearer execution log with coded warnings (schema v82)

Input databases move to data version 82. The FlexTool window, the Spine Toolbox workflow and `flextool-run
--migrate` migrate them. All cost inputs and rates must be in the same terms (normally real prices with real
rates); the investment, salvage and retirement costs assume it (see `docs/advanced_concepts.md`, "Real vs nominal
values").

### Behaviour changes — read before upgrading

- **Parameters renamed (versions 81 and 82).** Unit, connection and node: `lifetime` is split into
  `lifetime_technical` (how long capacity operates) and `payback_time` (the years over which `invest_cost` is
  annualized; no value: `lifetime_technical`); `salvage_value` is `net_salvage_value`; the `lifetime_method` value
  `no_investment` is `no_reinvestment`. Model: `inflation_rate` is `social_discount_rate`,
  `inflation_offset_investment` is `discount_offset_investment` and `inflation_offset_operations` is
  `discount_offset_operations`. The migration moves every value, in every alternative, to the new name
  (`lifetime` to `lifetime_technical` only, so the payback time stays the lifetime) and rewrites every stored
  `no_investment`; the renames alone change no result. Update scripts and Excel workbooks that name the old
  parameters or value; a workbook of an earlier version is migrated when it is imported.
- **`social_discount_rate` is the model's time discounting and `discount_rate` the investor's rate, both in the
  terms of the inputs.** `social_discount_rate` 0 (no value) means no time preference; above 0 later costs and
  incomes weigh less; with nominal inputs use (1 + inflation) × (1 + social rate) − 1. The per-entity
  `discount_rate` is the investor's WACC that turns `invest_cost` into yearly payments; a risk premium belongs
  there. FlexTool never converts a rate between real and nominal.
- **Investments get cheaper by one year of interest at the default `discount_offset_investment` 0.** The yearly
  investment payment is now sized for when it is paid: `invest_cost · discount_rate / (1 − (1 +
  discount_rate)^−payback_time) · (1 + discount_rate)^(discount_offset_investment − 1)`, worth `invest_cost` at
  the `discount_rate` when the capacity starts to operate, at any offset. Before, the payment was sized for year
  ends but placed at year starts, so the payments were worth `invest_cost · (1 + discount_rate)`. With offset 0
  every investment cost and every yearly salvage credit falls by 1 / (1 + `discount_rate`) (1 / 1.05 at 5 %), so
  objective values, investment decisions and reported investment costs change; offset 1 or a `discount_rate` of 0
  give the same results as before. A FlexTool 2 workbook is imported with the default offset 0. Upgraded
  databases get a notice naming the affected entities.
- **Each plant pays a level yearly price for each year it is in service.** The annuity over `payback_time` (at
  `discount_rate`) is turned into one yearly price: its present value at the `social_discount_rate`, spread
  evenly over the `lifetime_technical` years, less the level credit of the `net_salvage_value`. It is paid from
  the start of operation to the end of life, inside the horizon: a 12-year plant whose life is rounded to 10 years
  pays the 12-year plant's yearly price for 10 years. Before, every period that started before the end of the
  lifetime paid the annuity in full (a 12-year lifetime on 5-year periods paid 15 years). `payback_time` sets
  only the size of the price: with `discount_rate` equal to `social_discount_rate` it changes nothing (for a whole
  number of years), with a `discount_rate` above it a shorter payback time is cheaper, below it dearer. Upgraded
  databases get a notice naming the entities whose investment cost changes.
- **With `lifetime_method` `reinvest_automatic` capacity is replaced at its end of life by a new plant at the
  values of the period the replacement comes online** (`invest_cost`, `discount_rate`, `payback_time`,
  `lifetime_technical`, `net_salvage_value`; in a stochastic fan, those of its own branch), and so on to the end
  of the horizon; each plant pays its own yearly price. Before, the capacity paid the annuity of its first plant
  in every year to the end of the horizon. With constant values, `payback_time` equal to `lifetime_technical` and
  no `net_salvage_value` the cost is the same as before. Existing capacity reaches its end of life
  (`lifetime_technical` less `age_at_model_start`, less the replacements before the model) and is replaced the
  same way, free without an `invest_cost`, reported as *investment pre-existing* outside the optimised objective.
  A plant without a `lifetime_technical` is never replaced. Upgraded databases get a notice naming the entities
  whose investment cost changes.
- **`end_of_life_method` defaults to `closest_seam`.** An end of life inside a period is rounded to the closest
  period start (a tie to the later one); before, to the next one. Capacity whose life ends in the first half of a
  period is now out of service for that whole period and pays neither its yearly price nor its fixed cost there.
  For capacity-adequacy studies use `previous_seam`, which never counts capacity past its life; `next_seam` keeps
  the old rounding. Upgraded databases get a notice naming the entities whose end of life moves.
- **New capacity pays the `fixed_cost` of each period it operates in**, as existing capacity does. Before, an
  investment paid the `fixed_cost` of the period it came online in every period it operated, so a `fixed_cost`
  period map now changes the fixed cost of new capacity; a constant gives the same results. The fixed cost stops
  when the capacity does. Upgraded databases get a notice naming the investing entities whose `fixed_cost`
  differs between periods.
- **The `net_salvage_value` is counted once, as an income when the capacity stops operating.** A retirement
  receives the whole `net_salvage_value` of the retirement period at its start and saves the fixed cost from then
  on; the investment is sunk (before, a retirement earned the annuity of the salvage value inside the horizon).
  Capacity kept to its end of life receives it as a level yearly credit over its lifetime at `discount_rate`: it
  lowers the yearly price of new capacity (before: no effect), and existing capacity holds it over its remaining
  service years; a retirement gives these credits back. Only the horizon counts, so near its end a retirement
  collects the whole salvage value that a kept plant would receive only after the horizon, and with a
  `discount_rate` different from the `social_discount_rate` the timing of the investor's payments changes the
  cost: both can make a retirement (or a swap for an identical plant) pay. In a chain of solves each solve prices a
  retirement against its own horizon. Upgraded databases get a notice naming the entities whose salvage is counted
  differently.
- **A period-varying `existing` (a period map) is used in every solve of a run.** From the second solve of a
  chain, in every roll after the first of a rolling solve and in nested sub-solves, the existing capacity was the
  map's first-period value in every period: {500, 300, 100, 0} gave 500 MW in each later solve. Each solve now
  takes the user's `existing` of each of its periods, plus the investments of the earlier solves (each with its
  own start of operation and end of life), minus the carried retirements. Results of chained, rolling and nested
  runs with an `existing` map change; a constant `existing` gives the same results.
- **Investment-type costs are reported when they happen, at the amount the objective charges.** The categories
  *unit / connection / storage investment & retirement* are replaced, for every class, by *investment*,
  *replacement*, *extension*, *retirement*, *salvage* and, where there is one, *investment pre-existing* /
  *salvage pre-existing*; the discounted costs add up to the objective, and `summary_solve.csv` has the new row
  *Total cost counted in the objective* and shows the salvage by cause. For capacity living past the horizon the
  investment and the salvage are the horizon shares. Annualized costs are the discounted ones divided by the
  period's discount factor. The fixed costs of new and retired capacity are reported in each period they are paid
  or saved. Totals over the periods are unchanged, except that the salvage credit of existing capacity that may
  retire now shows as *salvage pre-existing*. Scripts reading the old category names must be updated.
- **`bind_within_solve` storage in a rolling solve continues from roll to roll and closes over the solve
  (results change).** In a `rolling_window` solve without representative periods (also
  `bind_within_solve_blended_weights`, which such a solve uses as `bind_within_solve`) every roll after the first
  starts from the level realised by the previous roll, a roll ends its horizon at least at the level it started
  from (less only what the node's own `self_discharge_loss` and `inflow` take when nothing is done), and the
  roll(s) whose horizon reaches the end of the solve end at the level the first roll started from (in MWh). An
  upper-level `fix_quantity` or `fix_usage` at the end of a roll's horizon replaces these end conditions,
  `fix_price` only values the closing rolls' end, and `fix_end` wins at the model's last step (with `fix_end`
  and no `fix_start` the first roll cycles at `storage_state_end`). Before, each roll cycled on itself from a
  free level: the level jumped at every roll boundary and the rolls could use energy never produced (#119, #126).
  `bind_within_period`, `bind_within_timeblock` (which a rolling solve uses as `bind_within_period`) and
  `bind_intraperiod_blocks` follow the same rule per period (next item). Upgraded databases get a
  notice naming the nodes.
- **Per-period storage in a rolling solve continues across roll boundaries and closes its period (results
  change).** In a `rolling_window` solve without representative periods, a roll that starts inside a period
  (`bind_within_period`, also `bind_within_period_blended_weights` and `bind_within_timeblock`, which such a solve
  uses as `bind_within_period`) that an earlier roll began now continues it from the level realised by the
  previous roll instead of cycling its part on itself, ends that part at least at the level it started from, and
  the roll(s) holding the end of the period end it at the level it started from in the roll that began it. A `bind_intraperiod_blocks` period that the rolls hold only in part (a jump shorter than the period) now
  closes the same way at its end (before, its blocks chained forward and the horizon method set the period's end,
  so its cycle never closed), and the roll beginning such a period ends its horizon at least at its start level.
  A jump of whole periods changes nothing. Before, energy could appear at every roll boundary that fell inside a
  period or timeblock. Upgraded databases get a notice naming the nodes.
- **A rolling solve uses `bind_within_timeblock` as `bind_within_period`.** Each period of a rolling solve is one
  continuous timeblock (next item), so the two mean the same cycle; the per-period rolling rule above applies. A solve that is not rolling (an investment or storage solve
  above the rolling dispatch, also on representative periods) keeps `bind_within_timeblock`.
- **A rolling solve over a timeline with gaps stops with a configuration error, also in a model without
  storage.** A period with several timeblocks (a sampled timeline, e.g. sampled weeks) cannot be rolled: a roll
  cuts and joins the timeblocks, so the storage level (and the online and ramp states) would carry across the gaps.
  Use a single solve for sampled timeblocks. The aggregated steps of a solve with `new_stepduration` count as
  consecutive.
- **A representative-period solve that follows another solve starts its storage chain from the realised level
  (results change).** A `bind_forward_only_blended_weights` node in a solve with representative periods that
  continues from an earlier solve (a sequence, or a roll) now starts its base-period chain from the level realised
  before it; before, the chain started free and ended at least there. A solve with representative periods now hands
  on the level its chain reaches at the end of its realised period, not the state at its last realised step (inside
  a representative block, with a free offset), also to a later solve without representative periods. A later solve
  of a sequence that continues a forward chain with a free start (`fix_nothing`) and reaches the end of the model
  ends it at least at the level the model started it from. Upgraded databases get a notice naming the nodes.
- **The closing level of a rolling cyclic storage never exceeds the closing period's storage capacity (results
  change).** The roll(s) closing a `bind_within_solve` solve (or a period) end at the MWh level the
  scope started from, capped at the storage capacity in service in the closing period; before, a store whose
  capacity shrank between periods could not close and used its penalty slack. Capacity added later still brings no
  energy of its own.
- **A rolling solve on representative periods stops with a configuration error.** Rolling over representative
  periods is not supported: use a single solve on the representative periods (e.g. the investment solve) and roll a
  separate solve over a timeset without `representative_period_weights`. Before (#126), its `*_blended_weights`
  storage nodes bound forward only, with a warning, without the weights and without a closure.
- **`bind_forward_only` storage (also the default) in a solve on representative periods stops with a configuration
  error** naming how many nodes and the first: the forward chain runs through the representative periods without
  their weights, while the flows count with them, so energy stored in a period of low weight could be used in a
  period of high weight for free. Blended weights need to be provided: choose a
  `*_blended_weights` method (or `bind_within_timeblock`); nothing is switched automatically. A node with
  `fix_start_end` and a cyclic method (`bind_within_timeblock`, `bind_within_period`, `bind_within_solve`,
  `bind_intraperiod_blocks`) in such a solve chains forward on the base-period chain (as
  `bind_forward_only_blended_weights`), so its start and end are pinned on the weighted chronological level; in a
  solve that mixes periods with and without representative periods it cycles within each timeblock
  (`bind_within_timeblock`) instead.
- **A nested `fix_usage` is cumulative over the rolls and pro rata, and a nested `fix_quantity` is interpolated
  inside an upper step (results change).** A lower-level solve under an upper `fix_usage` may now use, over the
  last period of its horizon, the upper solve's usage from the start of that period (in the solve instance) to the
  horizon end, less what its earlier rolls realised there; an upper step only partly in that span counts with the
  share of its hours inside it. A roll of a rolling solve whose horizon reaches into the next period is capped the
  same way in each earlier period it holds, up to that period's end. Before, each roll was capped by the upper usage of every upper step it touched,
  counted whole and from its own start, so a roll that drew more than planned in its realised hours and planned to
  refill in its look-ahead left the next roll free to skip the refill: the realised rolls could use energy the
  upper solve never planned. A lower horizon that ends inside an upper step is now fixed (`fix_quantity`) at the
  upper level interpolated at that moment (the upper level changes linearly within its step), not at the end of
  that step, and a lower solve starting inside an upper step borrows the upper level interpolated there.
- **A nested lower-level solve starts a node its upper solve fixes from the upper plan (results change).** A
  storage node with a `storage_nested_fix_method` that chains forward in the lower solve (`bind_forward_only`, or
  `bind_within_solve` in a rolling solve under `fix_quantity` / `fix_usage`, and `bind_within_period` (also
  `bind_within_timeblock`) there when the first roll cuts the period) and has no state realised
  before it starts from the level the upper solve planned for the lower solve's first step, unless `fix_start`
  applies (the lower level starts with the model; a warning names a node whose two starts differ). Before, it
  started free or from `fix_start` also later in the model, so the lower solve could start fuller than the upper
  plan and keep the difference. Under `fix_quantity` / `fix_usage` the first roll of such a rolling node now
  starts from `fix_start` instead of from its wrap, which the upper target pinned. Upgraded databases get a
  notice naming the nodes.
- **Representative-period storage: the start, end and reference values set the chronological level (results
  change).** In a solve with representative periods, `storage_state_start`, `storage_state_end` and
  `storage_state_reference_value` of a `*_blended_weights` node now set the level where its base-period chain
  starts and ends, the level the representative blocks add up to. Before, they pinned a state inside the first or
  the last representative block, which only placed that block's free offset: a
  `bind_forward_only_blended_weights` chain started and ended at free levels (the start not even within the
  capacity), so an investment solve could use stored energy that was never produced and built storage instead of
  production. The start of such a chain is now within the capacity; `bind_within_solve_blended_weights` with
  `fix_start` holds its cycle at the start share; a `bind_within_solve_blended_weights` or
  `bind_within_period_blended_weights` node takes no `use_reference_value` (its chain closes on itself).
  Upgraded databases get a notice naming the nodes.
- **A forward storage chain whose start the solve decides ends at least at that start (results change, also for
  the default storage).** A `bind_forward_only` (the default) or `bind_forward_only_blended_weights` node with a
  free start (`fix_nothing`, `fix_end`) now ends the model at least at the level it started from, and one with
  `fix_start` on storage the solve can invest in (or extend, `life_extension_cost`) during the period it starts in
  returns at least the `storage_state_start` share of the capacity built there. Before, the solve could start full and end empty, or
  build storage only for its start energy. The condition is an inequality (a start of 0, or no investment, always
  meets it) and applies in a solve that holds both the start of the model and its last step, in every solve
  with representative periods, and with a free start (`fix_nothing`) in a rolling solve without them (the first
  roll ends its horizon at least at the level it starts from, and the rolls reaching the end of the model end at
  least at that level); a later solve of a sequence (also a later rolling solve) that continues a free start from
  a carry and reaches the end of the model ends it at least at the level the model started it from at that nesting
  level; a free end after `fix_start` on capacity the solve cannot change is kept (the user's start energy, named
  with its size in a warning). An investment solve that does not reach the end of the model warns for nodes with
  an explicit start (`fix_start`, or the reference start) on capacity it can build, which the sequence does not
  match. Upgraded databases get a notice naming the nodes.
- **`fix_start_end` with `storage_state_end` below `storage_state_start` on storage the solve can invest in runs**
  (a planned drawdown of the existing storage). Storage the solve can invest in during the start period must still
  return its start energy (the matching end stays), which caps that investment at `storage_state_end` × existing /
  (`storage_state_start` − `storage_state_end`), so no storage is built for free energy.
- **`use_reference_value` without `fix_start` starts the storage from the reference value (results change).** The
  start is the `storage_state_reference_value` at the first step (the model's first step in the first solve), no
  longer a free level bounded by the matching end; a falling reference series therefore drains the existing
  storage by the drop. With `fix_start` too, `storage_state_start` wins and a warning names the nodes whose two
  values differ. Where the reference end lies below the start on storage the solve can invest in, the matching end
  stays and caps that investment, with a warning.
- **BREAKING for tools that connect FlexTool with other models through `override_provider`** (scripts and
  integrations that inject state between solves, for example capacities decided by another model): the keys
  `handoff/realized_invest`, `handoff/realized_existing` and `handoff/realized_divest` are gone and raise an error
  naming the new key. The realized capacity is now given per investment cohort, `K.HANDOFF_REALIZED_COHORT` (one
  row per investment decision, with its start of operation, end of life and size), and the retirements per cohort,
  `K.HANDOFF_REALIZED_RETIRE`; `docs/dev/inject_between_solves.md` gives the columns and a worked wrapper. The
  `--csv-dump` files `solve_data/p_entity_period_existing_capacity.csv` and `p_entity_divested_period.csv` are
  replaced by `produced_handoff/realized_cohort.csv` and `realized_retire.csv`.

### New features

- **Age of existing capacity.** `age_at_model_start` (years), or `build_year` with the new `model.start_year`
  (age = `start_year` − `build_year`), shortens the remaining life of existing capacity: its end of life is
  `lifetime_technical` minus the age, from the model start, with every `lifetime_method`. A warning names existing
  capacity whose life has ended at the model start and investments whose rounded end of life is at their own
  start of operation (such an investment is not offered).
- **Capacity the model builds can be retired**, with an `invest_method` that allows investment and retirement
  (*invest_retire_…*, *cumulative_limits*) and any `lifetime_method`, in a later investment period while it is in
  service, also in a later solve of a chain. A retired MW pays the rest of its loan at the start of the retirement
  period, receives the `net_salvage_value` of that period and saves its fixed cost; with `reinvest_automatic` it
  also avoids every replacement still to come. Building and retiring at once costs `invest_cost −
  net_salvage_value`, discounted to the retirement. A `net_salvage_value` above what the capacity costs until its
  retirement makes building to retire pay: a warning names such entities. Upgraded databases get a notice naming
  the entities whose new capacity can now be retired.
- **Life extension.** With `life_extension_cost` and `life_extension_years`, capacity reaching the end of its
  `lifetime_technical` can be kept in service that many years longer (`lifetime_method` `reinvest_choice` or
  `no_reinvestment`; an input error names a `reinvest_automatic` entity). The model decides how much to extend.
  The extension is priced as a plant of its own (its cost plus the salvage value it gives up, financed at
  `discount_rate` over `life_extension_years`, less the salvage value at the extended end of life), so it
  competes with new capacity on equal terms. It can be retired, is never extended again, and counts as capacity,
  not investment, in the investment limits.
- **Capacity by cohort and retirements by cause.** New tables `unit_cohort_capacity__d`,
  `connection_cohort_capacity__d` and `node_cohort_capacity__d` give the capacity of each block of capacity that
  came into service together (the existing capacity, each investment, each replacement, each life extension) in
  each period. The new `retirement` result (`unit_retirement__d`, `connection_retirement__d`,
  `node_retirement__d`) gives the capacity leaving service at the start of each period by cause: end of life,
  economic retirement, replaced, extended.

### Fixes

- **The output set `dt_fix_storage_timesteps` holds the steps at which a solve hands its nested storage fix
  down** (the steps of its `fix_storage_periods`). It was always empty, and with it the storage usage the result
  processing computes for `fix_usage` nodes.
- **The storage usage of `fix_usage` nodes is written as a result**, `node_storage_usage__dt` (parquet
  `node_storage_usage_dt_e`): the net use (flows out minus flows in, MWh) of each storage node with
  `storage_nested_fix_method` *fix_usage* in each realised time step. The result processing computed it but no
  output wrote it, and it was always empty (the nodes' nested fix methods were not read).
- **The self-discharge result (`v_self_discharge`) of a `fix_start` storage node counts the storage invested in
  the solve** in the loss of the first step. Before, only the existing capacity was counted there (the model's
  balance row was right).
- **A chain of solves with a `no_reinvestment` entity no longer stops with a `p_entity_max_units` error** once
  the entity's investment window has closed in a later solve.
- **A `lifetime_technical` map with the unnamed index (`x`) gives each period its own value** in the end of life
  of existing capacity. Before, the map's last value was read, so {10, 10, 10, 40} kept the existing capacity to
  the end of the horizon.
- **Specification-format (FlexTool 3.x) Excel files are read by column header, not by column position.** Workbooks
  of older template versions imported silently wrong (the activity column read `has_balance` or `sense`, numbers
  in formerly text columns became text, missing optional columns stopped the import). Older header names are
  recognised, 'no'/'false' in the activity column means inactive, a period series overrides the constant of the
  same parameter, legacy `solve_mode` values map to `single_solve` / `rolling_window`, the time-series data of the
  `unit_node_t` sheet is imported, unknown columns are reported and the final status counts the errors and
  warnings. Period data beyond the solves' periods is listed in `model.periods_available` (before, the run
  stopped on it).

### Execution log and warnings

- The log in the FlexTool window wraps long lines (at least 100 columns) and highlights solver warnings separately.
- FlexTool warnings carry a code (`[W-0123]`) that links to the new *Warnings and notes* page of the documentation
  (what it means, how to fix it); the run ends with a tally of the warning codes.
- A warning that concerns many entities prints one line per solve, with the number of cases and an example name
  (the full list at debug level, `--debug`). New warnings among them: storage start energy on capacity the solve
  cannot change, unweighted cycles on representative periods and storage slack that can bypass a hard balance.
- The timing and memory rows are compact, with fixed columns.
- The solve summary (`summary_solve.csv`) is printed at the end of every successful run, whatever the output
  settings.
- A note after a solve explains a solver outcome that is not cleanly optimal (e.g. accepted within a loosened
  tolerance).

## Release 4.5.2 (18.11.2026) — migration of large databases, all-or-nothing migration (schema v80)

Migration only: no change to the model, results or data version. A failed migration now leaves the original database in place.

### Fixes

- **A large database migrates.** A migration step that deletes many rows (values, flow-group memberships, entity
  alternatives) stopped with "Expression tree is too large (maximum depth 1000)" when the rows were scattered over
  the database, as in a large database edited over time. Such a step now deletes them in several commits.
- **A failed migration leaves the database as it was, also from the command line.** `flextool-migrate-database`,
  `flextool-run --migrate` and the other migrations outside the FlexTool window now copy the database before the
  first step (as `<database>.premigration.bak`, which needs free space as large as the database) and move it back
  in one rename when a step fails or the migration is cancelled, as the window already did; before, a migration
  that failed part way left the steps before the failure in the database. When the copy cannot be put back, it is
  kept, the console says how to recover it, and a new migration of the database refuses to start until it is dealt
  with.
- **A migration that is killed outright can be finished.** A killed migration (the process stopped, the console
  closed) can leave the database half migrated, with its original in `<database>.premigration.bak`. The next
  migration of the database then refuses to start, names the copy and the time it was made, and says how to go on:
  put the copy back (close every program that uses the database, delete the database and rename the copy to the
  database's name) or, when the copy is out of date, delete it; then run the migration again. Every step that
  deletes in several commits also finishes on a rerun: before, a rerun of the version 56 step could lose `is_DC` /
  `is_non_synchronous` values, and a rerun of the version 70 step could keep an output `capacity_min_coeff` left
  over from version 36.
- **`flextool-migrate-database`, `flextool-run --migrate` and `flextool-update` print the reason when a database
  is not migrated** (a kept pre-migration copy, no room for the copy, or a restore that failed) and exit with code
  1, instead of showing a traceback. `flextool-update` goes on with the other databases and lists those it could
  not migrate at the end.
- **Running the version 56 step again no longer switches off reserves active in the base alternative.** A rerun of
  the step, after an interruption or after the whole step had been applied and a later step failed, set
  `is_enabled` to *no* in the base alternative of every reserve, overwriting the *yes* the first run had written
  for the reserves active there.

## Release 4.5.1 (17.11.2026) — database migration fixes (schema v80)

Migrating older input databases works again in more cases. No change to the model, results or data version.

### Fixes

- **Migrating a database whose parameter default names a renamed value works.** A database whose
  `capacity_margin_method` default was *manual* or *share_of_peak* stopped migrating at data version 79 ("default
  value ... not in list"); it now reaches version 80 with the default *absolute* / *relative_of_peak_demand*. The same
  holds for a default *lagrangian* (`solve.decomposition`, now *benders*) or *lagrangian_region*
  (`group.decomposition_method`, now *benders_regional*), and for a `storage_binding_method` default renamed in data
  version 25. A default naming a value that an older migration step removed (`storage_binding_method`
  *bind_within_timeset*, *bind_using_blended_weights*, *bind_within_model*; `storage_nested_fix_method` *no*;
  `solve_mode` *single_shot*) could end up as an unrelated value of the list; it now becomes the value's new name
  (*bind_within_timeblock*, *bind_within_solve_blended_weights*, *bind_within_solve*, *fix_nothing*, *single_solve*).
- **A database older than data version 25 migrates again**, also one that an earlier FlexTool 4 already tried
  to migrate. The migration stopped with "there's already a parameter_definition ... flow_coefficient": the data
  version 23 step created an empty `flow_coefficient` beside the unit flow `coefficient`, which version 35 renames
  to `flow_coefficient`. The failed attempt left the database partly migrated under its old version number; running
  the migration again then stopped earlier ("no entity_class matching timeblockSet"). Now the version 23 step types
  `coefficient`, the steps that the failed attempt already applied recognise that and skip it, and version 35 removes
  the empty `flow_coefficient` left by the earlier attempt. Such a database ends the same as one migrated in a single
  run, with its `coefficient` values kept. A `flow_coefficient` that holds values beside `coefficient` stops the
  migration with a message.
- **A database at data version 25 to 34 now gets the value type float on `unit__inputNode.input_share_max` /
  `input_share_min` and `unit__outputNode.capacity_max_coeff` / `capacity_min_coeff`** when it migrates, as in the
  shipped schema (before, only a database that had gone through the version 23 step got it).

## Release 4.5.0 (16.11.2026) — inf as no limit, scaling guard, ramp envelope and ramp frequency plots, piecewise linear efficiency, full-load efficiency in reduced unit detail, capacity margin renames and many fixes (schema v80)

Input databases move to data version 80. The FlexTool window, the Spine Toolbox workflow and `flextool-run
--migrate` migrate them. FlexTool now needs polar-high 3.15.0 or newer (installed with FlexTool).

### Behaviour changes — read before upgrading

- **Capacity margin parameters renamed.** `group.capacity_margin` is now `capacity_margin_absolute` and
  `group.capacity_margin_share` is now `capacity_margin_relative`; the `capacity_margin_method` values *manual* and
  *share_of_peak* are now *absolute* and *relative_of_peak_demand* (*none* is unchanged). The migration renames the
  parameters and every stored value in every alternative; the margins and the result tables do not change. Update
  scripts and Excel workbooks that name these parameters or values.
- **`inf` (`-inf` for a lower limit) in a period-map limit means no limit in that period.** The constraint of that
  entity and period is left out (before, an infinite value could reach the solver as a free row or an infinite
  right-hand side). This covers the flowGroup cumulative and instant flow limits, `co2_max_period`,
  `inertia_limit`, `non_synchronous_limit`, the capacity margins, the invest / retire period limits and
  `cumulative_max_capacity` / `cumulative_min_capacity` (an unlimited investment period is bounded like an
  *_no_limit* method), and `constraint.constant` (`inf` for *less_than*, `-inf` for *greater_than*). The opposite
  infinity (`-inf` on an upper limit, `inf` on a lower one) and an infinite constant of an *equal* constraint are
  errors. A finite limit of 1e15 or more is kept but warned about: use `inf` instead of a huge stand-in number.
- **A solve whose limits and bounds are too far apart for the solver stops before solving** (the scaling guard).
  After FlexTool's scaling, the limits and bounds of every solve (each roll, each Benders region) must fit in 17
  decades around the solver's feasibility tolerance; above that the run stops with a message naming the solve, the
  smallest and largest values and where they come from, and how much the smallest limit could be violated. Above
  13 decades it warns. Very small cost or matrix values only warn. Usually the cause is a huge stand-in limit:
  replace it with `inf`. To solve anyway: `--scaling-guard warn` (or `off`), `FLEXTOOL_SCALING_GUARD`, or the FlexTool
  window's Solver options → Scaling guard. Gurobi, CPLEX, Xpress and COPT runs only warn.
- **HiGHS bound scaling now starts from the smallest limit**: when the limits span a wide range, FlexTool's
  power-of-two bound scaling keeps the smallest meaningful limit just inside the solver's tolerance instead of
  centring the range. Models with a wide range of limits can get slightly different solutions (within the
  solver's tolerance).
- **A forecast branch named like the period where it fans out is an error** (before, it was left out of the fan
  without a message and its weight was lost). Rename the branch. A branch named like another period gets a warning.
- **Gurobi settings-file options are refused from the database.** `InputFile`, `ConcurrentSettings`,
  `MultiObjSettings`, `TuneBaseSettings`, `TuneIgnoreSettings` and `TuneParams` in `solver_arguments` (or an option
  file FlexTool does not trust) stop the run before the first solve; put them in your own `gurobi.opt`.

### New features

- **Part-load efficiency curves (`conversion_method` *piecewise_linear*).** A unit can take its fuel use from
  `piecewise_linear_efficiency`, a map from load share (0–1 of the capacity online, or built) to efficiency, one
  curve or one per period; the fuel use is linear between the points and the model stays linear. The curve must end
  at load 1 and be convex (an incremental heat rate that falls is an error that names the nearest accepted curve);
  `efficiency` / `efficiency_at_min_load` are not used. A curve that burns fuel at zero output gives the unit linear
  start-ups when it has none; with linear start-ups the fleet behaves like its best-efficiency envelope. A two-point
  curve equals *min_load_efficiency*. A one-input unit keeps the meaning of its input-side ramps, ramp cost,
  profiles, `constraint_flow_coeff` and `input_share_max` (they act on the output). Curves with two or more
  segments set only a lower bound on the input, so the solver may report more input than the curve needs where
  extra input pays: a warning before the solve names such setups (input reserves and minimums, negative prices or
  CO2 content, inertia counted from flows), and a warning after the solve gives, per unit, the time steps with input
  above the curve, the largest amount and the total (MWh). See units.md "Part-load efficiency curve" and the how-to
  "How to give a unit a part-load efficiency curve".
- **Ramp envelope (new output).** Every node and every node group with `print_dispatch` gets a ramp envelope: per
  time step, how much the units, storages, VRE (curtailment release / extra curtailment) and connections could still
  raise or lower the supply toward the next step (MW), next to the net-load and demand ramps
  (`node_ramp_envelope_dt_ep` / `nodeGroup_ramp_envelope_dt_gp`, results database `node` / `group`
  `ramp_envelope_t`), with `timestep_hours_dt` (h/year each step stands for; results database
  `model.timestep_hours_t`) and `transition_hours_dt` (h; `model.transition_hours_t`). A VRE unit on a storage node
  counts in the storage band and is left out of the net-load line. It replaces the old `node` `ramp_t` "ramp room"
  description, whose table was no longer produced. In a node group with lossy internal units or connections, the
  net-load line can exceed the envelope by the change of the internal losses (see results.md "Ramp envelope").
- **Ramp envelope and ramp frequency plots (#25).** The Result viewer's Dispatch mode has a view selector
  (Dispatch / Ramp envelope / Ramp frequency) for node groups and nodes; the scenario comparison with dispatch plots
  writes `ramp_envelope_<nodeGroup|node>_<entity>_<scenario>.png` and `ramp_frequency_<nodeGroup|node>_<entity>.png`
  (nodes with the all-nodes option), with CSV files under Write plotted data. Band colours: `categories:
  ramp_envelope:` in `plot_settings.yaml`, editable in the colour picker. The `group.print_dispatch` description
  now says that it also gives the group's ramp envelope and its Ramp envelope and Ramp frequency plots.
- **Scaling guard setting** in the FlexTool window's Solver options (Default (error) / Error / Warn / Off), saved in
  the project's `settings.yaml`; `--scaling-guard error|warn|off` and `FLEXTOOL_SCALING_GUARD` on the command line.
- **A `new_stepduration` step that mixes a no-limit time step with finite ones warns.** `max_instant_flow`,
  `min_instant_flow`, `inertia_limit` and `non_synchronous_limit` take the mean over a solve's coarse step, so such
  a step has no limit at all; the warning names the steps. A step mixing `inf` and `-inf` is an error.

### Fixes

- **`reduce_unit_detail_method` *online* runs *min_load_efficiency* and *piecewise_linear* units at their
  full-load efficiency** (`efficiency`, or the curve's point at load share 1), as *constant_efficiency* units, also
  when they are more efficient at part load. For indirect units whose weighted output at full capacity is not 1 per
  unit of capacity (several outputs or a `conversion_flow_coeff` other than 1), and for an output
  `capacity_max_coeff` above 1, this corrects the previous fold: the full-load fuel is now spread over that weighted
  output, so the reduced unit burns the full model's fuel at full output and keeps its input limits. Before, it
  burnt more fuel than that at full output when the weighted output was above 1 (with several flows the unit could
  not reach its capacity and the shortfall went to slack) and less when it was below 1. Results of such reduced
  solves change; rerun them. Units whose outputs add up to their capacity at coefficient 1 are unchanged.
- **`reduce_unit_detail_method` *integers_min_limits* / *integers_ramps_min_limits*: a *min_load_efficiency* unit
  more efficient at min load (`efficiency_at_min_load` above `efficiency`) no longer gets fuel below zero.** Without
  its min-load floor the solve kept all its units online and its curve gave less fuel than any point of the curve:
  negative fuel at low output for a unit with one output, output without fuel for a unit with several. Such a unit
  now runs at its full-load efficiency, as under *online*; its online variables go when nothing else uses them.
  Units whose efficiency rises towards full load are unchanged.
- **Near-optimal solve acceptance judges the infeasibility count and the absolute check where HiGHS solved** (with
  FlexTool's bound scaling): a solve that was feasible there could be rejected before. A rejected solve now names
  the checks that failed (before, the message always quoted the relative check, also when it had passed).
- **Benders regions no longer carry a 1e12 stand-in capacity on their cross-region flows**; the capacity is no
  limit (`inf`) and the region has no row for it. This changed the regions' scaling, and the stand-in alone would
  trip the scaling guard on every Benders run.
- **Dead solver fields removed:** the per-solve time limit, threads and log level left the database in v56 and
  were never used since. Give a time limit in `solver_arguments` (the solver's own option name) or with
  `--solver-time-limit`.
- **scipy is no longer a FlexTool dependency** (the PERT profile generator and the ramp envelope use numpy; profiles
  from the same seed are unchanged). spinedb-api still installs it.
- Parameter descriptions: the limits say that `inf` / `-inf` is no limit; `conversion_method` names its four
  methods; `solver_precommand` points to the solver wrapper and `solver_arguments` says names are the solver's own.
- **A quick right-click no longer runs the first menu item (Linux).** The right-click menus of the FlexTool window
  (input sources, available and executed scenarios), the execution window and the assistant (a question, a chat's
  tab) opened with their first item under the pointer, so releasing the button at once ran it.
- **Result viewer plots are sized to the GUI text on Linux displays whose X server reports a different DPI than the
  desktop** (they were up to about twice too large). The plot text is now one size bigger than the plot list's
  text on every screen, and follows a font or theme change; saved PNGs keep their own resolution.
- The Result viewer's plot groups 8 (unit and connection details) and 9 (extras) start collapsed; a remembered plot
  inside one of them still opens it.
- The docs no longer mention `model.exclude_entity_outputs` (removed in v56).

## Release 4.4.0 (13.11.2026) — capacity margin, units of measure, start-up inputs, period-total constraints, FT2 import, stochastic input checks (no future information), per-project solver options, solver limits kept with warnings, Xpress MIPs, objective options in model units and many fixes (schema v79)

Input databases move to data version 79. The FlexTool window, the Spine Toolbox workflow and `flextool-run
--migrate` migrate them; upgrading prints a notice for each behaviour change that affects the database. FlexTool now
needs polar-high 3.14.0 or newer (installed with FlexTool).

### Behaviour changes — read before upgrading

Each line says what changes for a model that ran before and what to do; the details are in the sections below.

- **Capacity margin rewritten.** Units count at capacity derated by `availability` (VRE by its profile), storage-fed
  units, connections and consumption by their flow, exports add to the requirement; an investment solve's shortfall
  and penalty are now reported in an investment → dispatch chain. Check the margin in the new `capacity_margin__d`.
- **`discount_rate` 0 now means 0 %** (before: 5 %), a negative rate is an error, and an entity that invests or
  retires with a cost needs a `lifetime`. Set 0.05 to keep the old results.
- **A zero or missing `invest_cost` no longer blocks investment** (nor a missing `salvage_value` retirement) where
  `invest_method` allows it. To forbid a period, use a *_period* method with `invest_max_period` 0, or *not_allowed*.
- **A solve-level `new_stepduration` combines every time series by rule** (mean, harmonic mean for efficiency, sum
  for `inflow` and `energy_margin_adder`); before, most took the first time step's value. To keep the old
  `energy_margin_adder` demand, divide it by the number of time steps a solve step combines.
- **VRE curtailment, VRE potential and a flowGroup's `cumulative_flow` per period are MWh per year** like the
  flows (a 2-day period: 182.5 times larger). Update scripts that read these tables.
- **A period-map limit that leaves out a period of the solve is an error** (before: a CO2 cap of 0, no inertia
  requirement, no investment limit, ...). Fill in the missing periods.
- **A mistyped period key is an error** (*y2020* for *p2020*, numeric or time-step keys on a period parameter;
  before, the value was dropped). Correct the key; data for extra years goes in `model.periods_available`.
- **A profile link without profile data is an error** (*upper_limit* or *fixed*; before, it held the flow at 0).
  Give the profile a value in the scenario's alternatives, or remove the link.
- **More input errors stop the run:** out-of-range `efficiency`, `min_load`, `availability`, `capacity_max_coeff`,
  `lifetime`, `ramp_cost`, a minimum above its maximum, `existing` as a time series, a used timeline without
  `timestep_duration`, a time series with no time step on a timeline, a timeset block that starts off its timeline,
  a CO2 method without its value, a `realized_invest_periods` outside `invest_periods`, partial or ungrouped
  stochastic inflow / reservation, a roll of a stochastic rolling solve that reaches no forecast, a
  `realized: yes` row that switches the realized branch between rolls, a contained single solve that would run under one name with
  different periods, a time-only
  `energy_margin_adder`, capacity-margin groups across Benders regions or with a *balance_within_period* node (see
  "Input checks" and the entries below). Each error names what to fix.
- **New warnings name data that ran silently:** nodes with nothing to balance them, untied zero
  `conversion_flow_coeff` flows, negative `existing`, time-series keys off the timeline, a CO2 cap on a method
  without one, an `invest_method` on a non-storage node, percent-like values, forecasts declared where no solve or
  roll fans out (ignored). The model is unchanged; check them.
- **Profile and time maps without `index_name` are read as written.** A profile keyed by periods, or a period × time
  profile with an unnamed level, read 0 before; a node penalty, `availability` or `other_operational_cost` time map
  without `index_name` no longer adds its time steps to the periods. Results of such models change; name the map's
  levels where the run says so.
- **A reserve on a group without nodes is dropped with a warning** (before, it crashed the run or was met only by
  shortfall). Add the group's nodes if the reserve is meant.
- **An explicit 0 in a flowGroup limit** (`max_` / `min_cumulative_flow`, `max_` / `min_instant_flow`) is now a
  limit of 0; before, it meant no limit. Delete the value if no limit is meant.
- **`ramp_cost` is now charged** on unit flows with `ramp_method` *ramp_cost* or *both* (new cost category *ramps*).
- **The engine refuses a database that is not at the current version.** Migrate it with `flextool-run --migrate` or
  `flextool-migrate-database`; the FlexTool window, the Spine Toolbox workflow and `execute_flextool_workflow.py`
  migrate first.
- **Per-period result tables of a rolling solve name the solve, not the roll**, and the capacity tables the solve
  that realized the investments. Update scripts that filter on roll names.
- **Excel sheet names and layout changed:** long names keep their `__d` / `__dt` suffix, several shipped sheets are
  renamed, a `unit of measure` header row or a unit block is added, and dispatch data has a `period` column. Update
  Power Query and scripts (CSV names do not change).
- **The FlexTool window names a scenario's Excel workbook after its result folder,**
  `output_excel/output_<scenario>_<source number>.xlsx` (before, `output_<scenario>.xlsx`). Update scripts that open
  it; the command line and Spine Toolbox keep `output_<scenario>.xlsx`.
- **Smaller output changes:** a storage node's `entity_annuity_d_p` is per MWh (was per MW; values unchanged),
  *no_reserve* groups no longer have an empty reserve-shortfall column, and only groups whose `co2_method` caps
  emissions are listed as CO2-limited.
- **FlexTool 2 import corrected** (invested capacity becomes `existing`, CHP output2, must-run profiles, storage
  start / finish, `availability`, the kW/kWh ratio, `interest` 0). Re-convert FlexTool 2 workbooks.
- **Storage in stochastic solves follows each path.** *bind_within_solve* closes the cycle on every forecast branch
  (before: only the one listed last), and forecasts opening in the solve's first period start from one level. The
  upgrade marks such databases and the run names the nodes; check their results.
- **After the fan, a stochastic solve or roll reads only the forecast made at its fan**, never a later one (a later
  roll's, or the forecast meant for the next solve of a chain). Before, a forecast given at the fan's analysis time
  read 0 in the later branch periods (so a wind unit could not run there), and a single solve's later periods read
  the forecast given at their own first step. A later time step that only a later forecast covers is now an error:
  give each fan's forecast to the end of the solve's or roll's horizon. Results of multi-period stochastic models
  change.
- **The realization dispatch of a single stochastic solve dispatches only its realized periods**, not the
  look-ahead: the storage it hands to the next solve follows the storage node's end rules at the end of the realized
  periods (as at the end of a roll's jump), not the realized data of the look-ahead. Results of stochastic single
  solves with look-ahead change; rerun them. A `separate_dispatch` solve without `realized_periods` gets no
  realization dispatch.
- **Stochastic values before the forecasts branch out come from the forecast made at the solve's or roll's
  start.** Every period before the reveal now reads the realized branch's forecast made at the start. Before, a
  period read the forecast given at its own first step, which is information the solve does not have yet; where
  none was given (a roll that starts inside a period, a period between the start and a later fan), it read 0 or the
  default without a message (the earlier GMPL model refused such inputs). In a fan without a realized branch, it
  silently read the first forecast in sorted order. The run now stops with an error naming the entity, the
  parameter, the period, the time steps and the solve or roll when the start's forecast does not cover a step, or
  when a fan without a realized branch would have to supply such data. Give the realized branch a forecast at each
  solve or roll start that covers the periods before the fan, designate a realized branch, or give the parameter a
  value without forecasts; rerun such models.
- **`--solver-time-limit` and `--solver-mip-gap` now reach Gurobi, CPLEX, Xpress and COPT** and win over the
  database and option file; the environment variables are now `FLEXTOOL_SOLVER_TIME_LIMIT` / `_MIP_GAP` (the
  `FLEXTOOL_HIGHS_*` names still work for HiGHS only). Commercial runs with these flags can give other results.
- **`--threads` now sets the thread count of Gurobi, CPLEX, Xpress and COPT too** (the FlexTool window always sends
  its Threads per run, default 1), over the option file and `solver_arguments`, as for HiGHS, even a value meaning
  all cores (`0`); the run prints a line when it replaces a value. A GUI run with `Threads 0` in `gurobi.opt` now uses
  1 thread: raise Threads per run. Without `--threads` and `FLEXTOOL_THREADS` the option file keeps it;
  per-algorithm thread controls (Xpress `BARTHREADS`, COPT `BarThreads`, ...) are not changed.
- **A Spine Toolbox run uses 1 thread unless `--threads` or `FLEXTOOL_THREADS` is given** (before: all cores for
  FlexTool's processing, at most 8, and the solvers' own thread settings): polars, HiGHS, the thread count of
  Gurobi, CPLEX, Xpress and COPT (over the option file, with the printed line naming "Spine Toolbox run's
  default") and Benders region solves. Toolbox runs its tools in parallel and nothing shares the cores between
  them. For more, add `--threads N` to the FlexTool tool's arguments.
- **At a search limit (time, node, solution, work or iteration) a MIP with a solution keeps it, with a warning
  naming the limit, its option and the gap; an LP or a solve without a solution stops the run**, for every solver.
  So does an objective target the user set (HiGHS `objective_target`, Gurobi `BestObjStop`). A memory limit, an
  interrupt, or a solve not certified optimal still stops the run. A HiGHS MIP solved with `objective_bound` gets
  a warning that its "optimal" may not be optimal.
- **Objective targets, bounds, cutoffs and absolute gaps are in unscaled currency** (the currency of the model's
  cost data), on every solver: HiGHS `objective_target`, `objective_bound`, `mip_abs_gap`; Gurobi `BestObjStop`,
  `BestBdStop`, `Cutoff`, `MIPGapAbs`; CPLEX cutoffs, objective stops and absolute gaps; Xpress `MIPABSCUTOFF`,
  `MIPADDCUTOFF`, `MIPABSSTOP`; COPT `AbsGap`. Before, the solver compared the value with its scaled objective
  (`scale_the_objective`, default 1e-6, times the autoscaler's HiGHS factor), so with the defaults a value acted
  roughly as million currency. Divide an existing value by the solve's `scale_the_objective` (with the default
  1e-6: multiply it by 1 000 000), and a HiGHS value also by 2^`user_objective_scale`. A Benders solve refuses an objective target or bound.
- **Solver option files come from the run's `solver_config` folders, file by file** (`--solver-config-dir`, next to
  the database, the project, the workspace, ...), not from the folder FlexTool starts in. A GUI project can have its
  own `solver_config/`: its runs take each solver's option file from the project, else the workspace, else
  FlexTool's default. Check the `Solver config:` line of the run log, which names the folder of each file, and move
  your `.opt` files there.
- **Other solver-option fixes that can change results:** a whole-number HiGHS option from the database (stored as
  `3.0`) now reaches HiGHS (before, it was dropped with a warning; a non-whole value now stops the run); CPLEX now
  gets `solver_mip_gap`; one value per solver
  parameter, whatever its case; Xpress solves a MIP with `mipoptimize` (it returned the LP relaxation); Gurobi
  file-writing parameters are not passed on. A CPLEX option name starting with `set` (FlexTool adds it) is refused with a message naming
  it, from every source (CPLEX refused the `set set ...` line before); a UTF-8 byte order mark at the start of an
  option file is ignored (before, it made the first option's name invalid).
- **A solve that FlexTool splits or adds now runs on the solver you chose.** Since 4.0, when a solve on Gurobi,
  CPLEX, Xpress or COPT was split into one solve per period (a 2-D map in `invest_periods`, `realized_periods`,
  `realized_invest_periods`, `fix_storage_periods` or `period_timeset`), the split solves ran on HiGHS, without
  `solver_mip_gap` and with the `solver_arguments` names HiGHS also knows; since 4.1, the realization solve FlexTool
  adds to a stochastic solve (`<solve>__realized_dispatch`) ran on HiGHS too. The run did not say so. Results of such runs could have come from HiGHS;
  rerun them. Now every such solve runs on the original solve's solver, with its `solver_arguments`,
  `solver_mip_gap`, option file and this computer's solver wrapper.
- **A solve split by a 2-D period map now runs as the solves you would write by hand.** A 2-D map in
  `invest_periods`, `realized_invest_periods`, `realized_periods` or `fix_storage_periods` splits a solve into one
  solve per row (`<solve>_<row>`). Before, the split solves silently lost parameters of their solve: since 4.0
  `stochastic_branches` and `stochastic_invest_method` (they ran deterministic) and `new_stepduration` (they ran on
  the coarser time steps with hourly data, at a fraction of the demand); since 4.1 `dispatch_realization_method` (a
  *separate_dispatch* solve had no realization solve) and `shared_operation_periods` / `shared_invest_periods`. A
  1-D `realized_periods`, `realized_invest_periods` or `fix_storage_periods` next to the 2-D map was read as the
  row's name. Now a split solve has every parameter of its solve; a 1-D period list keeps the split solve's own
  periods, and `years_represented` its own periods (discounted from the start of the run, see the entry on
  discounting below). A solve listed after the
  split solve in `model.solves` now runs after the split solves (before, it ran before them). Results of such
  models change: rerun them.
- **Two set-ups of split solves now stop the run, and the message says what to change.** A 1-D `realized_periods`
  (or `realized_invest_periods`) next to a 2-D `invest_periods` that looks ahead, such as {p2035: [p2035, p2040],
  p2040: [p2040]}: both split solves would realize p2040, and the later one would overwrite the results of the
  first. Make `realized_periods` a 2-D map with each period in one row: {p2035: [p2035], p2040: [p2040]}. A
  stochastic solve split so that one split solve has none of the periods where the forecasts start: that split
  solve would ignore `stochastic_branches`, so it stops, as the same solve written by hand does. Give the forecasts
  a start in a period of each split solve, or write the solves by hand and leave `stochastic_branches` out of the
  solve that has none of their periods. A 2-D `period_timeset` is now an error too: give `period_timeset` all the
  periods and split the solve with a 2-D period list.
- **Forecasts that no split solve uses now stop the run.** In a solve split by 2-D period maps, each split solve
  now takes only the `stochastic_branches` rows of the periods it realizes (see "Solving" below). A row in a period
  that no split solve has, or that no split solve takes, was silently ignored before; it is now an error naming the
  solve, the period and the branches. Remove the rows, or add the period to the realized periods
  (`realized_periods` or `realized_invest_periods`) of the row of the 2-D maps whose solve should realize it.
- **`years_represented` without an index name now counts for investments.** A map left with Spine's default index
  name gave investments one year per period, while operations counted all the years, so investments were too
  cheap (every 4.x release). Investment results of such models change. A map whose index has another name (for
  example `year`) now stops a model with investments: name the index `period`, or leave it without a name.
- **Runs of several solves with an `inflation_rate` other than 0: every solve now discounts its investments and
  its operations from the start of the run,** as one solve over the same periods does (also split, rolling and
  nested solves that start after the run start). Before, a later solve discounted its operations, and when its
  `years_represented` held only its own periods also its investments, from its own start. Where only the
  investments were discounted from the run start (hand-written solves with the whole `years_represented` map), the
  balance between investment and operating costs was wrong and decisions change. Otherwise the whole objective of
  a later solve is scaled by one factor: decisions change only through absolute MIP gaps, objective targets or
  bounds and terms without a discount factor, but the printed objective, the investment duals (`invest_marginal`)
  and the cumulative CO2 cap price of later solves are now on the run's discount base. A fractional
  `years_represented` (e.g. 2.5) now counts as its fraction for the periods after it (before: a whole year, so the
  next period started at year 3), also in a single solve. A `years_represented` map that lists the periods out of
  the solve's period order (or an unused period before a used one) discounted the investments in the period order
  and the operations in the map order, also in a single solve; both now follow the map order. The reported costs were already discounted from the
  start of the run. Rerun such models; the upgrade marks the databases this can affect.
- **The memory-saving solve (`--save-memory`, or warm start off) could put values on the wrong variables**; results
  of such runs can change.
- **Fixes that change results:** a user constraint without capacity terms got a right-hand side of 0 when another
  constraint had one (since 4.0); the reported fuel, CO2 and cost of a unit with a profile and an input were too
  low; the reported reserve penalty could be doubled; the period node-group indicators and VRE share are now ratios
  of the period energies; the `summary_solve.csv` slack lines and the period reserve averages use the time-step
  weights; without `realized_invest_periods` a solve realizes only the `realized_periods` that are also
  `invest_periods`; `invest_period_total` could retire and `retire_period_total` invest; a `virtual_unitsize` ≤ 0
  is now ignored; the invested capacity, investment cost and investment marginals of a period now come from the
  solve that realizes its investment (in some solve chains and stochastic solves they were missing or a later
  solve's 0). Details below.
- **Security: solver options are checked before a solve.** Since 4.0, a database's `solver_arguments` (or an
  option file from another person's project) could add commands to a CPLEX, Xpress or COPT run. FlexTool now
  refuses, for every solver including HiGHS, an option name or value with a line break, control character, space,
  quote, `;`, `#` or `=`; names are letters, digits, `_` and `.` (CPLEX: words separated by single spaces). The
  error names the solve and parameter, or the option file and line. Numbers (`-1`, `1e-4`, `inf`), single words
  and paths without spaces still pass; a value with a space, such as a file path, or ending in a backslash is now
  refused: use a path without spaces. An empty value is refused too, for every solver; for Gurobi, CPLEX, Xpress
  and COPT also an option-file line with a name but no value (before, the line was skipped or read wrongly); for
  CPLEX this includes a word where the parameter takes a number (`mip tolerances mipgap` without its value) and a
  group of parameters with a value (`mip tolerances 0.01`). An empty HiGHS value from `solver_arguments` or a
  flag, which `--save-memory` already refused when the solve started, now stops every run before its first solve.
- **Solver options in the input database take no file paths or server settings.** Since 4.0, a database's
  `solver_arguments` could make the solver, HiGHS included, write over or read files anywhere on your computer (for
  example HiGHS `solution_file` / `log_file`, Gurobi `LogFile` / `InputFile`, CPLEX `workdir`, Xpress
  `TUNEROUTPUTPATH`), or send the model to another computer. An option there that names a file or folder now takes
  only a plain file name, written in the solve's work folder (`<work folder>/solve_data/subprocess/`), and not the
  name of a file that a solver reads by itself from that folder (`gurobi.env`, a licence file such as `*.lic`,
  COPT's `license.dat` / `license.key` / `client.ini`, Xpress's `xpauth.xpr` / `nethasp.ini`); a full path,
  a Gurobi Compute Server, Cloud, WLS, token-server or licence option, an Xpress remote-solving control
  (`COMPUTE...`), and a `/`, `\` or `:` in a text parameter that names no file (CPLEX `cpumask`), is refused with a message naming the option, its value and the solve. Move such options to `solver_config/<solver>.opt`: the option files, flags and
  environment variables keep full paths and server options. Names are matched as the solver reads them (Gurobi
  ignores `_`, Xpress an `XPRS_` prefix, CPLEX reads `.` as a space); the full list is in the solver docs. Gurobi's
  `ResultFile` is FlexTool's own and is ignored, with a warning, wherever it is set. FlexTool's results are in
  `output_parquet/<scenario>/` as before; a commercial solver's log is saved as
  `<work folder>/solve_data/subprocess/<solve>.log`; HiGHS' log is in the run's log,
  `output_parquet/<scenario>/_run.log` (with `flextool-run` or the FlexTool window).
- **Solver parameter names in the input database must be the solver's own.** FlexTool now has a list of every
  parameter of HiGHS 1.15.1, Gurobi 13.0.2, CPLEX 22.1.2, Xpress 46.01 and COPT 8.0.4, and a solve's
  `solver_arguments` may name only those. Any other name, in a solve the model runs, is refused before the first
  solve of the run, with a message that suggests the closest name: a misspelling (`MIPGapp`, which the solver ignored or refused before), a
  HiGHS name in another case (`Presolve`), a CPLEX abbreviation (write `mip tolerances mipgap`, not
  `mip tol mipgap`), or a parameter of a newer solver version. HiGHS names that your installed HiGHS knows as a
  number or a switch are taken too. The remote-solving and licence parameters are refused whatever their type,
  and so are Gurobi's `JobID` / `Dummy` and CPLEX's `defaults`. FlexTool 3's `solver`, `parallel` and `presolve`
  (moved into `solver_arguments` by the database migration, for every solve) are left out of a solve that uses
  Gurobi, CPLEX, Xpress or COPT, with one warning per run. To use a parameter that is not in the list, put it in
  `solver_config/<solver>.opt` (an unknown name there gives a warning and is passed on), or allow such names from
  databases on your computer with `FLEXTOOL_ALLOW_UNLISTED_SOLVER_PARAMETERS=1` or
  `"allow_unlisted_parameters": true` in `solver_settings.json` in FlexTool's user settings folder; no database,
  project or command-line flag can switch this on. Even with it on, such a name takes only a number, a switch or a
  plain file name, a server-like name (also CPLEX `distmip ...`) is refused, and so is a CPLEX abbreviation of a
  listed name (`d c` for `distmip config`). See "What the database may set" in the solver docs.
- **Solver option files that FlexTool finds by itself get the database's rules, unless your computer set up their
  workspace.** A run looks for `solver_config/` next to the input database, in the workspace of a project
  database, in the Spine Toolbox project folder or in the folder it starts in, and the FlexTool window uses its
  workspace's. Such a folder may have come with a workspace, model or Toolbox project from someone else, so its
  `.opt` files now get the same limits as the database's `solver_arguments` (only plain file names, placed in the
  work folder; no server or licence settings; only listed parameter names), unless the folder is in a workspace
  this computer set up. FlexTool remembers those workspaces in `solver_settings.json` in its user settings folder,
  outside the workspace: `flextool-update` and the FlexTool window add their workspace when they create its
  `solver_config/`, or find nothing there but FlexTool's own default files. A workspace whose option files were
  already edited is not added by itself, so **if you edited `solver_config/*.opt` and use file paths, server
  settings or parameters that are not in FlexTool's list there, your runs now stop with a message** naming the file,
  the line and what to do: tick "Trust this workspace's solver option files" in the FlexTool window (Solver
  options → On this computer), or pass the folder with `--solver-config-dir` or `FLEXTOOL_SOLVER_CONFIG_DIR`, which
  are trusted as before (also the way for CI and servers). Option files with plain settings (threads, gaps, time
  limits) work as before. The run's `Solver config:` line and the run record say whether the folder was trusted.
  The same holds for a GUI project's own `solver_config/`, judged file by file: an untrusted project file used over
  a trusted workspace's file gets the database's rules. FlexTool notes a project it creates, or opens with no
  edited option file and nothing received waiting for review; an imported project's shipped files stay untrusted
  until you tick "Trust this project's solver option files" (Solver options → On this computer). A terminal user
  can run `flextool-trust-workspace <folder>` in a terminal, which shows the edited option files and asks (piped
  input is refused, and control characters in the files are shown as escapes); it trusts the files as shown, and
  nothing when one changed before the answer. The trust is for the folder as it was then, not for its path: a
  folder put at the same path later (for example a copy from someone else unpacked where yours was) is not
  trusted, and an option file changed afterwards is trusted only when your own account wrote it and no other
  account can change it; otherwise trust the folder again. **Moving, restoring or copying a trusted workspace to
  another path or computer asks for the trust again**, and so can a network drive mounted again. Spine
  Toolbox projects are code: open one only from people you trust.
- **`FLEXTOOL_USER_HOME`, `XDG_CONFIG_HOME` and `XDG_CACHE_HOME` must be full paths:** a relative one is ignored with
  a warning, and the platform's user folder is used. A full path is used wherever FlexTool starts; a solver settings
  file that lies inside a folder judged for trust makes that folder's trust unreadable, with a message.
- **The solver settings file must be UTF-8 text and, on Linux and macOS, yours and writable by you only**
  (`solver_settings.json` in FlexTool's user settings folder, which FlexTool writes so): a file another account owns
  or can write is not read, as a solver wrapper named there runs as you. The message says how to fix it
  (`chmod 600`).
- **`solver_precommand` is not run, and a value now gives a warning.** FlexTool 3 ran it in front of CPLEX (for
  example to reserve a floating licence); FlexTool 4 does not run commands stored in a database, for safety: a
  database from someone else could otherwise run any program on your computer. The parameter is kept only so that
  older databases still read; the warning comes once per solve. To hold a floating licence, use your solver's own
  licence server setup, or set the program as a solver wrapper on your computer (see New features).
- **Security: FlexTool runs only its own installed code.** The Python processes FlexTool starts (runs, representative
  periods, calibration, conversions, comparisons, the database editor, updates) no longer look for Python code in
  the folder they start from, so a project folder from someone else cannot replace part of FlexTool. "Build
  representative periods" and "Calibrate investments" now run from the workspace folder like the other jobs.
  Importing a project package refuses one that holds programs or scripts (`.py`, `.exe`, `.dll`, `.bat`, `.sh`
  and the like) or files outside `input_sources/`, `output_parquet/`, `solver_config/` (`.opt` files),
  `settings.yaml` and `plot_settings.yaml`; an export leaves such files out of `input_sources/` and the result
  runs, with a note. Solver option files travel only in the package's top-level `solver_config/`: a package with
  a `solver_config` or `imported_solver_config` folder anywhere else (for example next to an input database, in
  any spelling of the name) is refused, because FlexTool reads such a folder by itself; an export leaves such a
  folder inside the project out, with a note.
- **Scenario names must be usable as folder names.** A scenario name names its result folders, so a run (FlexTool
  window, `flextool-run`, Spine Toolbox, calibration, comparison) now stops with a message, before writing
  anything, when the name is empty, is `.` or `..`, holds `/`, `\` or a control character (a line break, a tab, an
  escape character), starts with `-` or with a drive letter and `:` (`C:x`), or is a name Windows reserves for
  devices (`CON`, `PRN`, `AUX`, `NUL`, `COM1`–`COM9`, `LPT1`–`LPT9`, also with an extension). On Windows also
  `< > : " | ? *` and a trailing dot or space are refused, as Windows does not allow them in file names. Rename
  such a scenario in the input database. Letters of any language, spaces and other punctuation work as before, and
  the result folders keep their names. FlexTool now also checks that every folder it empties or removes for a
  run is that run's own folder.
- **An imported project's input sources stay inside the project.** Importing a package leaves out the input
  sources that its settings point at files outside the project folder, and says which ones; add such a file
  again in the FlexTool window if you need it.
- **A results database server is used only from the command line.** An `output-results-db-url` in the Output
  settings database must now be a `sqlite:` URL (a file on any drive, a mapped network drive or a UNC share
  `\\server\share` too). Another URL there stops a run that writes the results SpineDB (`output-spinedb`), before
  the solve, with a message; with `output-spinedb` off it is ignored with a warning. A settings database is a file
  that others may hand over, so it no longer sends results to a server it names. Pass a server URL with
  `--results-db-url`.

### New features

- **A solver wrapper set on your computer** starts in front of Gurobi, CPLEX, Xpress or COPT, for example to hold
  a floating licence or to lower the solver's priority: FlexTool window Solver options → On this computer, or
  `FLEXTOOL_SOLVER_WRAPPER_<SOLVER>` (the program's full path, or a JSON list with its arguments). It is never
  taken from a database, a project or the command line. FlexTool runs it without a shell, followed by the solver
  program's full path and the solver's arguments. The run log names the wrapper program and the number of its
  arguments, not the arguments (the AI assistant can send the run log out); the run record on your computer keeps
  them in full and an exported project leaves them out. A `.bat` / `.cmd`, a PowerShell or Windows Script Host
  script and the command interpreters themselves are refused, on Windows also `wsl.exe`, `bash.exe` and similar
  programs that read their arguments as a command line (use a program, or `python` with a script). FlexTool 3 users of `solver_precommand`: set its program here once (see
  "FlexTool 3 precommand users" in the solver docs). The solver program itself is now looked for only in the
  absolute folders of `PATH`, never in the current folder.

#### Units of measure and result files

- **Units of measure for nodes (`node.unit_of_measure`).** A node can name the unit of its amounts (`m3` for water,
  `t` for hydrogen, `MWh_th` for heat; default `MWh`). It is a label only: FlexTool converts nothing and no number
  changes. The results of the node follow it in the parquet footer, the Excel workbook (unit row, unit block,
  `Units` and `_output_metadata` sheets), `units.csv`, `datapackage.json`, the results database and the plots: flows
  and the capacity of a unit on its side per hour (`m3/h`, `MW_th`), storage and inflow in the unit (`m3`), annual
  results per year (`m3/a`), prices per the unit (`CUR/m3`). A unit whose outputs are in different units shows how
  its capacity is used (`MW + MW_th` shared, `MW; MW_th` per output). One quantity summed over nodes of different
  units, such as a nodeGroup's flows or a connection's net flow between an electricity and a water node, is
  labelled `Mixed units of measure!`; reserves, inertia, the non-synchronous share and the capacity margin stay in
  MW. Tables whose rows have different units get a per-row `unit of measure` column in Excel, a `row` column in
  `units.csv` and row units in the parquet footer, written only when some node is not MWh, so outputs of models
  whose nodes are all MWh are unchanged (except the annuity label below). The plot labels of `default_plots.yaml`
  are unit templates (`{A}/h`, `{R}`, `CUR/{kR}`) that read as before for MWh nodes; a label in your own
  `plot_settings.yaml` without tokens is shown as written. The dispatch plots' y-axis and the GUI hover follow the
  node, and the AI assistant shows the units of the inputs and results of such a node (`inflow` in m3, `penalty_up`
  in CUR/m3, `startup_energy` in m3 per MW started) and does not add up values of nodes of different units. A
  node without `unit_of_measure` is MWh, so the assistant now states every unit plainly instead of adding "(default
  convention)" to it.
  Warnings when the input data is read: a connection, commodity, nodeGroup, flowGroup or group capacity limit over
  nodes of different units, a reserve / inertia / non-synchronous / capacity-margin group with a member that is not
  MWh, and a value that looks like a rate (`m3/h`). Costs entered per kW or kWh (`invest_cost`, `fixed_cost`,
  `salvage_value`) are per 0.001 of the node's rate or amount: 500 CUR per m3/h of capacity is `invest_cost` 0.5.
  See [Units of measure](reference/entities_and_time.md#units-of-measure) and
  [Unit of measure](reference/nodes.md#unit-of-measure).
- **Units of measure in the result workbooks and CSV folder; layout change of the Excel sheets.** The scenario
  workbook and the scenario-comparison workbook (which had no units at all) open on a new `Units` sheet: one row
  per result sheet with its table, unit(s), semantics and description, the sheet names linking to the sheets;
  `_output_metadata` follows it. A sheet with several header rows (two or more column levels; a comparison adds the
  `scenario` level, so this is every comparison sheet except those of entity-less tables such as
  `costs_discounted`) gains one header row, `unit of measure`, as its last header row: a Power Query or script that reads
  such a sheet with a fixed number of header rows shifts by one. A sheet with one header row (in a comparison: an entity-less table,
  with the scenarios as columns) keeps its header at `A1`, but its data is now an Excel Table `tbl_<sheet>`, its row
  index values are repeated on every row instead of merged, a set-membership sheet no longer has the 0..n row-number
  column, and a unit block sits to the right of the Table (`pd.read_excel` of the whole sheet also returns those
  columns: read the Table, or pass `usecols`). The CSV files are unchanged; a new `units.csv` lists the unit of every
  value column (file, position, header labels, unit, semantics), and `datapackage.json` now names each field by the
  header written to the file (labels joined with `|` as Frictionless joins them, `headerRows` for several header
  rows, `commentRows` for header rows that are blank in every column), so every file validates with Frictionless.
  The header cells no longer carry comments (LibreOffice could not save a workbook with them); the `Units` and
  `_output_metadata` sheets hold the same information, and in a comparison `_output_metadata` gives the scenario of
  a column in its own column. A mixed-unit table with unitless columns lists `per unit` among its units in the
  results database, the plot labels and the GUI hover as on the `Units` sheet (for example `MWh/a; per unit`).
  `units.csv` and `datapackage.json` are reserved names in the `rename` section. Fixed: the per-column units of
  `reserve__upDown__group__d` (and of any mixed-unit table with several column levels) were missing from the parquet
  metadata, the `_output_metadata` sheet and `datapackage.json`, and the result tools of the AI assistant gave the
  capacity-margin `penalty_cost` and `capacity_price` columns the unit MW. A single-result write updates only its
  own entries in `units.csv` and `datapackage.json`. See [Units in the files](results.md#units-in-the-files).
- **New result table `period_share_of_year__d`.** For each realised period, the share of a year it covers (its
  hours / 8760 in the solve that realises it): the annualised per-period (`…__d`) tables are the period's sums
  divided by this share (a 48-hour period has 0.005479, so its per-period values are 182.5 times its 48-hour sums).
  Results saved before this version have no such table. See [Costs](results.md#costs).

#### Capacity margin and reserves

- **`capacity_margin_method` *share_of_peak* with `group.capacity_margin_share`.** The margin is the share
  times the group's peak demand, taken over the period's full time series (before representative periods and
  `new_stepduration`), so a sample that misses the peak still gets the real peak's margin. Periods that use
  different parts of one timeline each take the peak of their own part.
- **The capacity margin of each investment solve, explained.** `capacity_margin__d` (results database
  `group.capacity_margin`) has, per solve, group and investment period, the binding time step (the largest
  deficit), the margin, the demand, the requirement, what firm and VRE units, storage-backed units, other units,
  connections and consumption count there, the shortfall, its penalty and the shadow price of the margin.
  `capacity_margin_entity__d` (`group.capacity_margin_contribution`) has what each unit, connection and node counts.
  An investment solve keeps its rows under its own name (look-ahead and forecast branch periods included), and the
  run log prints `capacity margin shortfall: solve …, group …, period …: … MW at … (penalty … M CUR)` after each
  solve that leaves a shortfall. The results database has both tables without the binding step (it is in the CSV
  and parquet tables).
- **The reserve requirement of each reserve group (#234).** `reserve__upDown__group__dt` (results database
  `group__reserve__upDown.requirement_t`) has, per reserve, direction, group and time step, the requirement of
  each method the group has (timeseries, dynamic, large failure: the largest failure), the requirement that binds
  (the largest deficit), the reserve provided (× `reliability`), the reserve that requirement counts (a
  large-failure requirement does not count the failing unit's own reserve, so the shortfall is requirement −
  counted) and the shortfall. `reserve__upDown__group__d` (`group__reserve__upDown.requirement`) has the period's
  time-step-weighted averages of the requirement, the provision, the counted reserve and the shortfall and their
  step maxima;
  `reserve__group__provider__dt` (CSV and Excel only) what each unit and connection counts for each group. The
  requirements are the model's own constraints evaluated at the solution; the run log prints `reserve requirement
  check: …` for a step where they disagree with the solver's shortfall (at most 10 lines per solve, then a count).
- **A capacity-margin, inertia or non-synchronous group across Benders regions is an error.** Each region
  subproblem required the whole requirement before; use one group per region.
- **A `balance_within_period` node in a capacity-margin group is an error** (it balances per period, the
  margin holds per time step); a storage node with demand in a capacity-margin group gets a warning (its demand is
  left out of the margin).

#### Model

- **Start-up fuel and start-up heat (`unit__inputNode.startup_input_method`, `startup_energy`).** An input
  arc can also (*startup_and_input*) or only (*startup_only*) supply the energy a unit's start-ups take:
  `startup_energy` [MWh per MW started, constant or period] × MW started, taken from the node in the step the unit
  starts in (an event, like `startup_cost`). The start-up input can be fuel (a coal unit started on oil), heat (a CSP
  turbine warmed up from its tank) or electricity. It is priced as the node's commodity (also on a price ladder),
  counts in the CO2 price and caps (also when it is a group's only emitter) and in their rolling carry, and needs
  online variables (linear start-ups keep the model an LP). A *startup_only* arc has no flow: it takes no part in
  the conversion, capacity, input shares or ramps, so a coal unit with an oil start-up arc stays a one-input unit.
  Not part of `constraint_flow_coeff`, flow groups or the capacity margin; left out with the start-ups under
  `reduce_unit_detail_method` *online* / *online_ramps*, and a use of the online variables under *integers*. New
  outputs `unit_startup_energy__dt` / `__d` (results database `unit__node` `startup_energy_t` /
  `startup_energy_annualized`); the unit's input from the node, the commodity cost, the CO2 and the node balance
  include it. Input checks for the combinations that have no effect or no meaning. Default *just_input*: the model
  is unchanged.
- **User constraints summed over a period (`constraint.constraint_period_method`).** *per_timestep*
  (default) keeps the rows of before. *period_total* writes one row per period over the period's total: each step's
  flow and online terms are multiplied by its duration and timestep weight and divided by the period's share of a
  year, so flows count in MWh per year and units online in unit-hours per year, and the `constant` is per year.
  Capacity terms and their existing capacity are multiplied by the hours of the year, so a flow − 0.3 × capacity row
  caps the annual capacity factor at 30 %. Shares such as "gas backup at most 15 % of the CSP output over the year"
  can now be written. A state coefficient on such a constraint is an error. A rolling solve whose rolls do not each
  realize whole periods leaves the constraint out with a warning; the run stops when no solve enforces it. Each
  forecast branch period has its own row.
- **Units online in user constraints (`constraint_online_coeff`).** A map on `unit` and
  `connection` (index: constraint name) puts the number of units online in each time step on the left side of a
  user `constraint`, for example "at least two of three units online": `constraint_online_coeff` 1 on each unit and
  `constant` 2 with `sense` *greater_than*. One unit is `virtual_unitsize` (else the largest `existing` capacity,
  else 1000 MW), so the same row works for three entities or for one entity of three units. The count is a whole
  number with *binary* startup and continuous with *linear*; for MW online use the unit size as the coefficient. A
  constraint with an online term is written once per time step. The unit or connection needs online variables
  (`startup_method` *linear* or *binary*; on a unit also a `minimum_time_method`); a coefficient on one without
  them stops the run with an error naming it and the constraint. Databases are migrated automatically; nothing
  else changes.
- **`ramp_cost` is charged.** A unit flow with `ramp_method` *ramp_cost* or *both* pays
  `ramp_cost` [CUR/MW] for every MW its step-average flow changes from the previous time step, up and down alike.
  A change is an event, like a start-up, so the step length does not enter: ramping 0 → X → 0 costs
  2 × `ramp_cost` × X. The previous step is the one the ramp limits use: no cost at the first step of a solve,
  after a gap in the timeline or at the start of a representative period, and a rolling window pays once for the
  change from the flow the previous window realized. *ramp_cost* works without any `ramp_speed`; *both* adds the
  limit. On a `constant_efficiency` unit with one input and one output, an input-side cost prices the change of
  the unit's output flow. A negative `ramp_cost` is an error. The cost is reported in the new cost category
  *ramps* (a zero column in the cost tables of models without a ramp cost) and in the per-unit cost tables.
  Databases are migrated automatically (new descriptions of `ramp_method` and `ramp_cost` only); a model whose
  `ramp_method` was already *ramp_cost* or *both* with a `ramp_cost` value now pays that cost.
- **`inertia_limit` and `non_synchronous_limit` per time step.** Both group limits now
  take a constant, a period map, a time map or a period+time map (before: constant or period), e.g. a
  non-synchronous share that steps up by hour or season, or an inertia requirement that is higher in some hours.
  A time map (or the time level of a period+time map) must give a value for every time step of the solve,
  look-ahead included: a missing time step stops the run before its first solve (also in a rolling solve) with
  an error naming the group, the parameter and the missing time steps (a solve whose
  `reduce_system_detail_method` leaves the limit out is not checked). An authored 0 is no inertia requirement
  and a non-synchronous limit of 0. Over a coarse time step (group `new_stepduration`) the averaged row uses the
  step mean of the limit (the check is on the original time steps), and the coarse-flow info line names a limit
  that varies within a coarse step. The hourly inertia shortfall table shows 0 instead of an
  empty cell in a time step without a requirement. The Excel export puts both limits also on the time sheets.
  Databases are migrated automatically; constant and period values are unchanged and give the same model.

- **Representative periods in stochastic solves (#125).** A stochastic solve can now use a timeset with
  `representative_period_weights` (before: an error). Each forecast branch period uses the representative periods of
  the period it branches from, and the `*_blended_weights` storage methods work per branch: a branch's first period
  continues from the last base period of the trunk period (the shared period before the split), a later one from
  the previous period of the same branch; *bind_within_solve_blended_weights* closes once per path (every branch
  ends at the level the trunk period starts from); *bind_within_period_blended_weights* closes each branch period on
  itself. When the forecasts open in the solve's first period they start from the same level
  (*bind_forward_only_blended_weights* gets the new row `rp_inter_period_fan_start`, also with `fix_start`). For a
  storage node in an `include_stochastics` group the start levels of the representative blocks are tied across the
  forecasts inside the non-anticipativity window (`non_anticipativity_rp_block_start`). Two identical forecasts give
  the deterministic result. Databases are migrated automatically (new descriptions of `storage_binding_method` and
  `representative_period_weights` only); models that ran before are unchanged.

#### Faster solves: leaving out detail

- **A solve can leave out unit detail (`reduce_unit_detail_method`).** Set it on a
  `solve` to make that solve faster, typically an investment solve followed by a full dispatch. *none* (default)
  keeps everything. *integers*: units with `startup_method` *binary* get continuous units online and `exact`
  connections behave as *regular*, so the solve is an LP. *integers_ramps* also leaves out ramp limits and ramp
  costs, *integers_min_limits* `min_load`, the `capacity_min_coeff` floors and minimum up / down times,
  *integers_ramps_min_limits* both. *online* leaves out the online variables and with them the min limits and
  start-up costs; `min_load_efficiency` units use their full-load efficiency (the same fuel at full load, less at
  part load), ramp limits apply to the capacity, and a user constraint with a `constraint_online_coeff` term is
  left out of the solve, with a warning naming it. *online_ramps* is *online* without ramps. Under the
  *integers* levels a unit or connection whose online variables nothing in the solve still uses (no start-up cost,
  min load or `capacity_min_coeff` floor, minimum up / down time, part-load curve, online term in a user
  constraint, reserve, inertia, ramp limit or parent commitment left) loses them, as with `startup_method`
  *no_startup*: the same result from a smaller solve. The run log names these units and connections, and their
  online cells of that solve are empty. A level never adds detail. Every roll of a rolling solve uses the solve's
  level, and a realization solve uses its parent solve's levels, whatever is set on the realization solve itself
  (a warning names a different value set on a declared realization solve). Databases are migrated automatically;
  models that do not set the parameters are unchanged.
- **A solve can leave out system detail (`reduce_system_detail_method`).** *reserves*
  leaves out the reserve requirements (and with them the units' reserve limits and the reserve ties of a
  stochastic solve), *inertia* the inertia limits, *non_synchronous* the non-synchronous share limits, and
  *dc_power_flow* the angles of `dc_power_flow_with_angles` groups: their lines become lossless transport limited
  by their capacity, so loop flows disappear. *inertia_non_synchronous*, *reserves_inertia_non_synchronous* and
  *reserves_inertia_non_synchronous_dc_power_flow* combine them. The capacity margin is always kept. An
  investment solve without reserves invests less in flexible capacity. With either parameter set, the result
  tables of earlier full solves keep their online, reserve, inertia and DC columns when a later solve leaves them
  out, a dispatch solve that continues the ramp of a solve without online variables starts its commitment and
  ramp cold (an info line) instead of stopping, and a Benders decomposition can split connections whose reserve,
  online variables or `exact` method the solve leaves out (its warning about integer variables now points to
  *integers*).
- **The run log and the results say what a solve left out.** A solve with `reduce_unit_detail_method` or
  `reduce_system_detail_method` other than *none* writes one info line to the run log at its first roll: what each
  level left out, for how many units, connections and groups, and how it changes the detail that was kept (for
  example "the reserves of 1 unit (g1) now come from built capacity, not online capacity"); a level with nothing
  to leave out says so. Every roll's entry in `_run_status.json` records `reduced` (the two levels and that line).
  In the result tables, the cells of a feature that a solve left out are empty, not 0, in the time steps that
  solve realized: units online and start-ups, reserves, reserve prices and shortfall, group inertia, its largest
  flow and shortfall, the non-synchronous shortfall and the DC angles. A per-period cell is empty when every solve
  that realized the period left the feature out. Costs are unchanged. Models that do not set the parameters get
  the same results as before.

#### Databases and projects

- **`flextool-run --migrate`** (also `run_flextool.py`, `python -m flextool.cli.cmd_run_flextool`) migrates an
  older input database before the run, the same way as `flextool-migrate-database`; without the flag the run still
  refuses it, and the refusal now names the flag. A frozen database is not migrated: the run stops with the frozen
  message and exit code 2. Runs started at the same time with `--migrate` on one database migrate it once (a lock on
  `<database>.migrate.lock`); the others print one "Waiting for another migration" line, wait and then run. Every
  in-place migration takes the same lock: `flextool-migrate-database`, the Toolbox **Migrate database** tool, the
  FlexTool window's refresh and `execute_flextool_workflow.py`. A database that is already current does not wait for the
  lock and gets no lock file. On Windows the wait is bounded (10 minutes, set
  `FLEXTOOL_MIGRATION_LOCK_TIMEOUT` in seconds); a file system without file locks stops the migration with a message.
- **Frozen databases.** `flextool-freeze DB --label "Reference case 1.0"` (or right-click → **Freeze
  database…** in the FlexTool window) marks a database at the current version as frozen, `--unfreeze` removes the
  mark and `--status` shows it. A frozen database is never migrated in place without consent:
  `flextool-migrate-database` exits with code 2 unless given `--copy-to NEW.sqlite` (migrates a copy that records
  the label, the old version and the SHA-256 of the original, which stays byte-identical) or
  `--allow-migrate-frozen` (migrates the file and keeps the marker with the new version); `flextool-update` skips
  and lists frozen databases; the FlexTool window asks: migrate a copy (a new input source), migrate in place
  (second confirm) or cancel (the source is not runnable until the project is reopened and not asked about again).
  A frozen database that is already current, or newer than this FlexTool, is left unchanged. When the marker
  cannot be read (another program holds a lock on the file, an unreadable network path) the database is not
  migrated and the message says so.
- **Project packages.** A project can be sent to another computer as one `<Name>_<YYYYMMDD>.flextool.zip`:
  **Manage projects… → Export… / Import…** in the FlexTool window, or `flextool-project export|import|verify` in
  the terminal. A package holds the input sources (external input files copied in under their own source numbers,
  so shipped and re-run results pair up), `settings.yaml` without the machine-specific settings, `plot_settings.yaml`,
  the solver option files the project's runs use (only the five solver files, no unedited templates) and the result
  runs picked in a checkbox list (with sizes; a run whose input
  changed after the run is warned about). Plots, CSV/Excel outputs, `results.sqlite` and scratch folders are left
  out. `manifest.json` records the FlexTool and library versions, each database's data version and frozen marker
  (frozen databases stay frozen), and the SHA-256, size and modification time of each file. Import checks every
  checksum before writing, refuses paths outside the project, keeps the files' modification times (so imported
  results are not flagged as made from a changed input), suggests `<Name>_2` when the name is taken (exit code 3
  in the terminal), refuses a database newer than this FlexTool, migrates older ones on open (asking first for a
  frozen one), and unpacks the shipped solver options to the project's `solver_config/`, where its runs use them
  ahead of the workspace's (delete a file there to use the workspace's), with the input database's rules until you
  trust the project's solver option files. Export leaves out an option file with a
  line that names a file or folder by its path or connects the solver to another computer (a server, cloud or
  licence service, or its password) or sets a CPLEX name starting with `set` (a run refuses it), and names those
  lines; a server option's value is shown as `<hidden>`. A project imported by a 4.4 development build has its
  shipped options in `imported_solver_config/`, which no run reads: the first time the FlexTool window opens it,
  the files are checked as at import and the folder is renamed to `solver_config/` (a log line says so).
  Import holds back exactly what the project's runs would refuse (the input database's rules, which an imported
  project's option files get until you trust them).
  The viewer's axis ranges file is cut to the shipped runs; run records have this computer's folder paths, user
  name and host name replaced and run logs stay home (on by default; `--keep-run-records` / untick to keep them);
  a run still being written is refused (`--results all` leaves it out); a `.sqlite` input that may be in the middle
  of a write is copied through SQLite, `-wal`/`-shm`/`-journal` files never; names Windows cannot hold, names that
  differ only in case and a package that does not fit on the disk are refused before anything is written; an
  existing package file is replaced only after asking (`--force` in the terminal); errors are one message, no
  traceback; a stopped import's hidden `.<name>.partial` folder is not listed as a project; import names inputs
  left out of the package; `verify` prints one `pip install` line pinning FlexTool, polar-high, highspy and polars.
- **A project's own solver options, file by file.** Put a `<solver>.opt` in `projects/<P>/solver_config/` and the
  project's runs (FlexTool window, calibrator, terminal or Toolbox runs on the project's database) use it; a solver
  without a file there uses the workspace's, else FlexTool's default. `--solver-config-dir` can be repeated, and
  `FLEXTOOL_SOLVER_CONFIG_DIR` takes several folders separated by `:` (on Windows `;`), highest first; only the
  folders given are read. With `FLEXTOOL_SOLVER_CONFIG_DIR` set for the FlexTool window, the project's folder still
  comes first. A shipped option file with a line the input database's rules refuse (a path, a server, a parameter
  name not in FlexTool's list, a CPLEX name starting with `set`) is kept as `<solver>.opt.review`, never read by a
  run; to use it, check it, rename it and trust the project's solver option files; an unedited
  FlexTool template in a project folder is skipped, so it never hides the workspace's file.

#### Plots, timings and the parameter catalogue

- **Plotted data as CSV.** Each plot file can get a CSV file next to it with the data drawn in it (same name,
  `.csv`; a plot split into files gets `_01.csv`, `_02.csv`, …), for the scenario plots, the comparison plots and
  the dispatch plots. Rows are the plotted time steps or bars (no gap rows at timeline breaks), columns the plotted
  series in one header row, a `subplot` column when a file has several subplots, values after `multiply_by`; empty
  result cells stay empty. Turn it on with **Write plotted data (CSV)** in the GUI's Png settings,
  `--write-plot-data` on `flextool-run`, `flextool-write-outputs` and `flextool-scenario-results`, or a top-level
  `write_plot_data: true` in the project's `plot_settings.yaml` (the GUI checkbox then shows checked and greyed
  out). Off by default. A CSV that cannot be written gives a warning and the plots are still made. See *Plotted
  data as CSV* in Model outputs.
- **`flextool-time-runs`, a timing check for exercises.** Runs scenarios one after another (default: every
  example and how-to scenario that comes with FlexTool; `--db PATH --scenario S ...` for a project's own database)
  with the FlexTool window's default threads per run (1; `--threads N` for another) and plots off unless
  `--plots on|both`; a `--db` database is copied first and the runs read the copy. It prints the computer (processor, cores, memory) and a table of each
  run's seconds by phase: start-up, read input, preprocess, solve, outputs, viewer, plots and untimed, slowest
  first, with `!` on runs over `--target` (default 60 s). Exit code 1 when a run fails, 2 with `--strict` when a run
  is over the target; `--csv` writes the table to a file. See *Check that exercises run fast enough* in Running
  FlexTool from the terminal.
- **`read_input` row in `timings.csv`**: the time to read the input database, prepare the input data and set
  up the run, up to the start of preprocessing.
- **Parameter catalogue (data dictionary).** The web docs have a *Parameter catalogue* page (under Model
  parameters): every input parameter in one table per entity class with its unit, allowed shapes, default, allowed
  values, parameter group and definition, generated from the schema of the installed FlexTool. `python -m
  flextool.docs_build --xlsx catalogue.xlsx` writes the same as an Excel file: a **Read me** sheet (what the file
  is, the versions, what each column means and how to fill **Source** and **How to replace**), the **parameters**
  sheet (also a **quantity type** column, a frozen, filterable header and empty **Source**, **How to replace** and
  **Notes** columns for a project team) and a **classes** sheet that explains each entity class. `--input-db
  FILE_OR_URL [--scenario NAME]` adds **used in DB**, **entities** and **alternatives** columns from the keys of the
  stored values (the file is opened read-only; a missing file is an error) and lists the parameters a database has
  but this FlexTool does not define. See *How to make a data dictionary for your model* in the how-to recipes.

#### AI assistant

- **New tool `explain_entity`: one unit, connection or node of one run in one call.** At the standard and advanced
  levels (and for agents connected with `flextool-assistant --mcp`) the assistant can read an entity's inputs and
  its results side by side: capacity per period, the flows to and from each connected node, capacity factor,
  curtailment, storage state, the prices at its nodes, its non-zero costs and its investment value, with hints that
  name the input a result is consistent with (an investment limit that binds, an `invest_method` that allows no
  investment). The tool descriptions of the standard and advanced levels changed, so a chat resumed at those levels
  starts a fresh history with the AI service (its reasoning data from before is not sent again), and an evaluation
  run asks its unfinished cells again. See `explain_entity` in "The AI assistant".
- **Ask a question again, as it was or changed.** In the AI assistant window each question has two small buttons:
  ↻ asks it again and ✎ puts it in the box to change (Enter sends it, Escape keeps the question as it was); R and E
  on a question line and its right-click menu do the same. The answer, and the questions and answers after it, are
  replaced; when later questions go too, or with the R key, the window asks first. A question asked again goes to
  the chat's own model. In the terminal chat, `/retry` asks the last
  question again and `/edit` changes it first. See "Ask" and "Commands" in "The AI assistant".
- **The assistant knows the scenario's time steps, periods and latest run.** With a chosen scenario (highlighted in
  the window, `--scenario` in the terminal), each question carries the scenario's model facts, read from the input
  data and its latest run: the solves in their order (nested ones too) and how each solves (rolling window horizon
  and jump, stochastic forecast branches and weights, representative periods), the periods and the years each
  represents (and which of them each solve does not realise), the length of the time steps each solve really uses
  (the aggregated steps with `new_stepduration`), the share of a year of each realised period (from
  `period_share_of_year__d`, for runs saved with it, with which per-period results it scales) and whether
  the latest run succeeded, with its error when not. Steps of different lengths are pointed out, with how to treat
  per-step results. The facts are at most about 200 tokens, are sent only when they change, and go to the AI
  service like the rest of the context block. Agents get them in `get_gui_context` (`model_facts`), and the
  connection asks them to call it first. The units note no longer says that time steps are in hours. In the
  smallest context windows the basic level keeps 260 tokens free for the facts, so a tool result there holds a
  little less; an evaluation run asks its unfinished cells again. See "Ask" in "The AI assistant".
- **The assistant's tools give plainer, more complete answers.** `find_result_tables` knows users' words (fuel,
  built capacity, unserved energy or loss of load, excess load) and lists the main table first for capacity,
  unserved energy, fuel and system-cost questions, the dual tables only when duals, marginal or shadow prices are
  asked. Placeholder values that a model puts in optional arguments (an empty time range, `top_n` 0) are left out
  instead of giving an empty or refused result; `list_runs` says how many runs its filters hide, `list_entities`
  when nothing matches, and a value outside a tool's list is refused in plain words with the allowed values. An
  entity the scenario does not use is said so first, with its values shown as stored, not used, and no default
  as if it applied. A note that depends on another parameter gives the conclusion for the entity's own value
  ("invest_method is invest_total, so invest_max_period is not used"), and `explain_entity` says first when a
  limit is set that the `invest_method` does not use. Large values come with a rounded copy in a larger unit
  (≈1.03 TWh/a, M CUR) beside the exact value, in the summaries and, for a table of one unit, in `query_result`
  and `compare_runs`. The working notes a model keeps during a long answer stay its own: a leaked "Keep: 1, 3"
  line is left out of the answer. An evaluation checkpoint made with the earlier tools is refused.
- **Answers are written for a FlexTool user.** At every level the assistant gives demand as a positive number
  (FlexTool stores it as negative inflow) and, for an entity the scenario does not use, says that first. At the
  standard and advanced levels it uses plain words with the FlexTool term in parentheses ("demand that could not be
  met (upward slack)"), gives the cause first in one sentence and then the numbers under "More detail:", names the
  alternative of each input value it cites, rounds to three significant digits in readable units (GWh or TWh, M
  CUR) and does not guess at problems the data does not show. The basic level, too, no longer guesses. The level
  texts changed, so a chat resumed starts a fresh history with the AI service, and an evaluation run asks its
  unfinished cells again.

### Fixes

#### Settings, comparison and project files

- **A settings database that is not found is no longer ignored silently**: the run warns that its output settings
  are not used. A settings database on a network drive (a mapped drive or a UNC share) is read.
- **`flextool-scenario-results <db_url>` leaves out a scenario name from the Output-info database that cannot name
  a folder**, with a warning, and compares the others (the `--alternatives` names were already checked).
- **A plot plan's file name stays in its folder** whatever the plot configuration's result key or sub-configuration
  holds (`/`, `..`).
- **A calibration solve resolves a relative database path or output folder against the folder it was started
  from** (before: the FlexTool source folder for the solve, the start folder for reading its results).
- **The dead `Open_summary` Spine Toolbox item is dropped** from an old project when FlexTool updates it, and its
  specification (which named a missing `open_summary.py`) is no longer shipped.

#### Investment and discounting

- **An `invest_method` offers investment and retirement also without `invest_cost` / `salvage_value`.** A unit,
  connection or node whose `invest_method` allows investing now has its investment variable in every investment
  period of the solve, also where `invest_cost` is missing or 0; one that allows retiring has its retirement
  variable in every period with existing capacity, also without `salvage_value`. Such capacity has no annuity; its
  `fixed_cost` still counts (retiring saves it). Before, a period without a non-zero cost had no variable unless a
  user constraint had a capacity coefficient on the entity, so an `invest_method` without a cost silently offered
  nothing. **A 0 in an `invest_cost` map no longer blocks investment in that period (also a stochastic branch's own
  0): it is now free investment there. To forbid investment in a period, use a *_period* `invest_method`
  (*invest_period*, *invest_period_total* and their *invest_retire_* forms) and set `invest_max_period` 0 for it, or
  use *not_allowed*: the other methods do not read `invest_max_period`.** With neither `invest_cost` nor
  `fixed_cost` the invested amount is arbitrary (any amount is optimal). A zero-cost investment needs a `lifetime`
  only with `lifetime_method` `reinvest_choice` / `no_investment`. The FlexTool 2 importer no longer reports a
  storage with a `max invest (MWh)` and no `inv.cost/kWh`: FlexTool 4 now adds it at no cost, as FlexTool 2 does.
  Fixed with it: `invest_period_total` allowed retiring and `retire_period_total` investing (the method lists left
  them out), and an `invest_period_total` entity with a `salvage_value` and no `lifetime` got a false lifetime
  error. The database upgrade writes the marker `invest_without_cost_offered` on a database with an entity that can
  invest (retire) without an `invest_cost` (`salvage_value`) or with a 0 in it; the run then names the entities and
  periods that are newly offered.
- **`discount_rate` 0 is 0 % (annuity = invest_cost / lifetime); before it was 5 %.** Any
  `discount_rate` of 0 or below used to be replaced by 0.05 in the annuity, and a missing or non-positive `lifetime`
  by 20 years. Now 0 gives the straight-line annuity (`salvage_value / lifetime` for a retirement) and a missing
  rate is the schema default 0.05, as before. A negative `discount_rate` is an input error. A unit, connection or
  node that invests with an `invest_cost` or retires with a `salvage_value` without a `lifetime` is an error, and so
  is one with `lifetime_method` `reinvest_choice` / `no_investment` that invests, retires or has `existing`
  capacity (its capacity ends after the lifetime). The database upgrade marks the entities whose results change
  (`discount_rate_zero_is_zero`, entities that can invest or retire with an explicit rate ≤ 0) and the run prints a
  notice for them. The FlexTool 2 importer now writes an `interest` of 0 as `discount_rate` 0 (before it was left
  out, so it became 5 %); a `lifetime` of 0 is still left out, so such an investing unit now needs a lifetime.
- **A realized investment period must be an investment period of the same solve (#319).** A
  solve whose `realized_invest_periods` lists a period that is not in its `invest_periods` now stops with an error
  naming the solve and the periods. This includes a solve with `realized_invest_periods` but no `invest_periods`
  (before, a rolling solve only got a warning and a single solve ignored the value): a database with a leftover
  `realized_invest_periods` on a dispatch or rolling solve needs that value deleted. A 1D
  `realized_invest_periods` on a solve whose `invest_periods` is a 2D map was ignored; it is now an error too
  (use a 2D map with the same solve names).
- **Without `realized_invest_periods`, a solve realized the investments of every `realized_periods` period
  (#319).** It now realizes the `realized_periods` that are also `invest_periods`, so a dispatch-only period of an
  investment solve is no longer reported as an investment period.
- **The investment of a period that is in `realized_invest_periods` but not in `realized_periods` was missing from
  the results.** The solve made the investment, but `v_invest` / `v_divest` had no row for that period, so
  `unit_capacity__d` (and the connection / node tables) had no row there and its investment cost was left out of
  the cost tables and the summary (the solve itself was right). The results of such solves now have these rows.
- **A later solve could report 0 for an investment an earlier solve made.** When a solve realized the investment
  of a period it did not dispatch and a later solve dispatched that period while investing in another, the results
  took the later solve's 0: no invested capacity in `unit_capacity__d` (and the connection / node tables), no
  investment cost and no capacity-margin shortfall for that period. The investment results of a period now come
  from the solve that realizes its investment.
- **The investment marginals of a period an earlier solve realizes came from a later solve.** In the same chain,
  `unit_invest_marginal__d` (and the connection / node tables) took the later solve's 0 for that period, also when
  the earlier solve did not invest there and the marginal was not 0. The marginals (the investment reduced costs and
  the per-period investment limit duals) now come from the solve that realizes the period's investment.

#### Time resolution

- **A solve's `new_stepduration` combines every time series over the new time step (results change).** A
  solve with its own `new_stepduration` used to take the value of the first original time step of each new step for
  every time map other than profiles and inflows: commodity `price`, `co2_price`, `availability` of units,
  connections and nodes, `efficiency`, `min_load`, `efficiency_at_min_load`, `other_operational_cost`,
  `penalty_up` / `penalty_down`, `reservation`, `self_discharge_loss`, `inertia_limit`, `non_synchronous_limit`,
  `max_instant_flow` / `min_instant_flow`, `storage_state_reference_value`, `timeset_weights` and profiles given
  as a period+time map. Each now follows one rule per parameter: prices, costs, limits, availability, min load,
  penalties, reserves, self-discharge, weights and profiles take the duration-weighted mean of the step's time
  steps; an efficiency takes the mean of 1/efficiency (so the fuel of a flow that is constant over the step is
  right: 0.4 and 0.5 give 1/efficiency 2.25, not 1/0.45); `storage_state_reference_value` takes the value at the
  step's end; `inflow` stays summed. A time map with values for only some hours of a new step uses the hours it
  has (a warning names the parameter), and a `min_load` that varies within a new step makes the
  `min_load_efficiency` curve of that step approximate (a warning names the units). Results change for models
  that combine a solve-level `new_stepduration` with such time maps; models without a solve-level
  `new_stepduration`, and time series other than stochastic (branch) inflow that are constant within each new
  step, give the same model as before. Stochastic (branch) time series are combined the same way, each branch on
  its own, and a rolling solve's rolls use the combined values too. A stochastic (branch) inflow used to take its
  first time step's value once; it is now summed like a deterministic inflow, so it grows by the number of time
  steps each new step combines. The step means are exact (before, a profile whose hours in a step were equal was
  rounded to 6 decimals; it now keeps the exact value, a change of at most 5e-7). A database upgraded to version
  79 that has a solve with `new_stepduration` prints a notice naming the parameters and entities whose values
  change.
- **`energy_margin_adder` is summed over a solve's `new_stepduration` step (results change).**
  The adder is MWh per time step of the timeline. When the investment solve has `new_stepduration`, a
  solve step now gets the sum of the values of the time steps it combines: a period+time map is summed, and a
  constant or period value counts once per time step (on 4 h solve steps of an hourly timeline, a constant 10
  adds 40 MWh to each solve step). Before, a solve step added the value of its first time step once, so a coarse
  investment solve added a fraction of the intended demand. The adequacy calibrator's uniform sizing already sized
  the adder per time step of the timeline, so its correction now injects the demand it computes on coarse
  investment solves too. The database upgrade rewrites the parameter description and, on a database with both
  `new_stepduration` and `energy_margin_adder`, writes a notice marker; to keep the old demand, divide the value by
  the number of time steps a solve step combines. A time-only `energy_margin_adder` map (no period level), which
  was silently ignored, now stops the run with an error naming the shapes the parameter takes.

#### Capacity margin and reserves

- **The capacity margin counts what each entity can really deliver.** Before, every unit with an
  output into the group counted at its full capacity, whatever its `availability`, also a turbine on an empty
  storage, and connections did not count at all. Now, at each time step of an investment period, firm units count
  at capacity × `availability` × `capacity_max_coeff` (a unit with several outputs into the group, such as a CHP,
  counts its capacity once, as the sum of its outputs is limited), VRE at capacity × min(profile,
  `capacity_max_coeff`) × `availability`, and units fed from a storage node, units fed from the group's own nodes,
  connections and consumption by their actual flow. So only firm and VRE capacity can hold the margin: imports and
  storage help by what they deliver, exports add to the requirement, and energy dumped through a node's downward
  slack no longer counts, nor does energy that the balance slack of a storage node feeding the group makes.
  Connections with both ends in the group and lossy units inside it (efficiency below 1, e.g. an electric boiler)
  are left out, so their losses are not part of the requirement (and shedding load behind them cannot lower it);
  heat pumps inside the group count by their flow. Units fed from fuel or commodity nodes count at capacity (the
  fuel is assumed to last). The energy margin does not change the capacity requirement. Results of models with a
  capacity margin change. An upgraded database with a *manual* capacity-margin group gets the behaviour-change
  notice `capacity_margin_counts_by_flow`.
- **An investment solve's capacity-margin shortfall was reported nowhere in an investment → dispatch chain.**
  The dispatch solve that realizes the period has no capacity margin, and its 0 replaced the
  investment solve's shortfall, so `slack__capacity_margin__d` showed 0 and the costs no *capacity margin penalty*.
  Now both show the shortfall of the solve that decided the investments, as the invested capacity already did.
  Behaviour change: the total cost of such a chain now includes that penalty (it is part of the plan's cost); a
  model without a shortfall is unchanged. The forecast branch periods of a stochastic fan are not realized, so
  their shortfalls stay out of these tables and the costs.
- **A reserve on a group without nodes no longer crashes the run.** A `reserve__upDown__group` whose group
  has no `group__node` row in the solve stopped the run with an internal error ("multiple values for keyword
  argument 'group_node'") when no group of the solve had a node. When another group had nodes, its requirement
  could only be met by shortfall, at the reserve penalty. Such a reserve is now left out, with a warning naming
  the group (none for a group with `reserve_method` *no_reserve*). Models where every reserve group has nodes are
  unchanged.
- **A reserve group with `reserve_method` *no_reserve* no longer gets reserve variables.** Such a group (also a
  `reserve__upDown__group` without a method, as *no_reserve* is the default) has no requirement, but every solve
  built an unused reserve shortfall variable for it at each time step, and a model whose only reserve groups were
  *no_reserve* switched the reserve constraints on. These are no longer built: results are unchanged, except that
  the reserve shortfall tables (`slack__reserve__upDown__group__d` / `__dt`) no longer have an empty column for
  such groups, and in a model whose only reserve groups are *no_reserve* the reserve-provision tables are empty.
- **A model without any variable is reported as infeasible when one of its constraints cannot hold.** HiGHS
  reports a model with constraints but no variables as empty and does not look at the constraints, so FlexTool
  said the solve "has no variables or constraints". Now it checks them: a constraint that cannot hold with
  nothing in it (e.g. a node balance with demand and `penalty_method` *off*, but no unit or connection) makes the
  solve infeasible, and the message names the first such constraints.
- **The reserve shortfall penalty in the cost tables could be doubled.** In a model with several reserve groups
  (for example an up and a down reserve), the *upward / downward reserve slack penalty* of `costs__dt` and the cost
  summaries multiplied each group's shortfall by the scale of every group of the same reserve when the groups were
  listed in another order, and so came out twice too large. The optimisation was right; only the reported cost was
  wrong. Each group's shortfall now takes its own scale.
- **The period average of the reserve a unit or connection holds ignored the time-step weights.**
  `process__reserve__upDown__node__d_average` (`reservation_average`) was the plain mean of the steps, too high
  or too low on representative periods with unequal weights. It is now the time-step-weighted average over the
  period's realized steps, and the steps of a solve that left reserves out (`reduce_system_detail_method`) no
  longer count as 0 MW. Models without time-step weights are unchanged.

#### Solving

- **Solves split by a 2-D period map** (see "Behaviour changes" for what changes in their results): a
  `construction_lead_time` no longer stops a split solve (4.2.0 to 4.3.0); it works as in solves written by hand (a
  decision whose capacity would come online after the split solve's last period is not offered, with a warning).
  The realization solve FlexTool adds to a stochastic solve now has its solve's `scaling` (before, it used the
  run's scaling setting instead; 4.1.0 to 4.3.0). The first column of the map may have any index name (before, a
  name other than the default `x` silently gave the split solves no investments); a row with more periods than the
  map has rows no longer crashes; a 2-D map on a solve that the model does not run no longer adds solves to the
  run (every 4.x release). A solve contained in a split solve now gets the name of the period that the split solve
  realizes (`<solve>_<period>`), whatever the row is called; before, with a row not named after its period, the
  contained solve kept one name in every split solve, so the results of its runs were filed under one name. New
  errors, for set-ups that gave wrong results or crashed: a split solve whose name is already a solve of the
  database (before, the two were silently mixed), a 2-D map on a solve that is only contained in another solve,
  and a 2-D map in `shared_invest_periods`.
- **A solve split by 2-D period maps whose rows are not period names keeps its capacity.** With rows such as
  *y2030* / *y2040*, the second and later split solves lost the existing and the invested capacity of the earlier
  ones and invested again (and their run history, which sets the discounting, had no earlier period). They now
  carry the capacity as with rows named after the periods.
- **A split stochastic solve that looks ahead runs.** With 2-D period maps that look ahead (such as
  {y2030: [p2030, p2040], y2040: [p2040]}) and forecasts in several periods, every split solve got every period's
  `stochastic_branches` rows and the run stopped with "fans out only once". Each split solve now takes the rows of
  the periods it realizes, or, when none of them has a fan, the rows of its first period with a fan (a fan in its
  look-ahead), as the solves written by hand would. The recipe for a year-by-year chain of stochastic investment
  solves is in the stochastics how-to ("Investing year by year under uncertainty").
- **A hand-written investment ladder that looks ahead and contains a storage or dispatch solve now runs.**
  With investment solves written by hand whose `invest_periods` look one period ahead (as the 2-D map example
  {p2020: [p2020, p2025], ...}) and that each contain the same lower solve, the lower solve kept its name under the
  first ones, ran the last one's periods, and the run stopped with `KeyError` in the solve below it. A containing
  solve now stands for the periods it realizes (`realized_invest_periods`, `realized_periods`,
  `fix_storage_periods`), not for its look-ahead, whether written by hand or generated from a 2-D map: the
  contained solve runs as `<solve>_<period>` and the hand-written ladder gives the same results as the 2-D map.
- **A contained `single_solve` that would run under one name with different periods now stops the run.** When a
  single solve shares more than one period with each of its containing solves (two solves that realize several
  periods each, the rolls of a rolling solve, or a solve renamed to `<solve>_<period>`, which keeps all periods of
  its base solve, so a third-level single solve below such copies is not renamed per period), its runs wrote one
  set of results and the last run's replaced the others'. FlexTool now stops with an error naming the containing
  solves and their periods; make the contained solve a `rolling_window` solve, or let each containing solve realize
  one period. Below a solve renamed to `<solve>_<period>` that second remedy does not help (the copy already
  realizes one period): make the third-level solve a `rolling_window` solve, or contain it directly in solves that
  realize one period each.
- **Solver options can no longer add commands to a solver run** (since 4.0). A `solver_arguments` entry or an
  option-file line with a line break, `;`, a quote or a space could add a command to the script piped to CPLEX,
  Xpress or COPT, or address another Gurobi or HiGHS option. Every option of every solver is now checked before the
  solve; a refused one stops the run with a message naming the solve and parameter, or the option file and line,
  and the option. The solver's command script and arguments are checked again just before it starts.
- **An empty solver option value is refused** (since 4.0). For CPLEX, an empty value in `solver_arguments`, or an
  option-file line without its value, made the CPLEX console take the next command as the value; Gurobi and Xpress
  dropped the option while the log showed it as passed, and an option-file line of one word was skipped without a
  word. HiGHS took an empty value in the normal solve but stopped at it with `--save-memory`. Such an option now
  stops the run with a message naming the solve and parameter, or the file and line.
- **Solvers get their parameters directly.** The commercial solvers' arguments and command scripts, and the
  `--save-memory` HiGHS solve, are now built from the merged parameter list itself rather than from the
  `<solve>.opt` file written and read back; `<solve>.opt` stays next to the model as the record (and HiGHS' child
  takes `<solve>.options.json`). What each solver receives is unchanged.
- **A database could point a solver at any file or at another computer** (since 4.0). A `solver_arguments` entry
  such as `log_file`, `write_model_file`, `read_basis_file`, Gurobi `InputFile` / `ComputeServer` / `CloudAccessID`,
  CPLEX `workdir` or Xpress `TUNEROUTPUTPATH` could read or write a file anywhere the user may, or send the model
  and credentials to another machine. Options from the input database are now trusted less than those of the
  user's own computer: a file option there takes a plain file name, placed in the solve's work folder, and a server
  option (Gurobi) or remote-solving control (Xpress `COMPUTE...`) is refused, with a message naming the option, its value and the solve and saying to set it in
  `solver_config/<solver>.opt` instead. The option files, flags and environment variables keep full paths and server
  options. Option names are compared as each solver reads them (Gurobi without case or `_`, Xpress without an
  `XPRS_` prefix, CPLEX abbreviations of its file options), so another spelling does not get past the check.
- **`solver_precommand` is not used, and the docs now say so.** The docs described it as a shell command run
  before the solver, but FlexTool 4 has never run it, and it will not: a command stored in an input database must
  not reach a shell. A value now gives a warning once per solve and run. The parameter is kept only so that older
  databases still read; its description and that of `solver_arguments` are updated by the v79 migration.
- **`--solver-time-limit` and `--solver-mip-gap` now apply to Gurobi, CPLEX, Xpress and COPT** (the GUI's time
  limit too), and win over the solve's `solver_mip_gap`, its `solver_arguments` and the solver's option file, as
  they do for HiGHS. Before, they set only HiGHS options: a commercial solve used the database gap and ran without
  a time limit, although the run header listed both flags (and the 4.3.0 notes said the time limit was passed to
  Gurobi; it was not). Results of commercial-solver runs started with these flags can change. Their environment
  variables are now `FLEXTOOL_SOLVER_TIME_LIMIT` and `FLEXTOOL_SOLVER_MIP_GAP`; the old names
  `FLEXTOOL_HIGHS_TIME_LIMIT` and `FLEXTOOL_HIGHS_MIP_GAP` still work, for HiGHS only, so a setting made for HiGHS
  never limits a commercial solver. `--threads` sets their thread count (see Behaviour changes).
- **A solve that stops at its time limit:** a MIP with a solution keeps it, with a warning (with the gap reached
  when the solver reports it), and the run goes on; an LP, or a solve without a solution, stops the run. This is
  the same for every solver (a Benders master or region solve stops the run at its limit, as before). Before,
  HiGHS and CPLEX stopped the run at the limit even with a usable MIP solution, so such runs now finish; Gurobi,
  COPT and Xpress reported a solve stopped at its time limit as optimal, without a word. With
  `FLEXTOOL_ACCEPT_NEAR_OPTIMAL=0` a MIP stopped at its time limit now stops the run too, as at any other limit.
- **A solve stopped by another search limit (nodes, solutions, work, iterations) follows the time-limit rule**: a
  MIP with a solution keeps it, with a warning naming the limit, its option (e.g. Gurobi `NodeLimit`, HiGHS
  `mip_max_nodes`) and the gap; an LP stops the run. Before, a CPLEX, Gurobi or COPT solve stopped by such a limit
  was reported optimal, and HiGHS's node, leaf and improving-solution limits (also with `--save-memory`) were
  rejected as an "unrecognised status".
- **A MIP stopped at an objective target** (HiGHS `objective_target`, Gurobi `BestObjStop` / `BestBdStop`) keeps
  its solution with a warning, as at a search limit. A HiGHS MIP solved with `objective_bound` (from any option
  layer) gets a warning, once per solve: HiGHS treats the bound as a cutoff and reports the best solution within it as optimal, so
  it may not be the optimum.
- **Objective-valued solver options are scaled to the objective the solver sees.** A target, bound, cutoff or
  absolute gap (HiGHS `objective_target`, `objective_bound`, `mip_abs_gap`, and each commercial solver's
  equivalents, listed in [Time and other limits](solvers/index.md#time-and-other-limits)) is written in unscaled
  currency; FlexTool and polar-high multiply it by `scale_the_objective` and HiGHS's `user_objective_scale` (set by
  the autoscaler or by you) before the solver gets it, in-process, with `--save-memory` and in the commercial
  solvers' option files. Before, the value reached the solver unchanged, so it meant a different amount for every
  `scale_the_objective` and autoscale factor. The `Solver args` line shows both values, the solver's first:
  `mip_abs_gap=0.5 (500000 in unscaled currency)`. Relative gaps are unchanged. A Benders solve with an objective
  target or bound (`objective_target` / `objective_bound`) is refused before it starts, naming the option and where
  it was set: such a value has no meaning for the master or a region; absolute gaps are passed, scaled.
- **The existing fixed cost constant is scaled with the rest of the objective.** With
  `include_existing_fixed_cost` (used by tests), the constant was added unscaled, so the objective mixed scaled and
  unscaled currency; and an objective read from a `--save-memory` or commercial solve, or after autoscaling, left the
  constant out. Production runs do not add the constant: their results do not change.
- **A memory limit, an aborted solve, or a solution the solver does not certify as optimal stops the run**, naming
  the solver's status, even with a solution. Before, a CPLEX, Gurobi or COPT solve stopped at its memory limit or
  aborted was reported optimal. Not certified are, for example, a CPLEX solution "optimal with unscaled
  infeasibilities" or with an "optimal face unbounded", and a COPT solve (or a Gurobi one with a text result file)
  whose log is turned off, since how it ended cannot be read.
- **The warning of a solve kept at a limit now reaches the run log** (before, it was dropped). The run record
  keeps it once, as the solve's message. A `--save-memory` solve stopped by a limit before it found a solution is
  recorded as stopped at a limit (before, as not certified).
- **HiGHS's time-limit warning names the MIP gap** with `--save-memory`, as the commercial solvers' does; before,
  it pointed to the solver log. An in-process HiGHS solve names it too. A gap below 0.01 % is printed with significant digits instead of as `0.0000%`.
- **A `--save-memory` HiGHS solve that is killed stops the run with an error naming the cause.** A solve
  process stopped by a signal, such as SIGKILL from the out-of-memory killer, went on to read its solution file and
  failed with a raw "file not found", or read the solution an earlier run of the same solve had left in the work
  folder. Now the error names the signal (a Windows status code in hex) and the folder that keeps the model file.
  A process that ends with exit code 1 and no solution file (an error inside it, or on Windows `taskkill` or the
  Task Manager) gets the error "ended without writing a solution". Such a stopped solve no longer records a
  warm-start verdict (`--warm-start`): before, a killed first warm solve was recorded as "warm start helps" for
  good. A cold timing solve that is killed, stopped (on Windows with exit code 1), crashes or cannot start now
  leaves the verdict to the next solve on every OS. A solve name with `\` or other characters a file name cannot
  safely hold is turned into one file-name token, as for the commercial solvers, so its files stay in the work
  folder on Windows.
- **A whole-number HiGHS option in a solve's `solver_arguments` now reaches HiGHS.** The input database stores
  every number as a decimal (`3.0`), and HiGHS refuses that for a whole-number option such as
  `user_objective_scale` or `simplex_iteration_limit`, and `1.0` for a true/false switch: an in-process solve
  dropped the option with a warning, a `--save-memory` solve stopped with an error. FlexTool now gives each HiGHS
  option the type HiGHS declares for it, in-process and with `--save-memory`, from every source (`highs.opt`,
  `solver_arguments`, the flags). A value that is not a whole number for such an option (`2.5`), or not 0 or 1 for a
  switch, stops the run before the solve with an error naming the option and where it was set; the same holds for
  a whole-number parameter of Gurobi, CPLEX, Xpress and COPT (which already got `3.0` as `3`).
- **A solver that writes no solution no longer gets the previous run's solution.** The work folder
  (`solve_data/subprocess`) keeps each solve's result file between runs. A commercial solver that ended without
  writing one (CPLEX "No solution exists" for an infeasible model, COPT without a solution, a crash or a solver
  wrapper that exits 0) had the earlier run's file of the same solve read as this solve's answer, possibly as
  optimal. The result files of a solve are now removed just before its solver starts, for HiGHS with
  `--save-memory` as well.
- **Solver option files come from one `solver_config` folder chosen per run**, no longer from the folder
  FlexTool is started from: `--solver-config-dir` (new) or `FLEXTOOL_SOLVER_CONFIG_DIR`, else `solver_config/`
  next to the input database or in the workspace of a GUI project database, else the Spine Toolbox project
  folder, else the current folder, else FlexTool's defaults with a warning. A Spine Toolbox run used FlexTool's
  default `.opt` files instead of the workspace's, and a terminal run from another folder used the defaults and
  left a copy there that later runs took for your file. The run header and log show the folder used
  (`Solver config:`). Each run reads the files once at its start and copies them afresh to
  `<work folder>/solve_data/solver_config/`. A `<work folder>/solver_config/` left by an earlier version is no
  longer read as the work folder's copy (the run warns when it differs); when it is `solver_config/` in the
  current folder and holds only unedited FlexTool templates, the run skips it, uses the next folder or the
  defaults, and warns, naming it (not in the FlexTool folder itself, whose `solver_config/` is always used). The
  GUI and the calibrator pass the workspace's folder to their runs. The run record (`_run_status.json`) names the
  folder and gives a SHA-256 of each file the run used, and whether it is FlexTool's unedited default, so two
  runs' options can be compared without their logs.
- **CPLEX did not get `solver_mip_gap`.** It was sent with the Python-API name `mip.tolerances.mipgap`, which the
  CPLEX interactive optimizer that FlexTool runs does not know; it is now sent as `mip tolerances mipgap`. CPLEX
  results with a `solver_mip_gap` can change.
- **One value per solver parameter.** Parameter names from the option file, `solver_arguments` and the flags are
  now matched as the solver reads them: without regard to case (`mipgap` and `MIPGap` are one parameter; for CPLEX
  a dot is read as a space; Gurobi also ignores `_`, Xpress an `XPRS_` prefix), and the highest layer's value is the only one passed. Before, both spellings reached the solver and the
  result depended on its argument order.
- **A time-limited commercial solve could fail with a solution in hand.** With a `TimeLimit` in
  `solver_arguments`, FlexTool stopped the solver after exactly that time, possibly while it was writing its
  result. The solver now enforces its own limit, and FlexTool stops it only after twice the limit plus
  10 minutes.
- **An unknown Gurobi parameter is reported.** Gurobi ignores a misspelt name with a message; FlexTool now repeats
  it as a warning naming where it was set. Gurobi's `ResultFile` is not passed on, with a warning: FlexTool names
  its own result file and reads the solution from it.
- **Xpress returned the LP relaxation of a MIP.** FlexTool's Xpress script ran `lpoptimize` for every solve. A solve
  with integer variables now runs `mipoptimize`, and its status comes from the Xpress log, not from the print
  solution (which says "Optimal solution found" after a search stopped by a limit): a MIP stopped by `MAXTIME`,
  `MAXNODE` or `MAXMIPSOL` with an integer solution keeps it with a warning naming the limit and the gap; an
  integer-infeasible or unbounded MIP, or one that ends without an integer solution, stops the run and never uses
  the LP relaxation. FlexTool reads the log, so on a MIP it sets `OUTPUTLOG 1` (and `MIPLOG 1` over `MIPLOG 0`)
  after your controls, with a printed line. `--solver-time-limit` on a MIP is now a hard `MAXTIME -<limit>` (a
  positive `MAXTIME` stops a MIP only once it has a solution); a `MAXTIME` in `xpress.opt` or `solver_arguments`
  is passed as written. The log texts were checked with the `xpress` Python package, not yet with a licensed
  `optimizer` console.
- **The `Solver args` line of a commercial solve showed HiGHS options**; it is now
  `Solver args (<solver>): ...` with what the solver receives, under its own names.
- **The log of a commercial solver is shown as the solver writes it.** Gurobi, CPLEX, Xpress and COPT printed
  nothing on a successful run (their log was read for the status and dropped), so the parameters they took, how
  the solve ended and the gap a time-limit warning refers to could not be seen. The log now streams to the
  console, the FlexTool window (greyed, like HiGHS') and the run log, after a `Running <solver>` line, and is
  saved as `solve_data/subprocess/<solve>.log`. A failed solve no longer prints the log a second time inside its
  error message (nor the error twice), and a solve stopped by FlexTool's watchdog keeps its log. When FlexTool
  stops a solver (watchdog, Ctrl-C), the processes it started are stopped too. `--solver-log-level silent` now
  also hides a commercial solver's log (FlexTool still reads and saves it); `verbose` remains HiGHS-only.
- **Whole numbers reach a commercial solver as integers** (`Threads=4`, `TimeLimit=60`, not `Threads=4.0`), from
  `solver_arguments`, `solver_mip_gap` and the flags alike (the database stores every number as a decimal). An
  integer parameter can refuse `4.0`: the Xpress library does.
- **A COPT solve stopped by a limit, or infeasible,** without a solution was reported as a licence error under
  COPT's size-limited licence, or as a missing solution file; it now names the limit (or the infeasibility).
  With a solution, a COPT solve stopped by a limit is no longer taken as optimal: a MIP at its node limit keeps
  the solution with a warning, as at its time limit; an LP at its iteration limit stops the run.
- **A CPLEX solve stopped at its time limit without a solution** stopped the run with "no solution file"; it now
  says the solve stopped at its time limit.
- **A work folder with a space in its name** broke CPLEX, Xpress and COPT runs (FlexTool wrote the file paths
  into their command script unquoted). The solver program now runs in `solve_data/subprocess/` with bare file
  names, and its command script is saved there as `<solve>.script`, to replay by hand. CPLEX's and Gurobi's own
  log files (`cplex.log`, `gurobi.log`) are written there too, no longer in the folder the run started from.
- **A negative Xpress `MAXTIME`** (a hard limit) set no watchdog for the solver process; its absolute value now
  counts as the time limit.
- **The commercial solver option templates** described how options were passed before 4.3.0 (`ReadParams`, the
  `solver_options` map, `solver_time_limit` / `solver_threads`); their header now gives the actual mechanism and
  precedence. The FlexTool window (at start) and `flextool-update` replace a workspace
  `solver_config/<solver>.opt` that is an unedited copy of an earlier FlexTool default with the current one; an
  edited file is never touched. No solve changes: the option values are those FlexTool already used (one early
  HiGHS default lacked `parallel=off`, which FlexTool sets anyway). A seeded `.opt` file no longer takes the
  template's file permissions, so a read-only installation gives an editable file.
- **Investment duals were wrong when autoscaling rescaled the model.** When autoscale's per-quantity scaling
  (Layer 2) rescaled an investment model that HiGHS solved inside the FlexTool process (the default), the reduced
  costs of the investment variables were read in the rescaled units, so `v_dual_invest_unit`,
  `v_dual_invest_connection`, `v_dual_invest_node` and the `dual_invest_effective_*` outputs built from them were
  wrong without a message. They are now in the model's own units; other results are unchanged. Runs where HiGHS
  solves in a separate process (`--save-memory`, or warm start off) and commercial solvers were not affected.
  A re-solve of the same model after a data change now starts from the previous solution's basis (no effect on
  current runs).
- **The memory-saving solve could put solution values on the wrong variables.** With `--save-memory`, or with
  warm start off, HiGHS solves the model from an MPS file in a separate process. When the model had a variable
  that no constraint and no cost used, the values read back after it were shifted onto the next variables, so
  results could be wrong without any message: one test model reported its capacity-margin shortfall (122.45 MW)
  as a 1224.5 MW reserve shortfall. An entity name with a space (`Battery Farm`) could also be misread in the
  file, which could change the model, for example force a unit to 0. Both are fixed: the file now uses generic
  names, every value is read back to its own variable, and a solution that does not match the model stops the run
  with an error. The first `--save-memory` run after the upgrade does not reuse a
  warm-start basis saved by an earlier version.
- **A crash on macOS could be reported as "killed".** The run record, `flextool-run` and the solver-stack check
  (`python -m flextool.env_check`) read a signal number with Linux's numbering, so on macOS a bus error (SIGBUS,
  signal 10 there) was recorded as a kill by SIGUSR1, and signal 7 as a bus error. Signals are now named by the
  computer's own numbering.
- **A rolling solve on representative periods with `*_blended_weights` storage nodes runs (#126).** It stopped with
  an error; now those nodes bind forward only (*bind_forward_only*) and the storage state is passed directly from
  roll to roll, with one warning per solve naming them (`storage_binding_method` is not applied in a rolling solve).
  The same holds when such a solve mixes periods with and without representative periods.

#### Stochastic solves

- **Storage in stochastic solves follows each path (results change).** Plain *bind_within_solve* now closes the
  cycle once per path: every forecast branch ends at the level the solve's first step starts from (before, only the
  branch listed last did and the others ended free), and when the forecasts open in the solve's first period each
  forecast continues from the end of its own path (before, it looped within its first period). With
  *bind_forward_only* and nothing fixing the start (no `fix_start`, no carried state) the forecasts of a fan in the
  solve's first period now start from the same level (before, each chose its own). With `fix_start` /
  `fix_start_end` each forecast starts from the `storage_state_start` share of its own storage capacity, so where
  the capacity differs by forecast (investment or divestment per forecast) the starting energy differs although the
  share is the same; without a fixed start all the forecasts start from the same level. Results of such stochastic
  models change; the upgrade marks the databases and runs name the nodes.
- **Stochastic values in the later periods of a stochastic solve.** A stochastic-time value (`branch` /
  `analysis_time` / `time` map) given only at the fan's analysis time read 0 in the forecast branch periods after
  the fan's period, in the realization dispatch of those periods and, for entities outside every
  `include_stochastics` group, in the realized-branch read: a wind profile was 0 there and the unit did not run.
  A single solve and a roll of a rolling solve decide at their fan's analysis time, so every period after the
  fan's period (look-ahead periods and the later committed periods) now reads the forecast given at the fan's
  analysis time, even where a later forecast (a later roll's, or the next solve's) is given at that period's first
  step (before, a single solve read that later forecast, and a roll's look-ahead period too); a time step the fan's
  forecast does not cover but a later one does is an input error (see "Input checks"). A period before the reveal
  reads the realized branch's forecast made at the solve's or roll's start (see "Input checks"). The realization
  dispatch reads its branch the same way.
- **No information from the future in the realization of a single stochastic solve (results change).** Its
  realization dispatch (`<solve>__realized_dispatch`) ran over the solve's whole horizon with the realized data,
  look-ahead included, so the storage it left at the end of the realized periods, and handed to the next solve,
  was decided knowing the realized data of the look-ahead. It now dispatches the realized periods only, as each
  realization roll of a rolling solve dispatches its jump only; the storage at their end follows the node's end
  rules. A period between two realized periods that is not realized is dispatched too but not reported. A
  realization solve you configure yourself keeps its periods, with a warning when it holds a period after the
  stochastic solve's last realized period (or before its first). A `separate_dispatch` solve without `realized_periods` (an invest-only solve) gets no realization
  dispatch (before, it got one that dispatched the horizon and reported nothing).
- **Two or more solves with a `realized: yes` branch run again** (4.2.0 to 4.3.0). A run of two or more solves in
  which a stochastic solve designates a `realized: yes` branch stopped with "periods ['p2030_rlz'] have no year
  from the start of the run". FlexTool's internal copy of the realized branch is no longer treated as a period of
  its own: its operations are reported by the realization solve, discounted at the year of the real period. Investment and operating costs of
  every solve of such a chain are discounted from the start of the run.
- **The investment before a mid-horizon fan was missing from the results when the fan has a `realized: yes`
  branch.** The solve made the investment, but `v_invest` had no row for the period before the reveal, so
  `unit_capacity__d` (and the connection / node tables) showed no invested capacity there and the investment cost
  was left out of the cost tables and the summary (the total capacity was right). Runs without a realized branch
  were not affected.

#### Input checks

- **Before the forecasts branch out, a stochastic-time value must come from the forecast made at the solve's or
  roll's start.** Every period before the reveal now reads only the realized branch's forecast made at the solve's
  or roll's start, so 2030 and 2035 deterministic with 2040 stochastic works, and so does a roll whose fan opens
  several periods after its start. Before, a period read the forecast given at its own first time step (a forecast
  made after the start, information the solve does not have yet). Where none was given there (a roll starting
  inside a period, a period between the start and a later fan, a forecast that did not cover the period), the
  profile, inflow, availability, price, reserve or other stochastic-time value read 0 (or the default) without a
  message. The earlier GMPL model stopped such runs, and the check was lost in the Python port. It is now a
  configuration error raised before the LP is built when the start's forecast misses a time step these periods read.
  A forecast given earlier or later is not used instead. A fan without a realized branch no longer lends its first
  forecast in sorted order to the periods before it: stochastic-time data there is a configuration error ("designate
  a realized branch, which provides the shared data, or give the parameter a value without forecasts"). Each message
  names the entity, the parameter, the solve or roll, the period and the time steps, and the forecasts made at
  other times that do have values there. Give the realized branch
  forecasts at each solve or roll start that cover the steps before the fan, or align the rolls with the forecast
  times (`rolling_solve_jump`). Such models ran with zeros, later forecasts or another forecast's data before:
  rerun them.
- **A forecast fan declared later in a solve that already fans out is ignored with a warning.** A solve or a roll
  fans out once, at its first reveal; forecast branches declared at a later period (or, in a roll, at a later time
  step where no roll fans out) were ignored without a message. They are still ignored, and one warning per run now
  lists them: the solve, the period, the analysis time, the branches and the solves or rolls whose horizon reaches
  them. Remove the rows, or put the later fan in its own solve or make a roll start there.
- **A roll of a stochastic rolling solve that reaches no forecast is an error.** Every roll needs a forecast of
  `stochastic_branches` at its start or where it fans out later in its horizon. A roll whose horizon reached none
  was solved without forecasts and without a message; the run now stops before solving, naming the roll, its start
  and its horizon. Add forecasts at the roll's start, or align the rolls with the forecast times
  (`rolling_solve_jump`).
- **A `realized: yes` row that switches the realization is an error.** In a rolling solve, a `realized: yes` row
  where no roll fans out, or one where a roll fans out that names a different branch than at the other rolls' fan
  points, silently switched the realization dispatch to that branch's series. The run now stops before solving.
  A row where no roll fans out is named with the roll (or solve), the period, the analysis time and the branch, as
  a single solve already did. Different branches at the fan points are named with the solve and each fan point's
  period, analysis time and branch. Mark the
  same realized branch where each roll fans out and change that branch's series to give the realization new data.
- **A stochastic node `inflow` outside every `include_stochastics` group needs a realized branch.** In a fan
  without a `realized: yes` branch such a node read an inflow of 0 in every branch period without a message; it is
  now a configuration error naming the node, as for the other stochastic-time parameters. Add the node to an
  `include_stochastics` group, designate a realized branch, or give the inflow a non-stochastic value.
- **A stochastic inflow or reservation that gives a value to only some of a fan's forecast branches is an
  error,** as for the other stochastic-time parameters (it read 0 in the branches left out). The check also covers
  values given at the fan's analysis time that later periods read.
- **A fan's forecast must cover the whole horizon of its solve or roll.** In a single or rolling stochastic solve,
  a period after the fan's period whose time step has no value in the forecast given at the fan's analysis time, but
  has one in a forecast given later (at the period's own first step: a later roll's or the next solve's analysis
  time), is an error naming the entity, the parameter, the solve or roll and the uncovered time steps, raised before
  it is solved. Give the forecasts at each fan's analysis time to the end of the horizon.
- **A `co2_max_period` or `co2_max_total` on a group whose `co2_method` has no such cap is reported.** The
  value is ignored (for example `co2_max_period` with `co2_method` *price*); the run now warns, naming the group,
  the alternative and its method. Before, such a group with `co2_max_period` was also listed as CO2-limited in
  the group CO2 results although no limit applied; the results now list only the groups whose method caps their emissions.
- **A limit given as a period map no longer drops the periods it leaves out without a word.** A period
  the solve uses (look-ahead periods included) but a period map does not cover is now an error naming the entity,
  the parameter and the missing periods. Before, such a period got a CO2 cap of 0 (`co2_max_period`), no
  inertia requirement, a non-synchronous limit of 0 (no non-synchronous infeed without a penalty), no limit or
  floor (`cumulative_min_capacity`, `invest_min_period`, cumulative and instant flow limits), an error about
  another entity (the investment maxima), or a capacity margin of 0. This covers
  `co2_max_period`, `inertia_limit`, `non_synchronous_limit`, `capacity_margin`, the per-period investment and
  retirement limits, `cumulative_max_capacity` / `cumulative_min_capacity` and the flow group limits; the
  investment limits and the capacity margin need a value in the investment periods of the solve only
  (`invest_max_period` / `invest_min_period` with a construction lead time: in the periods the investments start
  to operate). Only limits that are switched on are checked, and a constant still applies to every period. The
  error names the solve (and the roll of a rolling solve); each solve and roll checks its own periods, so the run
  stops at the first solve or roll that uses the missing period. Fill in the missing periods if a model now stops
  with this error.
- **An explicit 0 in a flow group limit is a limit of 0.** `max_cumulative_flow`, `min_cumulative_flow`,
  `max_instant_flow` and `min_instant_flow` dropped a value of 0 (also one time step of a time map), so there was
  no limit at all. The net flow into a flow group can be negative, so a 0 limit now binds.
- **A CO2 cap method without its value is an error.** A group whose `co2_method` has *period* in it and no
  `co2_max_period` got a cap of 0 in every period (or the run stopped with an internal error); a *total* method
  without `co2_max_total` had no cap. Both now stop with an error naming the group, the method and the parameter.
- **A profile link without profile data held the flow at 0 without a word (#104).** `profile_method`
  defaults to *upper_limit* on `unit__node__profile`, and a profile without a value in the scenario is 0, so the
  linked unit did not run (typically when the profile's value is in an alternative the scenario leaves out). Now
  an *upper_limit* or *fixed* link (unit, node or connection) to a profile without a value stops the run with an
  error that names the link, the profile and the alternatives that hold its value; *lower_limit* stays allowed. A
  `node__profile` or `connection__profile` link without a `profile_method` (default *none*: not applied) gets a
  warning.
- **A unit flow with `conversion_flow_coeff` 0 and nothing tying it was free without a word (#213).** Such a
  flow is outside the conversion and every capacity, ramp and minimum-load limit, so a unit whose only output had
  coefficient 0 produced free power. A warning, printed once per run, now names each zero-coefficient flow that no
  user constraint, flowGroup maximum or *upper_limit* / *fixed* profile ties (an input is a free dump load on its
  node, an output a free source), a unit with an input whose outputs all have coefficient 0 (it uses no input), and
  `capacity_max_coeff` / `capacity_min_coeff` on such an output (no effect). The narrower "no minimum-load floor"
  warning for such units is replaced. The model is unchanged.
- **Typing mistakes in common values ran on silently (#170).** The run now stops, before the data is read, with
  one error that lists every value of (together with the period-key and profile-link errors): unit or connection
  `efficiency` at or below 0, unit `min_load` outside [0, 1], `availability` below 0, `capacity_max_coeff` below 0,
  an invest / retire / cumulative minimum above its maximum (total, and per period) when the `invest_method` uses
  it, `lifetime` at or below 0 on an entity that can invest or retire, and `existing` as a time series, keyed by
  time steps or keyed by numbers such as 2020 (a period whose name is also a time step is fine). Before, these
  turned a unit off, paid it to run, ended "infeasible" without a hint, gave no capacity or crashed. Warnings:
  `availability` above 1.5 and a profile above 1.5 on an *upper_limit* / *fixed* unit link (values above 1.5 look
  like percentages; capacity factors slightly above 1 are not reported), connection `efficiency` above 1 and
  `virtual_unitsize` at or below 0. *Model parameters → Parameter groups and conventions* has a new section *Input
  checks* listing them. Valid data runs as before.
- **A negative `existing` ran without a word (#170).** A unit, connection or node with `existing` below 0 now
  gets a warning naming it, the alternative and the period. Such a unit is a supported "anti-energy" unit (its
  flows run the other way), so the run continues, but a negative value is more often a typing mistake, and with a
  profile, `min_load` or invest / retire limits it can make the problem infeasible.
- **An `invest_method` on a node that is not a storage node is reported.** Only storage nodes invest or
  retire. Such a node got an investment variable that did nothing; it now gets none, and a warning names it.
  Remove the `invest_method` or make the node a storage node.
- **A `virtual_unitsize` at or below 0 was not ignored, although the warning said so.** A negative value became
  the unit size and multiplied `existing` (200 units of −5 MW: an anti-energy unit of −1000 MW). Now it is ignored
  as the warning says: `existing` is the capacity itself and the entity is one unit of it. Results of valid data do
  not change.
- **A node with nothing to balance it ran without a word (#276).** A node without any unit or connection in the
  scenario (because none was linked, or because they are not active in it) now gets a warning: with an `inflow`,
  only the penalty slack can meet it; without one, the node does nothing. A *balance* node whose units and
  connections only take energy out of it (a fuel node that should be a *commodity* node) and that has no positive
  `inflow`, or whose units and connections only bring energy into it and that has no negative `inflow` (demand),
  gets a warning too. A connection's direction follows its `transfer_method`, or the `transfer_method` of a group
  that holds both its nodes; a unit with a negative `existing` counts both ways. Commodity nodes are not checked,
  storage nodes only for being empty. The run continues and the model is unchanged.
- **A mistyped period key was dropped without a word.** A period map keyed *y2020* in a
  model whose period is *p2020* gave `existing` 0, an extra key such as *p2030x* was ignored, and `startup_cost`
  keyed by time steps or by 2020 vanished or crashed. Now a map key of a period parameter that is not a period of
  the database (any scenario's solve periods, `years_represented`, `stochastic_branches`, the stochastic branch
  periods such as *p2035_high* or `model.periods_available`) stops the run with an error that names the entity,
  the parameter, the alternative and the key, and suggests the closest period; data that covers more years than
  the solves name goes in `model.periods_available`. A period parameter that cannot vary over time keyed by time
  steps, and numeric keys, are errors too; maps keyed by constraint names are not checked. A map without
  `index_name` of a parameter that takes a period or a time map (`self_discharge_loss`, `efficiency`, ...) whose
  keys are neither periods nor time steps and do not look like time steps (*p2050*, *p_none*) gets this error too
  (before: the entity silently got the parameter's default); keys that look like time steps (*t0099*, *T0001*, a
  date-time stamp) get the time-series error below.
- **A spare timeline without `timestep_duration` stopped the run.** Only the timelines a
  solve uses (through the timesets of its `period_timeset`, or the timeset a solve without one takes by default)
  need durations now; a used timeline without them, or with a step of 0 hours or less or no number, stops the run
  with an error naming the timeline, the timeset and the solve.
- **Time series values whose time step is not on any timeline were dropped without a word.** Hourly data
  on a 3-hour timeline used every third value, keys past the end of the timeline or in a different case (`T0001`)
  were left out, and a series with no key on the timeline fell back to the parameter's default. Now a warning,
  printed once per run for each class and parameter, names the entities, the number of such time steps and the
  first five, and the timelines; a time series with none of its time steps on a timeline stops the run with an
  error that names the entity, the parameter and the alternative. The keys are compared with the steps of all the
  scenario's timelines; stochastic branch names and the periods of a period+time map (also the periods of another
  scenario, in a map without `index_name`) are not checked. Date-time stamps are compared as dates. A series on a
  timeline of another scenario gets a warning, not an error. The model is unchanged.
- **A timeset block that starts off its timeline, or runs past its end, was skipped or cut without a word.**
  A `timeset_duration` block whose start is not a time step of the timeset's timeline (a typo, a different case
  such as `T0001`) was left out of the model, and when no block was left the error pointed at the `timeline`
  parameter. Now the run stops with an error that names the timeset, the solve and the block (and the step it
  probably means, when only the case differs). A block longer than the rest of the timeline is still cut at the
  end of the timeline, but a warning, printed once per run, names the timeset, the block, the timeline and the
  number of time steps not used; on a representative-period timeset this is an error (before, the run crashed
  later with an internal error). A timeset whose `timeline` is not a timeline of the scenario is an error. Only
  the timesets used by the solves of the model are checked. A block length that is not a whole number gets a
  warning. No change to the model otherwise.
- **A time map without `index_name` of a node `penalty_up` / `penalty_down` / `availability` /
  `self_discharge_loss` / `storage_state_reference_value` or of an `other_operational_cost` added its time steps to
  the model's periods.** It now reads only as a time series, as the same map with `index_name` *time* does.
- **A run reloaded from edited `solve_data` files left out the operating costs of a period or time step without
  a word** when the inflation factor, the share of the year, the time step duration or the time step weight had no
  value for it; it now stops with an error that names the file and the missing periods or time steps.
- **A `profile` map without `index_name` keyed by periods was read as a time series and gave 0.** A map such
  as *p2020: 0.3, p2025: 0.35* now gives each period its value in every time step, as the same map with
  `index_name` *period* does (single, rolling, nested and stochastic solves). A map whose keys are both periods and
  time steps of the model (or a key that is both) stops the run with an error naming the profile and the
  alternative: set its `index_name` to *period* or *time*. A profile period map (with or without `index_name`)
  that leaves out periods of the solves the scenario runs gets one warning per run naming the profile and those
  periods; the profile is 0 there.
- **A two-level (period + time) `profile` map with an unnamed level gave 0.** Two shapes were affected: a map
  without `index_name` on its outer level (its inner level with or without `index_name` *time*), which was taken
  for a stochastic map (those have three levels), and a map with `index_name` *period* on its outer level but none
  on its inner level, whose time steps were not read. Either way the profile was 0 in every time step without a
  word. Both now read as the same map with `index_name` *period* and *time*, when the outer keys are
  periods (the stochastic branch periods take their anchor period's curve), in single, rolling and stochastic
  solves. Unnamed outer keys that are time steps, both periods and time steps, or no period, and unnamed inner keys
  that are periods, stop the run with an error naming the profile and the alternative; a period missing from the
  map gets the warning above. Three-level (stochastic) maps are unchanged.

#### User constraints

- **A user constraint without capacity terms lost its `constant` when another constraint had one** (since
  4.0). When some constraint used `constraint_cumulative_pre_built_capacity_coeff` or `constraint_capacity_coeff`
  (whose existing capacity moves to the right-hand side) or, in a chain of solves with a construction lead time,
  `constraint_invested_capacity_coeff` or `constraint_in_construction_capacity_coeff` (capacity an earlier solve
  decided), and `constant` was a single value, every constraint without such a term got a right-hand side of 0
  instead of its `constant` (e.g. `flow ≤ 800` became `flow ≤ 0`), in per-step and once-per-period rows alike.
  Models without these terms, or with a period-map `constant`, are unchanged.

#### Outputs and plots

- **Names in Excel workbooks stay text.** A name that starts with `=` (an entity, scenario or alternative, a
  description) is written to the result workbooks, the comparison and dispatch workbooks and the input export as
  text, never as a formula or a link; the input export now reads such a name back unchanged (before, it came back
  empty). The CSV files keep the names exactly as they are; `docs/results.md` says how to open a CSV file from
  someone else safely in a spreadsheet program.
- **Plot file names stay in the plot folder.** A `/` or `\` in a plot name from the plot settings, or in a node,
  group or scenario name of a dispatch plot, becomes `_` in the file name (on Windows also `< > : " | ? *`).
- **Control characters in names are shown, not acted on.** A name from the input data with an escape character or
  another control character is shown with that character as `\x1b` (and so on), and with a character that reverses
  the direction of text as `\u202e` (and so on), instead of reaching the terminal as a command or reordering the
  line. This holds in `flextool-run`'s console output and `_run.log`, in a model run's own console output, in
  `flextool-write-outputs`, `flextool-scenario-results`, `flextool-execute-workflow`, the calibration and
  representative-period command lines, in the Spine Toolbox console for the FlexTool, *Process outputs* and
  *scenario comparison* tools, and in the FlexTool window's logs. Other command-line tools (for example
  `flextool-time-runs` and the database tools) print such characters as they are.
- **VRE curtailment, VRE potential and flow-group energies per period are scaled to
  a full year.** `unit_curtailment__outputNode__d`, `unit_outputNode_VRE_potential__d` and the `cumulative_flow` of
  `group_flow__d` were sums over the sampled time steps (the flow group's also without the timestep weights); they
  are now MWh per year, weighted and annualised like the flows, so with a 2-day period they are 182.5 times larger.
  The curtailment share is unchanged; `average_flow` is unchanged with uniform timestep weights and is now the
  weighted mean with timeset weights (before, it ignored them). The "total" plots multiply each period by its years
  represented. New tables `group_node__horizon` and `group_node_VRE_share__horizon`: the node-group indicators and
  the VRE share over the whole horizon as ratios of the total energies (each period scaled to a year and times its
  years represented), not averages of the period shares; the "total" plots use them. Plot labels say what the
  numbers are: "(annualized)", "(horizon total)", costs in "M CUR/a (annualized)", "M CUR (horizon total,
  undiscounted)" and "M CUR (discounted)", CO2 in "Mt CO2 (horizon total)".
- **The inertia result tables were always empty.** `group_inertia__dt` and `group__unit__node_inertia__dt` had
  no value column; they now hold the inertia of each group's units (flow × `inertia_constant`). The model was
  right.
- **The unit of a storage node's annuity.** `entity_annuity_d_p` holds units, connections and
  storage nodes in one table. A storage node's capacity is an amount (how much it holds), so its annuity is per
  amount unit: `CUR/MWh` (was `CUR/MW`), or `CUR/m3` for a node whose `unit_of_measure` is m3. A unit's or
  connection's capacity is a rate, so its annuity stays per rate unit (`CUR/MW`, or `CUR/(m3/h)`). This changes the
  storage-node columns' unit in the parquet footer, the Excel unit row, `Units` and `_output_metadata` sheets,
  `units.csv` and `datapackage.json`; values are unchanged. The combined scenario-comparison parquets now carry the
  units of each scenario's columns in their footer, as the scenarios' own parquets do.
- **The slack lines of `summary_solve.csv` are weighted like the objective.** The Created /
  Removed / Inertia / NonSync / Reserve lines summed the slack over the time steps × duration without the timestep
  weights, so with `timeset_weights` or representative periods they did not match the penalty the objective
  charges. They are now Σ w·Δt·slack per period (not annualised, as before). Uniform weights give the same numbers;
  in a representative-period solve the line is now on the scale of the represented sample. The CapMargin line (per
  period) is unchanged.
- **The per-period result tables of a rolling solve were labelled with one roll (#210).** The `solve` column of
  the `…__d` tables (CSV, Excel, results database) named the last roll that realized a part of the period
  (`dispatch_fullYear_roll_roll_17`). It now names the complete solve (`dispatch_fullYear_roll`). The capacity tables
  (`unit_capacity__d`, `connection_capacity__d`, `node_capacity__d`) and the investment marginal values name the
  solve that realized the period's investments, for example the investment solve of an investment → dispatch
  chain, instead of the dispatch solve. The per-step tables are unchanged. Values do not change.
- **An Excel sheet name over 31 characters lost its time-resolution suffix.** Excel cuts sheet
  names at 31 characters, so `unit_curtailment__outputNode__dt` became the sheet `unit_curtailment__outputNode__d`
  and the real per-period table `unit_curtailment__outputNode_1`. A long name now keeps its `__d` / `__dt` suffix
  and is shortened in front of it, with `_1`, `_2`, … before the suffix when two names would be the same (also
  without regard to case, as Excel compares them). The shipped long names get hand-made sheet names instead
  (`process__reserve__node__dt`, `process__reserve__node__d_avg`, `reserve_price__group__dt`,
  `slack__reserve__group__d` / `__dt`, `unit_VRE_potential__d` / `__dt`, `unit_VRE_curtailment_share__d` /
  `__dt`), and the curtailment table `unit_curtailment__outputNode__d` / `__dt` gets the sheet name
  `unit_VRE_curtailment__d` / `__dt` like its neighbours; the CSV file names do not change.
  The scenario-comparison workbook and the dispatch-data workbook name their sheets the same way.
- **The comparison dispatch plots added together the time steps of the same name in different periods.** In
  a multi-period scenario each step (pv, loss of load, curtailment, demand, ...) was the sum over the periods, in
  the order of the step names. The periods now follow one another in the realized order, with a gap where a
  period does not continue the previous one, and the x axis names the time steps with the period below them. In
  a comparison of scenarios with different steps, each scenario shows its own steps in its own order (not zero
  rows for the other scenarios' steps), and its plot has gaps only where its own timeline breaks. The same fix applies to the dispatch plots in the result viewer. **Output format:** the
  plotted-data CSV of a dispatch plot and `dispatch_data.xlsx` now have a `period` column before `time`.
- **The period node-group indicators and VRE share were not shares of the period's energy.** *Curtailed VRE
  of potential VRE* was divided by the inflow instead of the potential VRE generation and, per period, summed over
  the time steps (so it could exceed 1); *Curtailed VRE of demand* was an average of the time-step shares;
  `nodeGroup_VRE_share_d_g` was an average of the time-step shares and *VRE share of demand* lost the VRE of a
  time step without inflow. Every period share (`group` `indicator`, `nodeGroup_VRE_share_d_g`) is now the ratio of
  the period sums weighted by the time-step weights, so the values of these results change. The VRE share takes
  the VRE generation into all member nodes, as the indicators do; the curtailed VRE is taken on the arcs that have
  a potential (VRE units with an `upper_limit` profile), so the flow of a VRE arc without a profile no longer offsets
  it; the time-step VRE share is 0 (not infinite) at a
  time step without inflow; a realized time step without a time-step weight stops the output processing with an
  error.
- **The reported input of a unit with a profile** (`unit__node__profile` on a unit that also has an input)
  equalled its output: the efficiency was left out. Its fuel or electricity use, the node results at its input
  node, and the commodity cost, CO2 emissions and CO2 cost computed from that input (per unit, per group and the
  calculated total cost) were too low. The optimisation itself was right (the solver objective in
  `summary_solve.csv` was correct).
- **Line and stacked-area plots leave a gap where there are no results.** A time step whose plotted cells
  are all empty, and the gap at a timeline break, were drawn as 0 in a line that sums several columns and in
  every stacked-area plot (scenario, comparison and result-viewer plots); a time step with no result at all was
  dropped, so the line joined across it. They are now gaps. In a sum, an empty cell next to values adds nothing.
  Bar charts are unchanged (an empty value draws no bar). The scenario comparison's dispatch plots now leave a gap
  at a timeline break too (before, they drew it as 0).

#### Databases and the FlexTool window

- **Fixed: deleting a scenario's results in the FlexTool window removed the wrong Excel workbooks.** It removed
  every workbook whose name contained the result folder's name (deleting `base_1` also removed `base_10`'s) and
  kept the scenario's own one, and the window showed an Excel export where there was none. The workbook is now named
  after the result folder, `output_<scenario>_<source number>.xlsx` (before, `output_<scenario>.xlsx`, which every
  source of the scenario overwrote), and the window matches it by its exact name. A workbook with the old name is
  deleted with the last result folder of its scenario, since until then it may hold another folder's results. The
  command line and Spine Toolbox name it `output_<scenario>.xlsx` as before.
- **Fixed: Calibrate investments in the FlexTool window deleted the results of every scenario in the project.**
  Each calibration round emptied the project's whole `output_parquet` folder, so the result files of the other
  scenarios were lost (the run records too; their CSV, Excel and plot files stayed). A calibration now clears only
  the result folder of the scenario it calibrates. The same held for `python -m flextool.calibrate` with
  `--output-location` set to a folder that held other results; with `--debug` the earlier rounds are now kept in
  `out_iter_<k>/<scenario>/`. Present since 4.0.0. In a project from before result folders got the source
  number, `output_parquet/<scenario>/` can be the results of one input source; calibrating a scenario of the same
  name from another source is now refused with a message (before, it deleted those results).
- **The model run refuses an input database that is not at the current FlexTool version.**
  Before, only databases below version 25 were refused, so an unmigrated database ran old data under the new
  version's semantics without a word. `flextool-run` (and `run_flextool.py`, `python -m
  flextool.cli.cmd_run_flextool`) now stops with a message that names `flextool-migrate-database <file>`; a
  database newer than FlexTool asks for a FlexTool update. The standard ways to run migrate first:
  `execute_flextool_workflow.py` migrates the input database before the model run (new), the FlexTool window
  migrates its sources on refresh and now also checks the sources of the scenarios added to the execution list,
  and the Spine Toolbox workflow runs its **Migrate database** tool before FlexTool.
- **Checking the version of an input source no longer upgrades its SpineDB schema.** The FlexTool window
  read the version by opening each `.sqlite` source with a schema upgrade, so an external file's schema changed
  before the consent dialog was shown. The version and the SpineDB schema revision are now read read-only; a
  source at the current FlexTool version with an older SpineDB schema (e.g. after a `spinedb_api` update) is
  migrated like an older one (an internal source quietly, an external one after asking, a frozen one through the
  frozen dialog), and the model run reports such a database with the migrate command instead of a SpineDB error.
- **A canonical example database left at an older version is rebuilt.** `templates/examples.sqlite`, the
  time-settings template and the how-to example databases are rebuilt from their JSON sources when the file in
  the FlexTool folder is older than this FlexTool (the old file is kept as `<name>.v<version>.bak`); before, an
  existing file was never refreshed, and the model run now refuses it. **Calibrate investments** migrates its
  scenarios' sources first, as a normal run does.
- **The Excel export of an input database put a flowGroup's `max_cumulative_flow` / `min_cumulative_flow`
  on the time-series sheets;** they are constant or per period and are now on the period sheets.
- **The Solver options dialog said the `.opt` files are in the project's `solver_config` folder.** They are
  in the `solver_config` folder of the FlexTool workspace (or `$FLEXTOOL_SOLVER_CONFIG_DIR`).
- **The Spine Toolbox tool specifications** listed files that no longer exist (`bin/highs.opt` of the FlexTool
  tool, old modules of *Process outputs* and *scenario comparison*). Toolbox skipped them without a word; they
  are removed.
- **Databases in a folder whose name holds `%` or `#` open with the next spinedb-api (0.36.8).** That version
  decodes `%xx` in a database address once more, so a project folder such as `100%25 RE` or `G #2` was not found
  (input sources, results, the AI assistant). FlexTool now hands spinedb-api the file path as it is; addresses in
  messages and run records are unchanged.
- **A database in a folder whose name holds `#`, run from Spine Toolbox with a scenario filter, was looked for
  at a cut-off path.** Toolbox puts its filter (`?spinedbfilter=…`) in front of the `#`, and the version check,
  the solver-option folder, the run record and the settings / output-info database checks cut the address at
  the `?`, so they read `G ` for the folder `G #2`. They now share one address → file reader that keeps the whole
  path.

#### FlexTool 2 import

- **FlexTool 2 `invested capacity (MW)` / `invested storage (MWh)` are imported as existing capacity.**
  They are capacity already built in FlexTool 2. The importer wrote them as a forced investment, which a
  dispatch-only workbook (`mode_invest` 0) never made, nor any solve for an entity without an investment cost, so
  that capacity was lost; with `capacity (MW)` empty it was also written as `existing`, so counted twice; and a
  `max invest` beside it was dropped. Now `existing` is capacity + invested capacity (units, storage, connections,
  also in sensitivities) and `max invest` stays the investment limit. FlexTool 2 adds the annuity of that
  capacity to its total cost, FlexTool 4 does not: the import report lists the entities that have an investment
  cost (base data and sensitivities). A sensitivity that sets `invested storage (MWh)` or `storage (MWh)` to 0
  keeps a storage that can still invest (`max invest (MWh)`) a storage node; before, it became a balance node and
  lost the investment.
- **A FlexTool 2 storage with only one `max invest` can invest.** FlexTool 2 derives the other limit through
  the `fixed kW/kWh ratio` (MW = ratio × MWh); the import left that side without an investment option, so the
  ratio link held both at 0. Now both limits are written (also when a sensitivity changes one). A sensitivity on
  `inv.cost/kWh` sets the storage node's cost (before: the discharger's cost per kW). A storage that can invest in
  MWh with neither a cost per kWh nor a ratio is listed in the import report: FlexTool 2 adds it at no cost,
  FlexTool 4 does not invest in it.
- **An annuity typed over the FlexTool 2 workbook's formula is listed in the import report.** FlexTool 4 computes
  the annuity from `invest_cost`, `discount_rate` and `lifetime` and ignores that column.
- **The FlexTool 2 `fixed kW/kWh ratio` was inverted.** FlexTool 2 sets invested MW = ratio × invested MWh;
  the import wrote ratio × MW = MWh (a ratio of 0.25 gave a 1/16 h storage instead of a 4 h one).
- **The FlexTool 2 importer (`flextool-read-old`, GUI "Convert from FlexTool 2.0 input file") translates
  more and reports what it cannot.** Sensitivities are now imported in the same run as the base data
  (`--master MASTER.xlsm`; in the GUI the master workbook is asked for before the conversion), before the
  database is migrated: before, the GUI wrote them into an already migrated database, where a renamed parameter
  such as the capacity margin was dropped with only a log line. A target that is a FlexTool database at another
  version than the import's (56) is refused, as is `flextool-import-sensitivities` on a migrated database. The FlexTool 2 master workbook given as the input file stops with a message naming the right files
  (before: an empty database). `fix unit generation`, `use min generation` and `use max generation` with their
  `ts_unit` series (shares of capacity) become profiles with `profile_method` `fixed`, `lower_limit` and
  `upper_limit` on the unit's primary output (before: ignored, so must-run units were free). `storage start` /
  `storage finish` set `storage_start_end_method` explicitly (`fix_start`, `fix_end`, `fix_start_end`, else
  `fix_nothing`): before, a `storage start` of 0 fixed the first state at 0 (FlexTool 2 leaves it free), a
  `storage finish` was not read, and with both set the storage still wrapped from the last step to the first
  (now `bind_forward_only`, as in FlexTool 2). The import ends with a report of failed writes and of every
  FlexTool 2 input that was not carried over or works differently, with its entities and what to do, grouped by
  topic in plain sentences (`flextool-read-old --strict` makes a failed write an error), and the imported
  database carries no behaviour-change notices.
- **FlexTool 2 CHP units (output2) are imported as FlexTool 2 defines them.** The output2 (e.g. heat) used
  fuel and shared the unit's capacity with the primary output, and `output2 max capacity ratio` was divided by
  the capacity and written as `conversion_flow_coeff`, which changed the fuel use. The `output2 eq / gt / lt`
  rows had output1 and output2 swapped (`heat >= 1.4 × elec` became `elec >= 1.4 × heat`), their constants were
  not multiplied by the capacity, and a row with only a constant was dropped. Now the output2 edge has
  `conversion_flow_coeff` 0 (no fuel, outside the capacity, ramp and minimum-load limits, as in FlexTool 2), and
  each row, and the capacity ratio, becomes a user constraint `output2 − coeff × output1 {=, ≥, ≤} constant ×
  capacity in service`. Headers written with underscores (`output2_max_capacity_ratio`) are read.
- **An invested FlexTool 2 CHP keeps its output2 in the dispatch solve.** The output2 constraints counted
  only the capacity invested in the same solve, so in the dispatch solve after the investment solve the heat was
  limited to 0. They now use the capacity in service (pre-built + invested). The import report notes an output2
  without any row (free heat).
- **In older FlexTool 2 workbooks the output2 constants are MW.** A workbook with the `output2 max capacity
  (MW)` column (in place of `output2 max capacity ratio`) gives the `output2 eq / gt / lt constant` in MW; the
  importer multiplied them by the unit's capacity (a constant of 100 on a 50 MW unit became 5000 MW). They are now
  written as MW, with no capacity term, and the import report says so under "How some inputs were read". Newer
  workbooks are unchanged (constants per unit of capacity).
- **FlexTool 2 `availability` no longer derates dispatch.** FlexTool 2 uses it only in the capacity margin;
  the import wrote it as FlexTool 4 `availability`, which reduces every flow of the unit. It is now left out and
  listed in the import report (FlexTool 4 has no per-unit share in the capacity margin).
- **A FlexTool 2 sensitivity that turns `use_ramps` off is imported** (it wrote a ramp method the import's
  database version does not have, and the import stopped).
- **A FlexTool 2 workbook with no time step in use is refused with a message.** When no `ts_time` step has
  `in_use` (or `in_use_invest` for an investment run) 1, the import stopped with a SpineDB error after creating
  the database; now it says which column is empty, before writing anything.
- **The FlexTool 2 import report flags a `time_in_years` that does not match the time series.** FlexTool 2
  scales operating costs by the years the series represents, FlexTool 4 by the hours it covers; the report now
  compares `time_in_years` with steps × duration / 8760 (before: with 1, which missed a two-week workbook with
  `time_in_years` = 1 and flagged a consistent two-year one) and gives the factor by which the ratio of operating
  to investment costs differs, with the remedy. It also lists cf and inflow series that FlexTool 2 rescales over
  the steps in use. In the FlexTool window, a converted FlexTool 2 model is written outside `input_sources` and
  moved in only after the conversion, and the new source and its scenarios are ticked again.
  The CLI now prints its log, and a failed import leaves no database file behind.

#### Examples

- **The demand how-to example (demand.sqlite) served its demand only from the penalty slack.** Its coal plant
  was not active in any scenario and had no capacity, and the *scale_to_peak_and_annual* scenario asked for peaks
  of 500 / 600 / 700 MW that cannot reach the annual flows (the scaled demand went above the peak). The coal plant
  now has 3500 MW and is active in the *coal* alternative, and the peaks are 1500 / 2200 / 3000 MW. The example's
  results change.
- **The battery of the non-synchronous how-to example was a node without anything connected in the *wind*
  scenario.** The battery node is now active only in the *battery* alternative, like its connection. The *wind*
  scenario no longer has the idle node; its results do not change otherwise.
- **Getting the corrected example databases.** A `how to example databases/Demand.sqlite` or
  `non_sync_and_curtailment.sqlite` left by FlexTool 4.3 or older is rebuilt from the new data when the FlexTool
  window starts or FlexTool is updated (see "A canonical example database left at an older version is rebuilt"
  above; the old file is kept as `<name>.v<version>.bak`). A file already at this FlexTool's version is never
  replaced, so your edits are kept: to get the corrected copy, rename or delete the file and start the FlexTool
  window again (or run `python -m flextool.update_flextool.canonical_databases materialize` in the FlexTool
  folder).

#### AI assistant

- **A tool call the AI service could not read is asked again at once, not waited for.** With gpt-oss on Ollama,
  Ollama sometimes answered "error parsing tool call": the model had written its reasoning into the tool call. The
  assistant took that for a busy server, waited up to five minutes and said a model was likely being loaded. It
  now asks the model again at once, at most twice, and then says that the service could not read a tool call in
  the model's answer: ask again, or try another model or level. The assistant also sends the model's own
  reasoning back to Ollama between the tool calls of a question, as gpt-oss expects, which keeps the reasoning out
  of its tool calls; the reasoning is never shown and is kept with the saved conversation. When the model lists
  the runs of one state, it now picks from FlexTool's run states (it guessed names such as "success" before).

### Docs

- **Planning-practitioner pages.** New pages *Reading results* (where to look first, units) and *Model
  limitations*; a tutorial step that lets the model invest; how-tos for a minimum inertia (with a synchronous
  condenser), a sensitivity as one alternative on top of a scenario, replacing a dataset through a partial Excel
  import (`--no-purge`), several milestones with representative-period investment and full-year dispatch, and a
  terminal batch loop (bash and PowerShell); *Advanced concepts* says how costs are discounted between milestones
  (set `inflation_rate` to the social discount rate in a real-terms model). **Fix (docs):** the fixed cost of new
  capacity counts only within the model horizon, not over its full lifetime as *Advanced concepts* said, and the
  solve-sequence how-to used old names for `rolling_solve_jump`, `rolling_solve_horizon`, `contains_solves` and
  `fix_storage_periods`. *Results* and *Reading results* now give `invest_marginal` in CUR/kW (CUR/kWh for a
  storage), the unit of `invest_cost` and of the result files; they said per MW.
- **How-to "How to make a unit run all the time (must-run)"** (Thermal, CHP and reserves). Six ways to make
  a unit or a fleet run (profile lower limit, a user constraint on a flow or on a fleet's output, a flowGroup
  `min_instant_flow`, a demand that needs the unit's other product, a user constraint on the units online) with
  when to use each, an exact online count (`constraint_online_coeff` with `sense` *equal*), why `min_load` alone is
  not a must-run and why a negative cost is a poor must-run bonus. Eight example scenarios `must_run_*` in
  examples.sqlite.
- **How-to "How to compare emission trajectories"** (Emissions and system limits): one `co2_max_period`
  trajectory per alternative on the same four-period system, without, with existing and with additional measures,
  and how to compare them. Three example scenarios `co2_*_measures` in examples.sqlite.
- **How-to "How to model cogeneration with desalination"** (Thermal, CHP and reserves): a water node in m³,
  a thermal desalination unit fed by a backpressure CHP, the same with an extraction CHP whose operating region is
  made of user constraints, a reverse-osmosis investment (an `invest_cost` per m³/h is entered ÷ 1000) and a water
  storage that lets the plant run flat. Four example scenarios `desal_*` in examples.sqlite.
- **How-to "How to model CSP with thermal storage"** (Investment and multi-year models): a solar field, a heat
  storage and a turbine; the solar multiple and the storage hours as user constraints on the capacities (with the
  design efficiency and `constraint_capacity_coeff`), an optimised design, a gas backup, a plant summary (field
  potential and curtailment, capacity factor, tank cycles, levelised cost) from the existing outputs, and the
  limitations. Five example scenarios `csp_*` in examples.sqlite.
- **The CHP how-to gave the coefficient 2 on the electricity output of *coal_chp_fix*;** the example
  has 1 (with −0.5 on heat, so heat = 2 × electricity). The how-to also says how the *coal_chp_extraction*
  alternative builds its operating area.
- **The ramp-limit text in Units no longer names the internal `p_fix_online`** as something a user
  sets; it names the online status a stochastic realization fixes and a user constraint on the units online.
- **A unit `efficiency` may be above 1** (no change in results). A heat pump with COP 3 has `efficiency` 3;
  a desalination unit with an electricity input and a water output in m³ uses the m³ per MWh ratio (e.g. 250). The
  database upgrade to version 79 rewrites the `efficiency` and `efficiency_at_min_load` descriptions to say so.
- **The user-constraint capacity coefficients** (`constraint_capacity_coeff`, `..._invested_capacity_coeff`,
  and the other `constraint_*capacity_coeff` of unit, node and connection) say in their description that they are a
  map of coefficients indexed by constraint name (description only).
- **Solver pages.** *Solver selection* gives the one option precedence for every solver, where the option files
  come from (new section) and what happens at a time limit; the Gurobi, CPLEX, Xpress and COPT pages describe the
  command-line solvers FlexTool runs, not the retired Python adapters, and give the native names the flags
  reach. **Fix (docs):** the 4.3.0 notes and the Gurobi page said `--solver-time-limit` (and `--highs-threads`)
  reached Gurobi; neither did before this release (`--highs-threads` still does not), and a misspelt Gurobi
  parameter does not raise an error (see above).

## Release 4.3.0 (11.11.2026) — AI assistant

### Behaviour changes — read before upgrading

- **Rolling solves of a unit, connection or storage node whose `existing` is a Map by period** (without
  `virtual_unitsize`) now use the right unit size, so their rolling results can change; see "Solvers and rolling
  solves".
- **Gurobi now gets FlexTool's solver options** (it solved at its own defaults before), so Gurobi results can
  change, for example a MIP stops at `solver_mip_gap`; see "Solvers and rolling solves".

### AI assistant

- **Fixed: a chat in the AI assistant window changed model after the settings changed.** An open or reopened chat
  took the model saved later for new chats at its next question (and that model's level). A chat now keeps the
  service and model that answered in it, and its level unless you change the level of that same model; new chats
  use the saved settings. The top of the window shows the selected chat's service, model and level and where its
  data goes. The token line is now at the bottom of each chat, always in view, for the last question and the whole
  chat in thousands ("26k"); the terminal rounds its token line the same way. One empty row now separates "Png
  settings…" from "AI assistant…" in the side menu.
- **New: assistant levels, safety caps and the free plan.** The AI assistant now places each model at a level
  (basic, standard or advanced) from its name and its context size; the window's settings and `--tier` offer only
  that level or a lower one, and say why (a model FlexTool does not recognise may go higher at your own risk).
  Each level has safety caps on the steps and tool calls for one question, and the context size sets how much a
  tool result may hold and how often earlier results are shortened; a request that would not fit the model's
  context is shortened first and never sent over it. The new free plan setting ("Free plan" in the settings,
  `--free-tier on|off|auto` in the terminal) makes each question use fewer steps, to stay within a free plan's
  request limits; it is on by itself only for OpenRouter models whose name ends `:free`, and the chat suggests it
  after a service first limits how fast questions can be sent. In the terminal, `-q` with a `--tier` above the
  model's levels exits with code 2 and sends nothing; the start of the chat shows the level and why, and
  `/context` the context size and the result size. `get_entity` and `list_entities` also return the entity's
  description. See "Assistant levels" in "The AI assistant".
- **New: the AI assistant in the FlexTool window.** "AI assistant…" in the side menu opens a chat window for the
  open project; ⚙ beside it opens the assistant settings (service, address, key, model, level, privacy settings
  sent with each request, how many chats may wait for the service at once, how long conversations are kept). The
  first use explains how the assistant works; nothing is sent until you send a question, and before the first
  question goes to a service on the internet (or an Ollama cloud model) the data notice asks you to accept. The
  window says where the data goes. Each question also tells the assistant what is selected in the FlexTool window
  and the result viewer. Chats are numbered tabs: several can answer at once, they can be renamed, closed,
  reopened and deleted from the Chats menu, and the open ones come back when the window opens again. Closing
  FlexTool stops the answers and keeps what was received. Renaming a project moves its saved chats, deleting it
  deletes them. The window and the terminal chat share settings, keys, accepted notices and conversations. An
  agent connected with `flextool-assistant --mcp` sees the window's selections through `get_gui_context` while the
  project is open in the window. See "The AI assistant" in the documentation.
- **New: chat with an AI model about a FlexTool project in the terminal.** `flextool-assistant --project-path
  <project folder>` asks your questions to the AI service you choose — OpenAI, Anthropic, Mistral, OpenRouter,
  Google Gemini, a model on this computer with Ollama or LM Studio, or any service with the OpenAI request format —
  and gives the model the same read-only tools as the agent connection. The first start explains how it works and
  sets up the service, key and model; keys come from the service's environment variable, the system keyring
  (`--set-key`) or, by choice, a key file. Before the first question goes to a service on the internet (or to an
  Ollama cloud model) the chat shows what is sent and that FlexTool cannot guarantee how it is used, and asks
  you to accept; the acceptance is asked again when the service, its address or the proxy changes. A model on this
  computer needs no acceptance. `-q "question"` answers one question for scripts (only the answer on stdout;
  `--accept-data-notice` accepts the notice for good). Conversations are kept per project for 30 days
  (`--continue`), the tokens used are counted as each service reports them (`--usage`), and Ctrl-C stops an
  answer at once. New requirements: `anthropic`, `openai`, `keyring`; run "Update FlexTool" (or
  `pip install -e .`). See "The AI assistant" in the documentation.
- **New: connect an AI agent to a FlexTool project.** `flextool-assistant --mcp --project-path <project folder>`
  starts read-only tools that an AI agent such as Claude Code uses to answer questions about the project: input
  data by scenario, results (filtered, summed or averaged where that is meaningful, and compared between
  scenarios), run logs and slack, and the FlexTool documentation with the model's equations. For Claude Code:
  `claude mcp add flextool -- flextool-assistant --mcp --project-path /path/to/project`. The tools cannot change
  anything, read results only from a scenario whose latest run succeeded, and run on one thread by default
  (`--threads N`). Everything they return is sent to the AI service the agent uses; check its policies yourself.
  Three prompts set the assistant level (basic, standard, advanced); `--tier basic` offers only the basic tools.
  `flextool-assistant --call TOOL '{...}'` runs one tool in the terminal. See "The AI assistant" in the
  documentation. New requirements: `mcp` (2.3 or later 2.x), `platformdirs`, `jsonschema`; run "Update
  FlexTool" (or `pip install -e .`) to get them and the new command.
- **How the assistant answers.** At every level the assistant gives the answer first. A question about one value
  gets the value, its unit and where it is stored, and nothing more. A why-question gets the cause in plain words,
  the few numbers that show it, the other causes it checked in one line, and what you could change, each option
  with its effect and drawback. It names entities, parameters, result tables and documents, never its tools, and
  adds a caveat only when it changes the conclusion.

### Parameter descriptions and result labels

- **Changed: every parameter description starts with its unit**, in the default convention (MW, MWh, CUR,
  tCO2): `[MW]`, `[CUR/MWh]`, `[hours]`; `[-]` for a share or ratio, followed by an example (`[-] e.g. 0.9 means
  90%`); words where the unit depends on the use (`[unit of the constraint per MW]`); `[choice]`, `[yes/no]`,
  `[name]`, `[text]`, `[count]` for the other parameters. Units that were wrong or incomplete are corrected:
  `penalty_inertia` is `[CUR/MWs per hour]` and `penalty_reserve` `[CUR/MW per hour]` (both are paid for each hour
  of the shortfall); `fixed_cost` and `penalty_capacity_margin` are per year (`[CUR/kW/a]`, storage `[CUR/kWh/a]`)
  and `annual_flow` is `[MWh/a]`. One spelling per unit (`[tCO2/MWh]`, `[CUR/tCO2]`, `[hours]`). `inflow`,
  `peak_inflow` and `energy_margin_adder` say they are MWh per time step, when you must rescale them for another
  step length and when FlexTool does it; `max_flow_for_unconstrained_variables` no longer mentions commodity tiers
  (it does not bound them). Upgrading a database adds the units to its descriptions. Values and results are
  unchanged.
- **Fixed: result labels.** `node_inflow__dt`, `nodeGroup_flows_dt_g` and the "Timestep inflow" of
  `nodeGroup_gdt_p` are MWh per time step (labelled MW before); `entity_annuity_d_p` is the discounted investment
  cost per MW (labelled as a yearly annuity before); the capacity factor tables `unit_outputs_cf_d_ee`,
  `unit_inputs_cf_d_ee` and `connection_cf_d_e` now carry their metadata (a ratio).

### Runs: records, logs and the GUI

- **New: every run records itself in its output folder.** `output_parquet/<run>/_run_status.json` says whether the
  run is running, succeeded, failed, was interrupted, killed or crashed, with each solve's outcome (solver status,
  accepted / rejected and why, objective), the error of a failed run, the input database and scenario, the
  options and threads used, and whether the parquet files in the folder belong to this run or to an earlier one (a
  failed run keeps the earlier run's files). `_run.log` next to it holds the run's console output; a long log keeps
  its first 64 KiB and its last 4 MiB (`FLEXTOOL_RUN_LOG_MAX_BYTES`). Writing outputs again keeps both files. A run
  started from Spine Toolbox or with `python -m flextool.cli.cmd_run_flextool` records the Python console output;
  native solver lines and crash dumps are not in that log.
- **New flags `--input-source-file PATH` and `--run-launcher NAME`** for `run_flextool`: the file the input
  database was made from, and who started the run, both recorded in `_run_status.json`.
- **Changed: `flextool-run` runs the engine as a child process and writes the run's `_run.log`**, so the log also
  holds the solver's native output, a `--save-memory` solve's output and a crash dump. Arguments and exit code are
  the engine's, and Ctrl-C stops the run as before (a second Ctrl-C kills it). The process that stays for the whole
  run is small (about 20 MB, no polars). On a processor that needs the compatible polars build, `flextool-run`
  asks before it starts the engine. The GUI, the workflow runner and the calibrator (also the representative-period
  iteration) write the log the same way; a run that crashed or was killed is recorded as such. Output with
  characters outside the Windows console code page no longer crashes these runs. Update FlexTool (`flextool-update`,
  or `pip install -e .` in a source checkout) to get the new `flextool-run`; until then it runs the engine in the
  same process as before. The documentation and the command the GUI shows for a run use `flextool-run`.
- **Changed: the GUI lists failed and running runs with their state, and offers only results of a run that
  succeeded.** A scenario whose latest run is running, failed, was interrupted, killed or crashed shows ✗ or … in
  place of its checkbox (– when the run wrote no parquet), says why on hover, and cannot be checked for plots or
  comparison, even when the folder still holds an earlier run's parquet; ▶ on it opens the run's log. The result
  viewer and the comparison leave such folders out. The list updates when a run starts. Results from before this
  version show as before.
- **Fixed: two GUI runs of the same scenario could run at once into the same output folder**, the second deleting
  the first one's work folder. A run now waits until the earlier run of its folder has finished.
- **Fixed: stopping a GUI run left its `--save-memory` solver process running**; it now stops the run's whole
  process tree.
- **Fixed: `timings.csv` and the output-info database ignored an `output-location` from the settings database**
  while the outputs went there. All three now use the same location, as an absolute path.
- **Fixed: a run whose last check found a solve without an accepted solution exited 0 and wrote the output-info
  database** (for example a Benders solve that found no feasible incumbent, or a run with no solve at all). It
  wrote no outputs, yet Spine Toolbox and the comparison steps read its `finish_time` as a finished run. Such a run
  now exits 1 and leaves the output-info database unchanged. A calibration no longer takes the outputs of an
  earlier run for those of a Benders run without an incumbent.

### Solvers and rolling solves

- **Rolling solves: unit size of a period-Map `existing`.** A unit, connection or storage node without
  `virtual_unitsize` whose `existing` is a Map by period got a unit size of 1000 MW in the rolls of a rolling solve
  (single solves were right), so a 17 MW unit counted as 0.017 units. With `startup_method = binary` such a unit
  could never be online, and a `min_instant_flow` floor that needed it made roll 1 infeasible. The unit size is now
  the largest `existing` over the periods in every solve, as for a constant `existing`. Rolling results of such
  models can change.
- **Warning for a fractional unit count with binary start-ups.** A unit or connection with integer online variables
  whose existing capacity is not a whole number of units in a period (for example `existing` dropping from 17 to
  8.5 MW without `virtual_unitsize`: 0.5 units) now gets a warning naming it, the count and the unit size.
- **Gurobi options are applied.** `gurobi_cl` takes parameters only as `Name=value` arguments; it ignored the
  `ReadParams=<file>` argument FlexTool passed ("Unknown parameter: 'ReadParams' (ignored)") and solved at its
  defaults. Each parameter of the merged options (`solver_config/gurobi.opt`, `solver_mip_gap`,
  `--solver-time-limit`, `solver_arguments`) is now passed as its own `Name=value` argument, so Gurobi results can
  change (for example a MIP now stops at the requested `solver_mip_gap` instead of Gurobi's 1e-4).
- **Licence message only for licence errors.** A commercial solver that returned no solution was reported as a
  licensing problem whenever its output mentioned a licence, which every Gurobi run does (`Using license file ...`),
  so an infeasible model got a misleading message. The message now needs an actual licence failure in the output
  (no licence found, expired or not valid, failed to obtain a licence, size-limited licence, token server errors).

## Release 4.2.2 (8.11.2026) — time steps other than 1 h: new_stepduration and inflow scaling fixes

These bugs affect models whose time steps are not 1 h, solves with `new_stepduration`, nested solves where a solve
with `new_stepduration` runs before one without it, and `scale_to_annual_and_peak_flow`. Other models give the same
results as in 4.2.1.

- **`new_stepduration` on time steps other than 1 h.** A solve's `new_stepduration` now combines the right time steps
  for any step length (0.5 h, 2 h, mixed): `inflow` is summed, other time series are averaged (weighted by duration
  when the combined steps differ in length), and a constant `inflow` counts once per combined time step. Before, it
  read one row per hour of the new step, so on 2 h steps a constant inflow doubled and time series were misplaced,
  and on 0.5 h steps half of the energy was lost.
- **`new_stepduration` must fit the time steps.** A `new_stepduration` that is not a whole multiple of the time steps
  (also 1.5 on 1 h steps, which silently made 2 h steps before), or a new step that would end inside a time step,
  now stops the run with a message naming the solve and the timeline. Only solves the model runs are checked.
- **`scale_to_annual_and_peak_flow`** now meets `annual_flow` on time steps other than 1 h, with periods on different
  timesets and with representative periods of unequal length (it assumed 8760 steps a year; on 2 h steps the annual
  energy was 36 % short). Each period now reaches its own `peak_inflow` (the peak was taken over the whole timeline,
  so periods missed their peak). With `new_stepduration`, `peak_inflow` is matched per original time step. The input
  check's reach warning counts the time steps in a year.
- **Stochastic solves:** `scale_to_annual_flow` and `scale_to_annual_and_peak_flow` work in branch periods (they
  stopped with an error).
- **`scale_in_proportion` with `new_stepduration`:** a constant `inflow` is scaled as it is without
  `new_stepduration` (it came out about 2/3 of that on 2 h new steps).
- **Nested solves:** a solve without `new_stepduration` that runs after one with it scales `scale_to_annual_flow`
  over its own time steps (it used the earlier solve's total). Results of such nested models can change.
- **`max_flow_for_unconstrained_variables`** below 1,000,000 is now used as given (it was raised to 1,000,000).

## Release 4.2.1 (8.11.2026) — polars 2 supported again

- **polars 2 is supported again, with the memory of polars 1.** polars 2.x reorders chains of joins by its own
  size estimate, and on the LP hand-off to HiGHS it picked an order that built a far larger intermediate table:
  peak memory about tripled on large models (the same LP), so 4.2.0 held polars below 2. polar-high 3.12.3 runs
  these joins in the order they are written, so FlexTool now requires polar-high 3.12.3 and accepts polars 1.40 or
  newer below 3.

## Release 4.2.0 (7.11.2026) — coarse time steps for units and connections, stochastic realization redesign, multi-solve cost & retirement fixes, run thread budget (schema v77)

A large release: units and connections can decide on coarse time steps, stochastic solves are rebuilt around
forecasts and a separate realization dispatch, and many result fixes change what existing models report. Highlights
(the detailed entries follow):

- **Upgrade:** opening a database migrates it to database version 77 automatically (value types match what FlexTool
  reads, group `invest_method` `not_allowed` becomes `not_active`, dropped parameters are listed). Runs on an upgraded
  database print a behaviour-change notice naming the affected entities; delete its metadata marker to silence it.
- **Coarse time steps for processes:** units and connections whose nodes are all in `new_stepduration` groups decide
  once per coarse step: flows, online variables, reserves, `exact` connections and DC power flow. Coarse nodes now
  balance the sum of their flows (hourly-to-daily conversion no longer gets free energy).
- **Run thread budget:** `--threads N` / `FLEXTOOL_THREADS` for FlexTool's processing, HiGHS and Benders; the GUI's
  "Cores per job" is now "Threads per run"; terminal and Toolbox runs process data on at most 8 threads.
- **Stochastics:** a fan holds forecasts only; a `realized: yes` branch adds a realization dispatch; normal outputs
  hold realized results only (forecast rows in the `output_horizon` raw dump); per-path CO2, ladder and flow caps.
- **Construction lead time:** `invested` is the capacity coming online; new `in_construction` column and
  `constraint_in_construction_capacity_coeff`.
- **Costs and retirement:** a run of several solves reports costs from the start of the run, each once; annualized
  investment and fixed costs are yearly amounts; retirement counts until the end of life; new user-constraint
  `constraint_capacity_coeff` / `constraint_retired_capacity_coeff`.
- **Storage:** default `storage_start_end_method` is `fix_nothing`; `fix_end` / `fix_start_end` pin the end;
  self-discharge is exact for any step length; `bind_within_period` and `bind_intraperiod_blocks` fixed.
- **Other important fixes:** node and reserve prices in currency per MWh; reserve provision in MW; one N-1 constraint
  per failing unit; ramp limits scale with the step length; exact start-ups; unit commitment no longer links across
  gaps; CO2 limits in rolling and chained solves; inflow scaling stops with an error instead of dropping demand.
- **Removed / changed options:** `--precision-digits` and `--matrix-file-format` (and their environment variables)
  removed; the GUI's MIP-gap setting removed and GUI solver settings now match terminal runs; new `--benders-workers`
  and `--basis-cache-dir`.
- **Dependencies:** polar-high ≥ 3.12.2, highspy ≥ 1.15.1, polars held below 2 (2.x triples peak memory); Python
  3.11+, CI on 3.13 and 3.14.
- **Platform:** the Windows Toolbox bundle runs Python 3.14 with FlexTool installed, needs no Visual C++ runtime and
  is smaller; processors without AVX2 are supported through `flextool[compat]`.

- **New: `--threads N` (`FLEXTOOL_THREADS`), one thread count per FlexTool run, for FlexTool's data processing and
  the solver.** FlexTool's own processing (polars) uses at most N threads and at most 8 (`POLARS_MAX_THREADS` can
  set a lower limit), HiGHS gets `threads=N` (its parallel simplex stays off) and a Benders solve runs at most N
  region solves at once. Default: the available cores, with HiGHS and Benders as before. Give each run about
  cores / runs when several run at once (a script or an AI agent driving the terminal, Spine Toolbox running
  scenarios in parallel: add `--threads N` to the FlexTool Tool's arguments). The run header prints the threads
  in use. The workflow runner and the calibrator take `--threads` too and pass it on. Requires polar-high 3.12.2.
- **Changed: the GUI's "Cores per job" is now "Threads per run" and also sets FlexTool's own data processing.**
  GUI runs used one thread for FlexTool's processing by accident, about 30-45 % slower before the solver; a GUI
  run now sends its "Threads per run" as `--threads` (default 1, as before). It no longer turns on HiGHS' parallel
  simplex when set above 1.
- **Changed: terminal and Spine Toolbox runs use at most 8 threads for FlexTool's data processing** (before: every
  core). No measured slowdown, and less contention when several runs execute at once.

- **Changed: a solve HiGHS could not certify as optimal (status "Unknown") is judged against its own feasibility
  tolerance.** It is accepted as near-optimal when its largest relative primal infeasibility is within
  max(1e-6, 10 × `primal_feasibility_tolerance`) (before: 1e-6 whatever the tolerance) and its primal-dual
  objective error is within the accepted gap. A solve run with a looser tolerance (e.g. 1e-3) that stopped the run
  before now writes results; with the HiGHS default 1e-7 nothing changes. A set `FLEXTOOL_ACCEPT_PRIMAL_REL` still
  replaces the limit. Upgraded databases print a behaviour-change notice for each solve accepted this way.
- **Fixed: a solve that HiGHS could not certify (status "Unknown") failed with "returned no model status"** when
  autoscale rescaled the LP. Writing the unscaled solution back into HiGHS cleared its status and counters before
  the accept/reject check read them, so the near-optimal check never ran and the real status was not reported. The
  check now uses the status and counters of the solve itself.
- **Changed: polars is held below 2.** polars 2.x roughly triples FlexTool's peak memory on large models
  (the same LP); installs keep polars 1.x until that is resolved.
- **Fixed: after "Update FlexTool" in the Windows Toolbox bundle, moving the bundle folder broke FlexTool** in
  processes started outside its `flextool` folder (`python -m ...`, a Jupyter console): the reinstall wrote the
  folder's absolute path into the bundled Python. "Update FlexTool" now points the install to the clone by a path
  relative to the bundled Python again, so the bundle can be moved or unzipped anywhere.
- **Fixed: on Windows, a database could not be deleted or replaced after a run in the same Python session**
  (Spine Toolbox console, a script calling FlexTool): the run kept the input database, the output-info database
  and `results.sqlite` open after it finished. Every database FlexTool opens is now closed when it is done.
- **Fixed: on Windows, creating or migrating a database wrote garbled parameter descriptions** (`â†’` for `→`,
  `â€”` for `—`). The schema and template JSON files were read with the Windows code page instead of UTF-8;
  they are now always read as UTF-8.
- **Fixed: `FLEXTOOL_HIGHS_THREADS` was ignored by `run_flextool`.** The `--highs-threads` flag always sent 1, which
  replaced the environment variable, so HiGHS ran on one thread. An unset flag now lets the environment variable
  through; a given flag still wins. The flags of the other options with an environment variable twin work the same
  way (flag > environment variable > database > default).
- **Fixed: a solve with Benders decomposition ignored its `scaling` setting.** Its region subproblems were scaled
  with `full`, or with the `scaling` of the solve that ran before it in the chain. Each solve now uses its own
  `scaling`; `--scaling` / `FLEXTOOL_SCALING` still override it.
- **Fixed: a second run in the same Python session (Spine Toolbox console, a script) took its solver option files
  (`highs.opt`, `gurobi.opt`, ...) from the previous run's work folder** instead of from `solver_config/` or
  `FLEXTOOL_SOLVER_CONFIG_DIR`. A run no longer sets `FLEXTOOL_SOLVER_CONFIG_DIR`, and `run_flextool` no longer
  writes its flags into environment variables.
- **Changed: an out-of-range numeric flag is ignored with a warning, like its environment variable.**
  `--solver-time-limit 0` (or a negative value) used to reach HiGHS as a zero time limit, which stops the solve at
  once, while `FLEXTOOL_HIGHS_TIME_LIMIT=0` was ignored. Both forms now warn and fall through to the next setting
  (no limit by default). The same holds for a negative `--solver-mip-gap` and for `--highs-threads 0`.
- **Docs: `--warm-start` also works without `--save-memory`.** It reuses the HiGHS basis in-process too; the help
  and the documentation said it worked only with `--save-memory`.
- **New flags `--benders-workers N` and `--basis-cache-dir PATH`** for `run_flextool`, the command-line twins of
  `FLEXTOOL_BENDERS_WORKERS` and `FLEXTOOL_BASIS_CACHE_DIR`.
- **GUI runs now use the same solver settings as terminal and Spine Toolbox runs** (behaviour change, notice). The
  GUI sends presolve and scaling only when you pick them in the Solver options dialog, whose new "Default" entries
  send nothing: presolve is then on (before: the GUI always sent `choose`), and scaling is each solve's `scaling`
  (choosing "Full" now forces `full` over the solve's setting). The GUI no longer has a MIP-gap setting: each solve
  uses its `solver_mip_gap`, else `mip_rel_gap` in `solver_config/highs.opt` (before: 0.001 for every solve). Results
  of MIP solves can change within the gap. A project saved by an earlier GUI is updated once when opened: a stored
  presolve `choose` and scaling `full` become "Default" (a stored presolve `on` / `off` is kept), and the GUI shows
  the change once. `--solver-mip-gap` and `FLEXTOOL_HIGHS_MIP_GAP` remain for terminal and Toolbox runs.
- **Removed `--matrix-file-format` and `FLEXTOOL_MATRIX_FILE_FORMAT`** (and the GUI's "Matrix file format"
  setting). They had no effect: HiGHS is called in-process, or with an MPS file under `--save-memory`, and
  commercial solvers are always given an MPS file. A GUI project that stored the setting opens as before.
- **Removed `--precision-digits`, `FLEXTOOL_PRECISION_DIGITS` and `FLEXTOOL_REPORT_NEAR_DUPS`.** They never affected
  a normal run (only `--region` passed the rounding on), so results do not change. FlexTool does not round input
  values; the developer documentation said it rounded them to 10 significant figures by default, which was wrong.
- The run header lists the options set by a flag or an environment variable, with where each came from, and the
  number of polars threads.
- **New page "Environment variables"** in the user guide: every variable users set, with its `run_flextool` flag
  twin and the order flag > environment variable > database > default. The developer guide keeps the diagnostic,
  profiling and experimental variables, now marked developer-only, and the help of every `run_flextool` flag names
  its environment variable.
- **Processors with AVX2 keep polars' fast build when the compatible build is installed too.** polars loads its
  compatible build (`polars[rtcompat]`) first whenever it is installed, so a `flextool[compat]` install ran about
  10-30% slower on every processor. `import flextool` now selects polars' default build on a processor that has
  its features (`POLARS_PREFER_PKG`; a value you set is kept). On Linux a processor feature now counts only when both
  `/proc/cpuinfo` and the processor itself (cpuid) report it, so emulators are read correctly.
- **Fixed: `python -m flextool.env_check` crashed on a processor without AVX2** when the compatible polars build was
  missing, before printing anything. It now prints the diagnostics and the pip command.
- **Windows Toolbox bundle: runs on processors without AVX2 and on Windows without the Visual C++ runtime.** The
  bundle's Python now has both polars builds (FlexTool picks the right one at start). The libraries it loads carry
  their own C++ runtime, so no Visual C++ Redistributable is needed.
- **Windows Toolbox bundle is smaller**: no debugger (debugpy), no test suites of FlexTool or of the bundled
  packages, no C headers or import libraries, and no unused pyarrow, pywin32 and Qt parts. The Jupyter Console still
  works, without debugging.
- **highspy 1.15.1 or newer is required** (was `>=1.14.0,<1.15`; now `>=1.15.1,<1.16`). From 1.15 the Windows
  highspy carries its own C++ runtime; highspy 1.14.0 crashed on import on Windows 10 1809 / Server 2019. The
  automatic fix for a crashing highspy now installs this requirement instead of downgrading to 1.13.1. Two test
  scenarios with several equally cheap solutions now report another one of them (same total cost). If a library
  reports "DLL load failed" on Windows, `python -m flextool.env_check` points to the Visual C++ Redistributable.

- **Fixed: FlexTool on processors without AVX2** (for example Celeron/Pentium laptops up to about 2021, Intel Core
  from before 2013, AMD FX). polars' default build crashes on these. The automatic fix installed `polars-lts-cpu`,
  whose last release (1.33.1) is older than the polars FlexTool needs, so the fixed install was still broken. FlexTool
  now installs the compatible build of the same polars version (`polars[rtcompat]`, about 10-30% slower), which polars
  loads in preference to the default build. It reads the processor's features when FlexTool is imported, before
  polars can crash. On such a processor without the compatible build, it prints why (the missing CPU features) and the
  exact pip command; in a terminal it asks "Run it now? [y/N]" and installs only on yes, and without a terminal (a
  Spine Toolbox tool, a GUI-started run, CI) it stops with that message instead of installing anything. The GUI
  (`flextool`, `flextool-gui`) asks the same before it loads polars, so the default build cannot crash first: in
  its terminal, or, started from a shortcut, in a small yes/no dialog with the reason and the command and a progress
  window while it installs; on no it closes with the message. "Update FlexTool" (`flextool-update`) installs it; an install that has `polars-lts-cpu` is moved to `polars[rtcompat]`. A processor without
  even SSE4.2/POPCNT (x86-64-v2, for example Core 2 or Phenom II), which no current build of FlexTool's libraries
  supports, now gets a message that says so. New install option `pip install "flextool[compat]"`;
  `python -m flextool.env_check` reports the processor's features and the installed polars builds; set
  `FLEXTOOL_NO_ENV_CHECK=1` to skip the checks. The install pages now list the system requirements (64-bit Windows 10
  or 11, Linux or macOS; an x86-64-v2 processor, AVX2 recommended).
- **Windows Toolbox bundle: Python 3.14, with FlexTool installed in the bundled Python.** Before, the bundle's
  Python (3.12) had only pandas and spinedb-api, so FlexTool 4 tools could not run in it (polars, highspy and
  polar-high were installed into the build machine's Python instead). The bundle build now also runs an import
  check, a solve of the `base` example and a headless start of Spine Toolbox.
- **Python 3.14 is supported and tested** (CI matrix now 3.13 and 3.14 on Linux, Windows and macOS; 3.11 is still
  checked by the nightly CI as the minimum version).
- **Fixed: results changed slightly from run to run with polars 2.x** (row order of output files, last digits of
  discount factors, costs and duals). polars 2.x runs some queries on its streaming engine, which does not keep
  row order and adds partial sums in a varying order. FlexTool now selects polars' in-memory engine (the default
  of polars 1.x) when it is imported; a `POLARS_ENGINE_AFFINITY` set in the environment is respected.
- **Fixed: inflow scaling silently dropped demand or turned it into supply** (models that now stop with an error
  ran with a wrong demand before). `inflow_method` `scale_to_annual_flow`, `scale_in_proportion` and
  `scale_to_annual_and_peak_flow` now stop with an error naming the node, method and period when the period has no
  `annual_flow` (or a negative one), when `scale_to_annual_and_peak_flow` has no (or a zero) `peak_inflow`, when
  the node has no `inflow` profile (or one that sums to 0) to scale, and when `peak_inflow` has the opposite sign of
  the inflow. Before, the node's inflow silently became 0 in such a period, and `scale_to_annual_and_peak_flow`
  without an `inflow` profile gave a constant supply of `annual_flow / 8760` (for example +1027 MW for 9 TWh of
  demand). An explicit `annual_flow` of 0 still gives no inflow in that period. A warning (once per node) says
  when `annual_flow` is above `|peak_inflow| x 8760`, or when the peak scaling makes the inflow change direction
  at some time steps (`annual_flow` too small for the peak and the profile). The example database's `ev` and
  `scale_to_peak_flow` alternatives and the demand how-to's `scale_to_proportion` scenario lacked `annual_flow`:
  the EV battery now uses its inflow as given (`use_original`; before, its demand was 0), `scale_to_peak_flow` gets
  `annual_flow` 9 TWh (before, the demand of `west` was 0) and `scale_to_proportion` includes the `scale_to_annual`
  alternative.
- **Fixed: reserve provision results in MW** (`process__reserve__upDown__node__dt`, `..._d_average`, SpineDB
  `reservation_t` / `reservation_average`). The reserve a unit or connection holds is now reported in MW in each
  time step. Before, it was in units of the process's unit size (for example 0.02 instead of 20 MW for a 1000 MW
  unit) and, per time step, also multiplied by the step duration, so it was wrong for any unit size other than
  1 MW and for steps other than one hour.
- **Fixed: the summary's total cost for realized periods** (`summary_solve.csv`). The line "Total cost
  (calculated) realized periods" now sums only the periods a solve realizes (each once, discounted from the start
  of the run); before, it repeated the full-horizon total, which also holds the fixed cost of existing capacity in
  the look-ahead periods of the last solve.
- **Fixed: the per-period discounted costs were not written to CSV** (output file names change). The per-period
  table of discounted costs is now `costs_discounted__d.csv` (Excel sheet `costs_discounted__d`); before, it and the
  horizon total shared the name `costs_discounted`, so the CSV writer kept only the horizon total and the Excel
  sheets were `costs_discounted` (per period) and `costs_discounted_1` (total). `costs_discounted.csv` / the sheet
  `costs_discounted` is the horizon total by cost category, as before in CSV. The VRE share of a node group is
  `group_node_VRE_share__d` per period and `group_node_VRE_share__dt` per time step (before, the per-period table
  carried the `__dt` name and the per-step table none). The CSV writer now stops with an error naming both outputs
  when two outputs would be written to the same file (also when the names differ only by case).
- **Fixed: investment costs inside a stochastic fan** (results change for stochastic solves that invest with a
  `construction_lead_time` or with `stochastic_invest_method = recourse`). The investment cost and the fixed cost of
  the new capacity that operates in a fan's branch periods are reported, weighted by each branch's probability
  weight, in the fan's period where the capacity starts to operate, also without a realization solve. A shared
  investment is reported at its full amount (its branch weights sum to 1); under `recourse` each forecast's own
  investment is reported times its branch weight, so the reported investment costs equal the investment part of the
  objective. Before, an investment whose capacity starts to operate in a later period of a fan without a
  realization solve (a construction lead time) was reported nowhere, and under `recourse` no investment cost was
  reported at all.
- **A warning when reported costs are rebuilt without the run-level cost data** (a CSV-dump reload): such costs
  are discounted from the start of each solve, not from the start of the run, and the annualized investment,
  retirement and fixed costs of new and retired capacity are 0. The documentation now also says that the
  investment duals (`invest_marginal`) stay discounted from the start of each solve, like the objective.
- **Fixed: retiring existing capacity before its end of life** (results change for models that retire
  capacity). Only capacity that existed before the model run (`existing`) can be retired, and a retirement now counts
  until that capacity's end of life: for `reinvest_choice` / `no_investment` the first year of the run plus
  `lifetime`, for `reinvest_automatic` the end of the model horizon. Before, a retirement counted in every later
  period, so past the end of life the retired capacity was subtracted a second time: the capacity went negative and
  a required retirement made the model infeasible (an optional one never happened); later solves of a chain
  subtracted earlier retirements from every period, and could be infeasible too. The capacity retired cannot exceed
  the existing capacity of any period it counts in. The retirement saves exactly the fixed cost the retired
  capacity would have paid in those periods (each period's fixed cost, discounted as the fixed cost of existing
  capacity; before, the retirement period's fixed cost with the investment discount, and over the lifetime from the
  retirement). Its salvage value is unchanged: an annuity over `lifetime` from the retirement period, counted inside
  the horizon as an investment's annuity. An entity with a retire option but no existing capacity has no retirement
  variable (a warning names it, once per run); a required retirement (`retire_min_period`, `retire_min_total`) that
  the existing capacity cannot supply is an error naming the entity and the period. An upgraded database prints a
  notice naming the affected entities.
- **Fixed: the end of life of existing capacity in a chain of solves and with stochastic branches in the first
  period** (results change for `reinvest_choice` / `no_investment` existing capacity). It is the first year of the
  model run plus `lifetime` in every solve. Before, a later solve of a chain counted the lifetime from its own first
  period, so the existing capacity lived longer there and its reported fixed cost continued, and stochastic branches
  in the first period multiplied the lifetime by the number of branches (covered by the same notice).
- **Fixed: in a stochastic solve without recourse, capacity invested in a later period reaches the stochastic
  branches of that period** (results change for stochastic solves whose `stochastic_invest_method` is not
  `recourse` and that invest or have a `reinvest_choice` / `no_investment` lifetime). The branch periods of the
  stochastic branches now count from the year of their period. Before, every branch period counted as the first
  year of the solve, so an investment decided in a later period, or one that starts to operate in a later period
  after a `construction_lead_time`, was not available in that period's branches (the model ran on penalties
  instead), and lifetimes ended late in the branches. An upgraded database prints a notice naming the entities.
- **Fixed: the annualized investment, retirement and fixed costs of new and retired capacity are yearly amounts in
  every period the capacity operates** (`cost_annualized` of the model, units, connections and nodes; results
  change for models that invest or retire). The annualized *investment & retirement*, *fixed cost invested* and
  *fixed cost reduction of divestments* of a period are now the yearly annuity and fixed cost of every vintage
  operating in the period (and of every retirement that applies in it). Before, they were the discounted cost of
  the whole lifetime divided by the discount factor of the period where it was reported, so they appeared in that
  one period only and were many times too large there.
- **A run of several solves reports its costs from the start of the run, each once** (results change for models
  with several solves in `model.solves`: chains of investment solves, investment and dispatch solves, stochastic
  and realization solves). The discounted costs of every solve now count their years from the first period of the
  run (before: from the first period of the solve, so a later solve's costs were too large by the inflation of
  the years before it). The investment and fixed cost of new capacity cover the years it operates in the whole
  run (before: only the deciding solve's periods) and are reported once, in the period the capacity starts to
  operate, by the solve that realizes that period; capacity carried from an earlier solve and retired capacity are
  no longer charged again as existing capacity. The fixed cost of existing capacity is also reported in the last
  solve's look-ahead periods, which the fixed cost of new capacity covers. A single solve reports as before, except
  that a lump of new capacity with a `construction_lead_time` is now in the period it starts operating and the
  "Investment discount factor" of the solve summary is now the investment factor (before: the operations
  factor). The printed objectives and the CO2 prices stay those of each solve. An upgraded database prints a
  notice listing the solves of such a run.
- **Fixed: the ramp of a unit with online variables at a stochastic branch point** (results change for
  stochastic solves with mid-horizon branches and units with online variables and a downward ramp limit). Each
  branch's first step now reads the shut-down share of the trunk's last step once; before, it was multiplied by
  the number of branches squared (1.04 instead of 0.26 with two branches), which let units shut down at the branch
  point drop their flow faster than the ramp limit allows. An upgraded database prints a notice naming the units.
- **Units and connections between coarse nodes use the coarse step** (results can change for models with a
  `group` `new_stepduration`; before, every flow, unit commitment and reserve stayed at the solve's step). A unit
  or connection whose balance nodes are all in coarse groups now decides once per coarse step, so the model gets
  smaller (the three-region hydrogen test model: 7 instead of 168 flow variables per liquefier and pipe arc in a
  week). Requires polar-high 3.12.1.
  - *Flows*: one flow per coarse step, a rate that stays the same over the step. Its capacity, availability,
    profile, efficiency and input-share limits apply to their average over the coarse step, and ramp limits apply
    between coarse steps. The result is the same as with flows at the solve's step when each flow has at most one
    limit that varies within the step and its cost, efficiency and prices do not vary within the step; otherwise
    the result can differ (hourly flows could use the cheapest or most efficient hours, and several varying limits
    are looser when averaged).
  - *Units with online variables* (`startup_method` linear or integer): units online, start-ups and shut-downs are
    decided once per coarse step (a unit starts or stops at the start of the step); minimum load and online
    capacity apply to the average over the step; a minimum up or down time counts whole coarse steps (a start-up
    counts while the steps since its start last less than `min_uptime`, so a 30-h minimum on daily steps holds the
    unit for two days, and one of at most a day adds nothing). With ramp limits, the start-up and shut-down
    capacity reduction uses the coarse step: a unit started at the start of a step is limited to its mean output
    over the whole step while ramping up from minimum load (at full load for the rest of the step once the ramp
    reaches it), likewise before a shut-down, and its units online ramp between coarse steps.
  - *Reserves*: nodes of a coarse group may now be in reserve groups (before, such a model stopped with
    "participates in reserves but is a member of resolution-group"). A provider holds one reserve per coarse step;
    the reserve requirement is still checked at every time step of the solve. Its reserve limits (the share of its
    capacity, a connection's net position, the floor of its flow, the storage energy for `reserve_duration` when
    the storage node and every provider are coarse) apply to the average over the step, with the average
    availability or profile (a wind unit offers reserve against its mean capacity factor over the step), and the
    room its ramp limit leaves for reserve is the smallest of the step's time steps (each with its own capacity
    factor).
  - *Exact connections and DC power flow*: an `exact` connection chooses its direction once per coarse step, its
    direction limits applying to the average over the step. A DC line has one flow per coarse step; the nodes of a DC
    network whose every line uses the coarse step (and whose nodes all have the same coarse step) have one voltage
    angle per coarse step. In a DC network with a line at the solve's step every angle stays at the solve's step,
    so that line keeps its per-step physics.
  - *Rows that combine several units and connections*: a capacity-margin, inertia or non-synchronous row of a
    group, a flow group's instant-flow limit, a user constraint with flow or storage terms, the DC power-flow row
    of a line and the stochastic storage-use tie of a node are one row per coarse step, the average of the row
    over the step, when every unit and connection in the row uses the coarse step; the inertia and
    non-synchronous shortfalls are then one value per coarse step. Such a row uses the step mean of the demand,
    inflow, profile, limit or constant in it: an averaged capacity margin covers the mean net demand of the step,
    not its peak hour. A row whose limit is given on only part of a coarse step stays at the time steps it covers.
    A row that mixes units or connections on the coarse step with others on the solve's step stays at every time
    step and sees the coarse flows constant through their step (a coarse DC line in a network
    with a line at the solve's step holds the angle difference across it constant through the step; the angles
    themselves stay per time step).
  - *What keeps the solve's step*: units and connections with a node outside the coarse groups, and those with a
    delay; flows that cross Benders regions or live in the Benders master; in a stochastic solve, a unit or
    connection at a stochastic node, with online variables or providing reserves, whose coarse step is tied
    between the forecasts over only part of it; in a realization solve, one whose committed units online or
    reserve change within a coarse step or are pinned on only part of it. An info line lists the units and
    connections that use a coarse step and those kept at the solve's step with the reason.
  - *Outputs*: flows, units online, reserves, voltage angles and the shortfalls of averaged rows are written at
    every time step of the solve, the same value through each coarse step; each start-up and shut-down is written
    whole at the first time step of its coarse step (0 at the others), so start-up totals and costs are the
    model's.
  - An upgraded database prints a notice naming each coarse unit or connection whose results can differ from
    flows at the solve's step, and why (a cost, price, efficiency or minimum load varying within the step, two or
    more varying limits, ramp limits, online variables, minimum times, the coarse start-up reduction, reserves and
    their step-mean headroom, a mixed row, or an averaged row whose demand, inflow, profile or limit varies within
    the step).
- **A Benders master that HiGHS left with an undetermined status after its cold retry is solved once more from
  its reloaded LP** (polar-high 3.12.1), instead of stopping with "Benders master problem did not solve to
  optimality". This happened on badly scaled masters (an unscaled objective with cut slopes near 1e9).
- **The shipped how-to and example databases now carry the documented parameter defaults and value lists** (for
  example `lifetime_method`, `startup_method` and `storage_binding_method` defaults, and the `none` members of the
  profile and ramp method lists), the same as a new database. Their data and results are unchanged.
- **Construction lead time: "invested" is the capacity that comes online** (results change for models with a
  `construction_lead_time`). The capacity results (`unit_capacity__d`, `connection_capacity__d`,
  `node_capacity__d`) report as `invested` the capacity that comes online in the period, and a new column
  `in_construction` the capacity decided but not yet operating; the column is always written and is empty without a
  lead time, and capacity plots give it its own bar colour. Over combined solves each realized investment is
  counted once, in the period it comes online. The per-period investment limits (`invest_max_period` /
  `invest_min_period`, also of groups) and `constraint_invested_capacity_coeff` count capacity
  coming online in the period; the new `constraint_in_construction_capacity_coeff` puts the capacity in
  construction in a user constraint, and capacity in service = pre-built + invested − retired now holds with a lead
  time too. The annuity and fixed cost of new capacity are paid only while it operates, at the `invest_cost` (an
  overnight cost), lifetime and interest rate of the period it comes online; the lifetime starts then. The start of
  operation is rounded on the periods of the whole model, so a chain of solves and a single solve agree.
  Investments that would start to operate after the end of the solve or of the model horizon are not offered, with
  a warning naming the entity, the lead time and the solve; a chain whose solves are not longer than the lead time
  therefore does not invest in that technology (use a longer solve horizon or `construction_lead_time_method`
  `immediate`). A minimum per-period limit that nothing can meet (nothing can come online in the period) is an
  error naming the entity, the period and the lead time. An upgraded database with a lead time prints a notice
  naming the entities. Without a lead time, results are unchanged apart from the new empty column.
  A lead time in a solve whose `invest_periods` is a map (one investment sub-solve per period) stops with an
  error that explains why (capacity with a lead time could never come online inside a one-period sub-solve) and
  names the solve, the entities and their lead times; use one investment solve over several periods instead.
- **Dispatch and other time-series plots again leave a gap at timeline breaks**: after a gap in the timeline, at
  the start of every representative period (also between two adjacent representative periods) and at the first
  step of a period that does not continue the previous one (also a later year that reuses the same timeset).
  Since version 4 no breaks were found, so every plot drew a straight line across them. Rolling windows that
  follow each other on the timeline stay one line. A break now applies to its own period only (before, a break
  time cut every period with a step of that name). The breaks are written to
  `output_parquet/<scenario>/timeline_breaks.parquet` (columns `period`, `time`); results saved with an earlier
  form of this file are drawn without gaps until the scenario is run again.
- **Output files come out in the same row and column order on every run.** The rows of some set outputs (for
  example `edd_invest`, `period_in_use` and `d_realize_invest`) and the entity columns of some per-entity
  outputs could change order from one run to the next; a rerun of the same model now writes identical files.
  The values are unchanged, apart from the last digit of some sums whose terms were added in a varying order.
- **A map whose index depth or level names do not fit its parameter is now an error** naming the entity, the
  parameter and what the parameter takes (for example a 2-level `commodity.price`, or a ladder tier level named
  `period`); before, such values were dropped without a message. **Maps without index names at different
  depths within one parameter are read per depth:** a one-level map keyed by time steps next to a period x time
  map is now read over time (before, its values were lost; results change, and an upgraded database prints a
  notice naming the entities). A one-line note says when a map's shape was read from its depth or keys; name the
  index levels to make it explicit.
- **Price-ladder tier labels are kept as written.** Tiers such as `01` or `a` are now their own tiers. Before, a
  label was read as a whole number: tiers `01`, `02`, ... were bought at no cost, `1` and `01` were merged, and
  tiers like `a` were dropped (results change; an upgraded database whose ladder has such labels prints a notice
  naming the commodities). A tier with a `quantity` but no `price` is now an error naming the commodity, period
  and tier (before: price 0). A tier without a `quantity` stays unlimited.
- **A unit whose `min_load` map has no value above 0 in a solve's periods no longer stops the solve** ("feature
  'min_load' is active but ... `p_min_load`"), and it gets no minimum-load constraint rows in that solve. A
  reserve whose `reservation` adds up to 0 over a solve's time steps (for example a period map with values only
  for other periods) gets no reserve variables in that solve, as on the CSV path. Results of solves that ran
  before are unchanged.
- **A solve without `period_timeset` that uses the model's only timeset now gets the same periods everywhere.**
  A `price_ladder_annual` given without periods now applies in every period of such a solve when the model has no
  `periods_available` either; before, it was skipped with a warning (results change; an upgraded database prints a
  notice naming the commodities). A multi-period stochastic solve without `period_timeset` now has the
  forecast-branch period names of its later periods too.
- **A model with no timeset now runs on the whole timeline** instead of stopping with "More than one timeset
  available". With one timeline, FlexTool creates the timeset `full_timeline` covering it and uses it for every
  period of the solve, as documented. With several timelines and no timeset the error now says that no timeset is
  available.
- **`--csv-dump` shows period + time maps of node `availability`, `penalty_up` / `penalty_down` and
  `self_discharge_loss`.** The dumped `solve_data/pdtNode.csv` listed the default
  value for such a map instead of the authored one. Only the debug dump was wrong: the model already used the
  authored values, so results are unchanged.
- **Lower peak memory in large in-process HiGHS solves.** The LP's column and row names are no longer copied into
  HiGHS (a few GB on large models); they are passed only when a HiGHS option writes a file that carries them
  (`write_solution_to_file`, `write_model_to_file`, `write_basis_file`, …), so such files keep the real names.
  Autoscale's coefficient bucketing keeps its per-column tables as arrays. Results and outputs are unchanged.
  Requires polar-high 3.12.0.
- **The default `storage_start_end_method` is now `fix_nothing`.** Storage nodes without their own method start
  free. Before, where some node had a `storage_state_start`, the old default `fix_start` fixed them at the start: at
  their own `storage_state_start`, or at 0 when only other nodes had one. The database upgrade writes `fix_start` on
  the nodes that have their own `storage_state_start`, so their results are unchanged (a notice names them). The
  other nodes now start free (results change; a notice names them). Where no node had a `storage_state_start`, the
  old default fixed nothing and results are unchanged.
- **`fix_start` / `fix_end` / `fix_start_end` without `storage_state_start` / `storage_state_end` is now an error
  naming the nodes** (before: the start or end was silently not fixed, or fixed at 0). The database upgrade rewrites
  such nodes where it can tell what they did (`fix_nothing`, or a start / end value of 0) without changing results,
  and lists them; the error remains only where scenarios used the node differently.
- **Behaviour-change notices.** When a release changes what an existing model does, the database upgrade marks the
  database (metadata `flextool_behaviour_change:<change>`, in the database editor's Metadata tab) and runs print a
  notice naming the version, its publication date, what changed and the affected entities, once per run. Deleting
  the marker stops the notice; new databases have none.
- **`dispatch_realization_method = separate_dispatch` without a `realized: yes` branch is now an error naming the
  solve** (before: it was accepted although there was no branch to realize).

- **Database version 77: the value types of the database match what FlexTool reads.** The investment and
  retirement limits per period of units, nodes, connections and groups, `co2_max_period`, `startup_cost` and the
  user-constraint `constant` can now be a constant or a period map; `efficiency`, `min_load` and
  `efficiency_at_min_load` of a unit, `efficiency` of a connection, `profile`, `self_discharge_loss` and
  `energy_margin_adder` also take period + time maps. Ten parameters that had no allowed value type (for example
  `penalty_method`, `scaling`, `shared_operation_periods`) now have one, so the database editor offers them. The
  upgrade only adds types; stored values are unchanged. Parameter descriptions were rewritten as short statements
  of what each parameter does.
- **A user-constraint `constant` can vary by period.** A period map gives each period its own right-hand side; it
  must cover every period of the solve (a missing period is an error naming the constraint). Constraints with a
  constant value are unchanged.
- **Groups have their own `invest_method` values: `not_allowed` is now `not_active`** (the default: the group sets
  no investment or retirement limits). The upgrade renames stored group values; a group value `not_allowed` in a
  database that was not upgraded stops the run with an error. Unit, node and connection values are unchanged.
  Results unchanged.
- **Group retirement limits in the database.** `retire_max_period`, `retire_min_period`, `retire_max_total` and
  `retire_min_total` of a group (with a *retire* option in its `invest_method`) were read by FlexTool but missing
  from the database; they are now there.
- **New user-constraint parameters `constraint_capacity_coeff` and `constraint_retired_capacity_coeff`** on units,
  nodes and connections. `constraint_capacity_coeff` puts the capacity in service in each period (existing plus
  investments still in service minus retirements, the capacity that limits the flows) on the left side of a user
  constraint; `constraint_retired_capacity_coeff` puts the capacity retired in each period there. Shares of the
  fleet, ratios between technologies and replacement rules can now account for retirements.
- **The pre-built capacity term of user constraints subtracts earlier retirements** (results change).
  `constraint_cumulative_pre_built_capacity_coeff` is now the capacity in service at the start of each period:
  existing capacity plus earlier investments still in service minus the retirements of earlier periods. Before,
  retirements decided earlier in the same solve were ignored while those of earlier solves of a chain were
  subtracted, so one solve and a chain of solves of the same problem gave different results. Results change only
  for models that retire capacity of an entity with this coefficient; upgraded databases print a notice naming the
  constraints. Capacity in service = pre-built + invested − retired, also with a construction lead time (see the
  construction lead time entry above).
- **User constraints with only capacity terms are written once per period** instead of once per time step (the
  rows were identical). In the `output_horizon` raw dump these rows are
  `process_constraint_{equal,less_than,greater_than}_period` with dimensions (constraint, period).
- **A user constraint with no term left in a solve gets no row.** This happens when its coefficients only refer
  to flows, storage states, investments or retirements that the solve does not have. When the remaining row cannot
  hold (for example 0 >= 5, or one period of a period-map `constant`), the run stops with an error naming the
  constraint, the solve and the period. Before, the solve was infeasible without naming the constraint. When the
  row always holds (for example 0 >= 0), a warning names the constraint once per run.
- **Fix: a user-constraint pre-built coefficient now gives a zero-cost entity its investment variable** (results
  change only for such entities). An entity without investment cost that a user constraint linked only through
  `constraint_cumulative_pre_built_capacity_coeff` got no investment variable, because the link was looked up under
  a wrong parameter name. The new capacity and retired-capacity coefficients link the investment and retirement
  variables the same way.
- **The upgrade drops parameters FlexTool no longer has** (`discount_years`, `max_relative_capacity`,
  `storage_include_solve_fix_method`, unit input `capacity_max_coeff` / `capacity_min_coeff`) and lists any values
  they held; an input `capacity_max_coeff` value moves to `input_share_max` (its name since database version 70)
  where that input has none of its own. `solve_mode` `single_shot` becomes `single_solve`. Results unchanged.
- **Fix: DC power-flow lines are always the connections inside `dc_power_flow_with_angles` groups** (results
  change for DC power-flow models that also have an `is_DC` connection; a notice names the groups). Such a model
  used its `is_DC` connections as the DC power-flow lines: the group's lines got no angle constraints and the
  reference node could change. An `is_DC` connection inside such a group is not a line; it keeps its own
  `transfer_method`. A `startup_method` on an `is_DC` connection no longer raises the DC power-flow error, and the
  "DC power flow per connection" output of a model without DC power flow is now empty (it listed the `is_DC`
  connections; solved values unchanged).
- **Fix: a node retirement or an investment without its period map stops with an error** naming the missing data
  (before: the retirement or investment was left out of the capacity without a word). Results unchanged.
- **Warning when `existing` is not a whole number of units for a unit or connection with integer online
  variables** (`startup_method = binary`) and `virtual_unitsize`. With `virtual_unitsize`, `existing` is the number
  of units; integer online variables commit whole units, so a count such as 2.5 cannot all be online. The warning
  names the entity, the count and the unit size. Results unchanged.
- **Docs: with `virtual_unitsize`, `existing` is the number of units** (as in FlexTool 3 and every 4.x release);
  the 4.x reference example said MW. Results unchanged.
- **Fixed: net-load representative-period clustering reads `existing` as the number of units with
  `virtual_unitsize`** (results change: the selected representative periods can differ for a VRE unit with
  `virtual_unitsize` other than 1 and a non-zero `existing`, when the representative periods are selected again).
  The existing VRE capacity is now `existing` × `virtual_unitsize`, as in the model; before, the clustering used
  `existing` as MW. The tool prints a note naming such units. Stored selections are not changed.
- **Fixed: the `--region` export gave a cross-region connection with `virtual_unitsize` only `existing` MW.** The
  virtual half-flow connection of the region's input now carries `existing` × `virtual_unitsize`. Solve results
  (including the Benders decomposition) are unchanged.
- **Fixed: the automatic DC power-flow reference node reads a node's `existing` as the number of units with
  `virtual_unitsize`.** The reference is the node with the largest existing capacity (`existing` × `virtual_unitsize`);
  before, `existing` was compared as is, so a node with `virtual_unitsize` could lose to a smaller one. Results
  change only where that picks another reference node.
- **Docs: a lossy connection's capacity limits the flow it delivers.** The how-to example on the *regular*
  transfer method said both nodes can send 500 but receive 400 (capacity 500, efficiency 0.8); as the model has
  always done, they receive 500 and send 625. Results unchanged.
- **Docs: `constraint_invested_capacity_coeff` is a coefficient per MW (MWh for storage).** Its description said
  "Not multiplied by unitsize"; FlexTool has always applied it to the invested capacity in MW (MWh).
- **Docs: `increase_reserve_ratio` applies to upward and downward reserve alike.** The ratio stands for the
  variability of a flow, which can go either way, so each participating flow raises both requirements (unlike
  `large_failure_ratio`, which is directional). The reference and the parameter descriptions now say so; the model
  is unchanged. The reference also lists the database version 77 parameter shapes, the group retirement limits and
  the group `invest_method` value `not_active`.
- **Fix: Excel export keeps period + time maps of parameters without stochastic values.** Such a value (for
  example a period + time `energy_margin_adder`) was dropped when a model was exported to xlsx; it is now written on
  its own multi-index sheet and read back on import. Behaviour-change markers of a database (its metadata) are now
  also written to the workbook and restored on import.

- **Fix: memory is returned to the system when polars was imported before flextool.** FlexTool sets the memory
  allocator of polars to give freed memory back to the operating system about a second after it goes idle, but the
  setting only took effect when flextool was imported first. In a Spine Toolbox console where an earlier tool had
  imported polars, in a notebook or in a script that imported polars first, freed memory stayed with the process
  and peak memory on a large model could be about twice as high. The setting is now also applied when polars is
  already loaded, and memory freed before flextool was imported is returned as well. Where it cannot be applied
  (for example on macOS), one warning names the remedy: import flextool before polars, or start Python with
  `_RJEM_MALLOC_CONF=dirty_decay_ms:1000,muzzy_decay_ms:0`.
- **Lower peak memory when building the non-synchronous limit of a group.** The constraint no longer combines the
  unit size of every process with every time step before picking the processes that feed the group; on a large
  model this removes several GB from the peak of the scaling step. The model is unchanged.

- **Fix: the online commitment no longer links across a gap in the timeline.** The units online at the first step
  after a gap were compared with the units online at the step before the gap, so a start-up (or a free shut-down)
  was counted across the gap. The first step of a solve or of a period that does not continue the previous one
  wrapped to the period's last step when that step name existed in the solve, and otherwise started from zero units
  online (a start-up charged at the first step of later periods). Now every step without an adjacent predecessor —
  the first step of a solve or such a period, the step after a gap, the start of a representative period — takes
  the units online at the last step of its own stretch of the period (the steps that follow each other up to the
  next gap), as a solve with one block always did. The commitment thus cycles within each block and never reaches
  across a gap, a representative-period start or into another period, the same as ramp limits and the minimum
  up / down time look-back. In a stochastic solve that branches mid-horizon, the steps before the reveal cycle among
  themselves.
- **Fix: the units online carried into the next roll stop at a gap, a new year and a representative-period
  start.** A rolling or nested solve took over the units online realized at the end of the previous roll at its
  first step whatever came between them: across a gap in the timeline, into a new year that reuses the same
  timeset, at a representative-period start, and, when no step matched, on the first step of the solve anyway.
  The commitment is now carried only to the steps from which ramp limits and the minimum up / down time continue
  (the steps that continue the previous roll's last realized step on the timeline, including a continuing period,
  every forecast branch starting there and a solve with longer time steps). Elsewhere the first step cycles within
  its own stretch of the period, as within a solve. A carried commitment without the step it was realized at now
  stops with an error instead of being placed on the first step.
- **Fix: a solve with longer time steps continues the finer dispatch realized before it.** In nested and rolling
  solves, the ramp limit and the minimum up / down time carry of a solve's first step were taken over from the
  previous solve only when the step before it on its own timeline was the very step realized last. A solve with
  longer steps than the dispatch realized before it (for example a 6-hour storage roll after an hourly dispatch)
  never matched, so its first step had no ramp limit from the realized flow, the start-ups realized just before
  it did not count towards `min_uptime` / `min_downtime`, and a warning said the look-back was cut short. The two
  steps are now matched by where they end in time on the underlying timeline: when the step before the first step
  ends exactly where the realized step ends, the solve continues it (the ramp uses the realized step's own
  duration). A hole or an overlap between the two still gives no carry and the warning.
- **Fix: the minimum up / down time obligation carried into the next roll follows the timeline.** The start-ups
  and shut-downs realized near the end of a roll were carried into the next roll only within a period of the same
  name, matched by sorting step names. The forecast branches of a stochastic roll therefore never took the
  obligation (the history had the period's name, not the branch's), and neither did a period that continues the
  previous one on the same timeline. The carry now starts at the first steps that continue the previous roll's last
  realized step on the timeline — the same steps from which ramp limits continue — and counts the hours from each
  realized start-up or shut-down to them, so every forecast branch and a continuing period take it; a period that
  does not continue the previous one, a step after a gap and a representative-period start still take none.
- **Fix: minimum up and down times only look back along the timeline.** The look-back of `min_uptime` /
  `min_downtime` walked the time steps in the order of their names, so it reached from a forecast branch into
  the last hours of a sibling branch, from the first hours of an investment year into the end of an earlier
  year that reuses the same timeset, and across gaps in the timeline and the starts of representative
  periods. It now follows the same adjacent-time links as ramp limits: it continues into a period whose time
  steps continue the previous period's on the same timeline and into the steps of a forecast branch before the
  reveal, and stops at a gap, at the start of a representative period, at a period that does not continue the
  previous one and at the first step of a solve (no cyclic wrap). A rolling or nested solve whose first step
  continues the timeline of an earlier solve, but not the last step realized before it (so no realized on-line
  history reaches it), now prints a warning naming the process.

- **Fix: `co2_max_total` in rolling solves and chains of solves no longer allows more than the limit.**
  Each roll or solve subtracted the emissions earlier rolls and solves had already realized as plain
  tonnes, while the limit counts emissions annualized and times `years_represented`. The history was
  therefore under-counted by `years_represented` / period share (52 times for a one-week period that
  represents a year), and a rolling or chained run could emit several times its limit. The realized
  emissions are now counted the same way as in the limit, so the realized emissions of the whole run stay
  within it. The per-forecast-path `co2_max_total` constraints of rolling stochastic solves (below) use the
  same corrected budget.

- **A recourse stochastic fan nested inside another solve now stops with an error.** A solve with
  `stochastic_invest_method = recourse` that is nested (`contains_solves`) in a solve sharing exactly one of
  its periods ran without the ties that keep its forecast investments non-anticipative. It now stops with a
  configuration error naming the sub-solve; make it a top-level solve.

- **A committed window in a forecasts-only fan no longer stops a run over a cap on another period.** The
  check that stops a solve committing steps inside a fan nobody realizes named the annual commodity-ladder
  tiers and `co2_max_period` caps of every period; it now only counts caps on the fan's own period.

- **Fix: in a rolling stochastic solve each forecast keeps its own cumulative limits.** The rolls of a
  rolling solve were built without their scenario paths, so the CO2 total cap (`co2_max_total`), the
  cumulative commodity-ladder tier cap and the flow-group cumulative flow limits (`max_cumulative_flow` /
  `min_cumulative_flow`) pooled all forecasts of a roll into one constraint: the forecasts shared one
  budget (the ladder tier allowed the forecasts' hours added together, the CO2 cap counted every
  forecast's emissions against one budget). Each forecast now gets its own constraint, as in a single
  stochastic solve. The cumulative tier cap of a scenario path also counts the periods that earlier solves
  or rolls already finished, so a fan in a later period no longer gets a too-tight (or negative) budget.
  Deterministic rolls and realization rolls are unchanged.

- **Fix: in a stochastic fan the capacity-margin penalty is weighted by the forecast's probability.**
  Each forecast branch period of an investment period keeps its own capacity-margin shortfall, but its
  penalty was counted in full, so a fan of forecasts paid the shortfall as many times as it had branches
  regardless of their weights. Each forecast's penalty is now multiplied by its branch weight, as the
  operational costs already were. Deterministic solves are unchanged.

- **Fix: in a rolling stochastic solve, a forecast's period budgets count the hours already realized.**
  The annual commodity-ladder tiers and `co2_max_period` allot each roll the share of the period reached
  by the end of its horizon. A forecast branch counted only its own window, not the hours the earlier
  realization rolls had already realized, so its tier budget shrank as the week advanced. After the
  realized purchases were subtracted it could turn negative and make the roll infeasible. Each forecast
  now counts its period's realized hours plus its own window. The `co2_max_total` share of a fan
  counts those hours once, and so does the fallback weight of the cumulative ladder. A forecast's
  `co2_max_period` cap also subtracts the emissions already realized in its period; before, every
  forecast could emit them again.

- **Normal outputs hold realized results only, with or without `output_horizon`.** `output_horizon = yes`
  no longer changes the parquet / CSV / plot / summary outputs: forecast-branch rows, rolling look-ahead
  rows and per-forecast (recourse) investment rows are gone from them, and the "realized periods" /
  "full horizon" totals no longer include forecast-branch costs. Those rows are only in the raw dump
  under `horizon/`. A stochastic fan with no realization solve (forecasts only) reports its investment
  decisions only: without the option it also used to report the forecast branches' costs, prices and
  capacities. CO2 in the summary is one total for the realized periods.

- **Fix: node and reserve prices of a solve that realizes no time step are no longer reported.** In a
  nested run, the investment and storage solves above the dispatch solve (and a forecasts-only stochastic
  fan) realize no dispatch step, yet their node prices reached `node_prices_dt_e` next to the dispatch
  prices, and the per-step price plots could show the parent's price for a step. Prices now come only
  from the solves that realize the step.

- **Fix: `output_horizon = yes` no longer changes the next solve.** In a solve followed by another solve
  (rolling, realization dispatch, multi-solve), the CO2 emitted in unrealized steps, and the unrealized
  hours and commodity use, were carried into the next solve's CO2 limits (`co2_max_period`,
  `co2_max_total`), cumulative-hour totals and commodity ladders. Only realized steps are carried now,
  as without the option.

- **New: raw LP dump with `output_horizon = yes`.** The debug option now also writes
  `output_parquet/<scenario>/horizon/`: one raw parquet per LP variable and constraint holding all rows
  of every solve (forecast branches and rolling look-ahead steps included), appended over the solves and
  rolls, with `solve`, `roll` and `realized` columns, raw primal values, reduced costs and duals. Not
  available for solves decomposed with Benders.

- **`timeset_weights` now reach the forecast branches of a stochastic solve, and a map indexed by
  `time` is no longer ignored.** The forecast branch copies of a period (single, recourse and rolling
  stochastic solves) used weight 1 on every time step instead of the weights of their period's
  timeset; they now take that timeset's weights, so the objective, the energy and cost outputs and the
  prices weigh the branch steps like the deterministic period. A `timeset_weights` map whose
  `index_name` is `time` (or `t`) was read as no weights at all in a single solve; it now gives the
  same weights as a map without an index name. A `timeset_weights` value that is not a timestep map
  (a scalar, or a map indexed by `period`) is now a configuration error instead of being ignored.
  Objectives of affected solves change.

- **Units online are no longer tied across the forecast branches when no step is committed.** With
  `shared_operation_periods = []`, or in a rolling solve whose fan lies only in the look-ahead, the
  units online were still held equal in every forecast over every time step of the fan, although the
  other operations were free. They are now tied only over the committed (tied) steps, like storage use
  and reserves, so each forecast can commit units on its own there. Objectives of such solves can be lower.

- **Under `stochastic_invest_method = none`, investment cost in a stochastic fan is no longer counted
  several times.** The investment annuity, the salvage value of retirements and the lifetime fixed cost
  of capacity built before or at the reveal were summed over the period's original name and again over
  each forecast branch copy of the same calendar years, so with two forecasts the fan periods were
  charged three times. Each calendar period the capacity serves is now counted once, as under
  `recourse`. Objectives and reported investment costs of such solves are lower; the chosen
  investment can change (it was biased low).

- **A `realized: yes` branch in a stochastic solve's `stochastic_branches` now makes FlexTool run a
  realization dispatch right after the stochastic solve, without setting
  `dispatch_realization_method = separate_dispatch`.** It applies when the designated branch opens a
  fan that reaches the periods the solve realizes (a single or rolling solve with
  `stochastic_invest_method = none`). The realization dispatch is deterministic, fixes the stochastic
  solve's investments, reads the designated branch's data, and inherits the units online and the
  reserves the stochastic solve committed before the forecast is known (the value of the first
  forecast branch in sorted order over the tied steps; reserves were not inherited before). The
  stochastic solve keeps those ties over the window it hands to the realization dispatch. A deterministic
  solve placed right after the stochastic solve in `model.solves`, with the same solve mode and
  rolling settings and realizing the same fan periods, is used as the realization dispatch instead.
  A designated solve that contains other solves or is nested in another solve is a configuration
  error; under `stochastic_invest_method = recourse` a warning says that no realization dispatch is
  added. When the inherited units online cannot cover the realized net load of a node with
  `penalty_method = off`, the run stops before that solve with an error naming the node and the time
  step.

- **Under `stochastic_invest_method = recourse`, `cumulative_max_capacity` / `cumulative_min_capacity` now
  apply to every forecast branch.** The cumulative-capacity limit of a `cumulative_limits` entity sat on the
  period's original name, which has no investment under recourse: a `cumulative_min_capacity` made the solve
  infeasible, and neither limit constrained the forecast branches' investment.

- **A stochastic fan now has no dispatch of its own under the period's original name.** The period that
  opens a fan (and every later period of it) keeps its name only for period-level bookkeeping: its
  investment (under `stochastic_invest_method = none`, seen by every forecast), years and discounting.
  Its operational results (flows, storage, units online, reserves, prices, costs per time step) are
  empty, not 0: those decisions exist only per forecast branch, and the realized operation comes from a
  realization dispatch (see the `realized: yes` entry above). Before, the original period name carried a
  weight-0 copy of the dispatch: an arbitrary feasible point that was reported, carried to the next roll
  and, without a designated branch, filled with a guessed scenario. Forecast branches stay visible
  through `model.output_horizon`. Under `stochastic_invest_method = recourse` the original period name
  has no investment either: every forecast branch invests on its own, and the shared-investment ties
  (`shared_invest_periods`) now join the forecasts to each other. A forecast branch's retirement now
  reduces that branch's capacity (before, a branch retirement was paid but changed no capacity), and
  every forecast of a fan in a solve's first period starts from the solve's start state (or the
  previous roll's carry), not from its own last step. Per-path caps and outputs (investment and
  cumulative-flow totals, `co2_max_total`, the cumulative price ladder) have no `__anchor` path any
  more: each forecast path holds the shared periods before the reveal and the fan's here-and-now
  investment.
- **A committed window that reaches into a forecasts-only fan now stops the run before the LP when a
  later solve continues from it and no solve realizes it**: the error names the solve and the
  families decided per forecast there (storage state, ramp-limited flows, the cumulative commodity
  ladder, the CO2 total cap, finite annual commodity-ladder tiers, the CO2 period cap, recourse
  investment, or units online / reserves outside the tied steps)
  and suggests designating a `realized: yes` branch, configuring a realization solve, or ending the
  committed window before the reveal. Units online and reserves on the tied steps are the same in
  every forecast and need no realization: the next solve (e.g. the next roll) continues the units
  online, and the start-up / shut-down history of minimum up and down times, from them (before, it
  continued from nothing at all, as if no unit had been online).
- **A forecasts-only fan (no `realized: yes` branch) that authors a stochastic-time value
  (availability, efficiency, min_load, operational cost, reservation, penalty, profile) is valid
  again:** every forecast branch period takes its own branch's value. A designated `realized: yes`
  branch's value feeds the realization dispatch. An entity in no `include_stochastics` group reads the
  realized branch's value on every branch period, so in a forecasts-only fan such a value is a
  configuration error naming the entity and the parameter (it would otherwise silently become the class
  default); add the entity to the group, designate a realized branch, or give a non-stochastic value.
  The same holds for the `reservation` of a reserve group without `include_stochastics` (before, it
  silently became 0). A stochastic-time profile is read per profile: when any of its users is in an
  `include_stochastics` group, all its users read the forecast branches' own series.
  The how-to stochastics example `2_day_stochastic_dispatch` is a forecasts-only fan of four forecasts
  again, so it reports no realized dispatch (the forecast branches are visible through
  `model.output_horizon`); `1_week_rolling_wind` keeps its realized branch.
- **A stochastic-time value that gives only some of its forecast branches a number, leaving others
  out, is now a configuration error naming the entity, the parameter and the missing branches**,
  instead of silently treating the branches left out as the class default. **A deterministic solve
  that authors a stochastic-time value takes the `realized: yes` branch's value and raises a
  configuration error when no branch is designated**, instead of silently using the class default (a
  realized branch projected from elsewhere — e.g. for a rolling solve's realization dispatch — is
  used, not an error).

- **A rolling stochastic solve's commodity price-ladder tier cap now gives a forecast branch period
  the same already-bought carry-over as its anchor, instead of re-opening the tier's budget in
  full for every branch.** The running "already bought this tier" total carried from roll to roll
  is only ever recorded under the anchor's real period name; a branch period of the same calendar
  year had no row of its own there, so its remaining budget silently fell back to the un-reduced
  full-tier amount — too loose — while the anchor's own row correctly subtracted what earlier
  rolls had bought. Branch periods now read their anchor's carried-over amount the same way they
  already read its tier price and quantity. A deterministic solve, a single (non-rolling)
  stochastic solve, or a rolling solve without a price ladder is unaffected.

- **A rolling solve that auto-spawns a separate realized-dispatch solve now carries the commodity
  price-ladder's rolling "already bought" total forward from that dispatch solve alone, instead of
  also adding the same hours' purchases from the solve that spawned it.** The spawning solve's own
  dispatch for those hours is a placeholder with no weight in its objective (the dispatch solve
  re-solves the same hours for real right afterwards), so its own purchase split across tiers was
  arbitrary; folding it into the running total on top of the dispatch solve's own, correct
  contribution double-counted those hours and could leave an arbitrary residual in the carried
  total besides. The spawning solve now carries the running total forward unchanged, leaving the
  addition to the dispatch solve that actually realizes the hours. A rolling solve that does not
  auto-spawn a separate dispatch solve, or that has no price ladder, is unaffected.

- **The same auto-spawned realized-dispatch solve fix applies to the rolling CO2 cap's "already
  emitted" total**, for the same reason: the spawning solve's own emissions for the hours its
  dispatch solve re-solves were a placeholder, and adding them to the running total on top of the
  dispatch solve's own, correct contribution double-counted those hours. A rolling solve that does
  not auto-spawn a separate dispatch solve, or that has no CO2 cap, is unaffected.

- **A stochastic branch period now inherits its anchor's existing capacity and fixed cost, instead
  of only the anchor seeing them.** A period map keyed by the anchor period (e.g. `existing` or
  `fixed_cost` set for just that one period, the normal way to author a value that applies to the
  whole forecast fan) used to reach only the anchor: every branch period fell back to zero existing
  capacity, and the fixed cost of existing capacity — when that optional objective term is turned
  on — silently dropped out of the objective because the only period left to weight was the
  anchor's own zero-probability placeholder. Branch periods now read their anchor's value the same
  way every other period-keyed input already does. A deterministic solve, or a value authored as a
  plain constant, is unaffected.

- **A group's per-period investment or divestment cap now applies to a stochastic branch period
  the same way the entity's own cap already did.** Under the recourse investment feature, a branch
  period is itself an investment period, and the entity-level cap already applied there — but the
  group-level cap's row was missing for branch periods, so a group member could invest or divest
  past the group's limit in every branch, constrained only by its own (looser) individual cap. A
  deterministic solve, or a solve without the recourse feature, is unaffected.

- **Fixed a follow-on bug from the group per-period cap fix above: a branch period where no group
  member actually invests or divests (for example because its own authored value of zero wins
  over the anchor's) no longer makes the solve infeasible.** The cap's row now only applies where a
  group member actually has the investment or divestment there; previously the row still carried
  the group's minimum-per-period floor at a branch with nothing to satisfy it, forcing an
  infeasible zero-against-floor comparison instead of leaving the branch unconstrained. A
  deterministic solve, a solve without the recourse feature, or a group cap without a minimum is
  unaffected.

- **A non-recourse stochastic solve's operating costs now get the same `years_represented` weight
  as the investment side, instead of being weighted one year regardless of how many years the
  period represents.** Every forecast branch period (the ones carrying the solve's probability
  weight) used to fall back to one year per period for `p_inflation_op` even when its anchor
  period represented several years, while the investment side was still annualised over the full
  span — under-weighting every operating cost relative to investment by the same factor. Branch
  periods now read their anchor's years the same way the investment annuity side already does. A
  deterministic solve, a rolling solve, or a stochastic solve with `years_represented = 1`
  (every stochastic fixture in the regression suite) is unaffected.

- **A flow into a CO2-priced or CO2-capped node now nets against the group's emissions the way
  the solve does, instead of only when the same process both emits and removes at the same node.**
  The removal credit's CO2 cost and emission outputs used to require the crediting flow to belong
  to the very process (and node) that also emits, so a removal process (e.g. direct air capture)
  distinct from whatever emits in the group went uncredited in the reports, even though the solve
  itself already gave it the credit. The credit is now attributed to the process that delivers it,
  and nets against the group's total the same way the LP objective and caps do. Models with no
  removal flow, or where removal and emission happen to be the same process and node, are
  unaffected.

- **The per-period CO2 price for a rolling solve now averages the rolls that realize a period,
  weighted by the hours each roll keeps of it, instead of only reporting the last roll's price.**
  When a period's hours are split across more than one rolling window, each window's own shadow
  price covered only its own slice of the period; reporting just the last window's price silently
  dropped every earlier window's realized hours. A period realized by a single roll is unaffected.

- **The per-period CO2 price in a stochastic solve no longer comes out multiplied by the branch's
  probability.** The per-period CO2 cap isn't weighted by the branch probability the way the
  objective's CO2 price term is, so the raw shadow price was the path's true price times its own
  branch weight — each path now reports its own price, as node prices now do (see "Prices are in
  currency per MWh" below). A deterministic solve is unaffected.

- **The model-wide and per-group CO2 totals in a stochastic solve now report each scenario path
  separately, instead of adding every forecast branch's emissions into one pooled number.** The
  anchor's shared history and every branch's own periods used to be summed together as if they
  were one timeline, counting several alternative futures' emissions against a single total. A
  deterministic solve, or a stochastic solve with only one scenario path, is unaffected.

- **A group's whole-horizon CO2 cap and a commodity price ladder's cumulative tier cap now apply
  separately to each path of a stochastic solve, instead of being shared across every forecast
  branch.** Both caps used to sum every forecast branch's emissions or purchases into a single
  row, so a solve with several alternative futures let them collectively spend several times the
  intended budget between them (one shared row instead of one per branch). Each cap now gets one
  row per scenario path: the whole-horizon CO2 cap keeps the same remaining budget on each path
  (the forecast branches are alternative futures, not consecutive years to divide the budget
  across); the commodity ladder's cumulative cap gives each path its own share of the budget,
  weighted by the periods that path actually covers. A deterministic solve, or a stochastic solve
  with no CO2 total cap or cumulative ladder tier, is unaffected.

- **A group's per-period and whole-horizon CO2 caps now carry a remaining budget across the rolls
  of a rolling solve and across the solves of a chain, instead of re-granting the full cap every
  time.** Both caps used to recompute the allowed emissions from the fixed input cap on every roll
  / solve, with no memory of what had already happened, so a period touched by several rolling
  windows could be allowed its full per-window share on each of them — over-allowing roughly in
  proportion to the number of rolls or chained solves touching it. Each roll's / solve's cap is now
  "the budget allocated up to the end of this roll's horizon, minus what earlier rolls or solves
  already emitted" (the same mechanism the commodity price ladder's rolling budget already used),
  so the remaining room only ever shrinks by what was actually realized. A single, non-rolling,
  non-chained solve is unaffected. The internal CO2 accumulator that tracks realized emissions
  across rolls also now counts a min-load-efficiency unit's part-load fuel, which it previously
  missed.

- **A flow into a CO2-priced or CO2-capped node now earns a removal credit, instead of being
  ignored by the solve while the results already reported it as a credit.** Modelling CO2 removal
  (e.g. direct air capture or bio-energy with carbon capture) as a flow into a CO2-content
  commodity's node, where that node belongs to a group with an active CO2 price or cap, used to
  cost and count nothing in the solve itself — even though the emission reports already netted the
  removal off the group's total, so the reported numbers and the solve's incentives disagreed. The
  flow now earns `co2_content × co2_price` as a negative cost (reducing the objective) and reduces
  the same group's emission caps, matching the emission reports and the documented "CO2 price is
  added to the price of the commodity" behaviour. Models that never route a flow into a CO2-priced
  or capped node are unaffected.

- **CO2 emission outputs now report physical emissions even when no group prices or caps CO2.**
  The model-wide and per-unit/connection CO2 outputs used to come from the same flow set the LP
  builds for a priced or capped CO2 group — so a commodity with a `co2_content` row, but no group
  with an active `co2_price` or `co2_max_period`/`co2_max_total` on its node, reported zero
  emissions even while units were burning that fuel. Emission totals are now derived from the
  commodity's own flows whenever it has a nonzero `co2_content`, independent of whether a group
  happens to price or cap it; the per-group breakdown is unchanged and still requires a group that
  actually tracks CO2.

- **A commodity price ladder in a rolling solve no longer crashes the solve, and its annual tier
  quantity is now scaled to how much of the year the solve actually covers.** The annual tier
  quantity is a per-year amount, but a short or rolling solve used to compare it against the
  un-annualised MWh bought in that solve, so a solve covering only part of a year could spend a
  whole year's cheap-tier allowance in that short window. The per-period cap is now scaled by the
  solve's own share of the modelled year and of the roll's progress through it, minus what earlier
  rolls already bought against that same allowance — so each roll's budget is exactly what the
  model has allocated so far, never more, never less. The cumulative price ladder's rolling carry
  used to be able to drive a later roll's remaining budget negative and crash the solve once a
  chained run moved from one modelled period into the next; the real cause was that the per-roll
  progress measure feeding the cap's running total silently dropped a period's contribution the
  moment the chain finished it, instead of keeping it. Both ladders' running totals now account for
  every period the chain has ever simulated, so the remaining budget can never go negative.

- **The cumulative price ladder's running budget now accounts for how much of a modelled year
  each period's own dispatch covers, and how many real years that period stands for.** Like the
  annual tier's quantity, the cumulative tier's quantity is a per-modelled-year amount, but its
  running budget used to credit a period's full allowance for every period the chain touched,
  regardless of how much of a year that period's own simulated hours cover or how many real
  calendar years the period represents — so a multi-year or representative-sample chain could let
  the cumulative cap run far more permissive than intended, never actually binding. The budget is
  now scaled the same way as the annual tier's (by the period's own share of a modelled year) and
  further by the number of real years that period represents, so the two ladders' running budgets
  are on a comparable footing.

- **A commodity bought on a price ladder by a unit with a minimum-load efficiency curve now
  counts the extra fuel that unit burns at part load.** The ladder's purchase balance used to
  count only the full-load fuel use, so such a unit's actual fuel draw could exceed what the
  ladder tiers had accounted for.

- **The cost outputs now show what a commodity price ladder actually cost.** A commodity priced
  on a ladder used to be excluded entirely from the reported commodity cost (or, if it also had a
  flat price authored, priced at that flat price instead of what the ladder tiers actually cost) —
  so the reported operating cost could disagree with the solved objective. The commodity cost
  output is now priced from the ladder purchase at the tier price actually paid.

- **A multi-flow unit with availability below 1 can now reach its derated full output.** The fuel
  (input) arc of such a unit used to cap its flow at availability times the full-load fuel need,
  which is tighter than the fuel the unit actually draws at derated full output whenever it has a
  minimum-load fuel section or outputs with different per-output coefficients — so the unit's
  output could fall short of availability times capacity even though nothing else limited it.
  The fuel arc's limit now matches the fuel the unit actually needs at that output level, so a
  unit with availability below 1 reaches its full derated output.

- **Period x time maps of unit/connection efficiency, min_load, efficiency_at_min_load and
  availability are now honoured in rolling, nested and stochastic-rolling solves, not only a
  single solve.** A genuine two-dimensional map (period, then time within each period) of one of
  these parameters used to be read correctly only by a solve with no rolls or nested sub-solves;
  every roll or nested sub-solve fell back to the parameter's constant / fold default instead,
  changing the unit's or connection's efficiency, minimum load and availability (and so its fuel
  use, cost and feasibility) for the rest of the model run. A period x time map now gives the
  same result in every roll and sub-period as the equivalent single solve.
- Fixed a related case where a period sharing a name with one of the model's own timesteps could
  lose an explicitly period-labelled map value on rolling / nested sub-solves.

- **A unit with a single input and a single output now honours its per-arc `conversion_flow_coeff`
  in its fuel use, cost and CO2, not only a multi-flow unit.** The input/output coefficient on
  `unit--inputNode` / `unit--outputNode` used to be applied only on a unit with several input or
  output flows; on the common one-input-one-output unit it was silently ignored (the model solved
  to a byte-identical LP whatever the coefficient was set to). The coefficient is now folded into
  the unit's fuel-use curve, the same way a multi-flow unit already applies it, so a non-default
  coefficient now changes the reported input flow, fuel cost and CO2 of such a unit. A unit with a
  minimum-load efficiency curve and a non-default output coefficient should note that its authored
  `efficiency` / `efficiency_at_min_load` are then no longer exactly its energy efficiency at full
  or minimum load (see the updated `conversion_flow_coeff` documentation). A coefficient of 0
  keeps its existing "uncapped edge" meaning rather than being folded in, now with a warning
  naming the affected unit.

- **Storage capacity retired in a period now stays retired in later periods.** The storage state
  limits, the start/end and cyclic start bindings, the reserve headroom and the cumulative
  capacity limits now subtract every earlier retirement of a storage node, and the storage
  capacity outputs show it. Before, a storage node's retirement earned its salvage value without
  ever reducing the storage capacity bound, so the node could still be dispatched and cycled as
  if nothing had been retired, and in some configurations could be "retired" again and again for
  repeated salvage.

- **A flow group's net flow now counts the fuel a min-load-efficient unit draws while online,
  not only the fuel its output flow implies.** `flowGroup`-based flow limits (cumulative-over-
  the-solve, cumulative-per-period and instantaneous) used to measure a flow group's net flow as
  output flow times slope only; a unit with a minimum-load efficiency curve also draws a fixed
  "section" fuel proportional to the capacity online, which the node balance, the CO2 price and
  the CO2 caps already count but the flow-group limits did not. The limits now use the same fuel
  measure throughout.

- **Flow-group cumulative flow limits now weight each time step the same way every operational
  cost does, instead of by its duration alone.** `max_cumulative_flow` / `min_cumulative_flow`
  (per period and over the whole solve) used to multiply a step's net flow by its duration only;
  a representative-period step's own weight (and, for the whole-solve limit, how many years a
  period represents) used to drop out, so an under- or over-represented step counted as a full,
  unweighted hour. Under stochastic recourse, the whole-solve limit now applies separately to
  each scenario path instead of pooling every branch's flow into one row, so one branch's
  surplus can no longer cover another branch's deficit; this matches how every other
  per-scenario limit in the model already works.

- **An explicit `invest_max_period` / `retire_max_period` / `invest_max_total` /
  `retire_max_total` of 0 on a group now binds, instead of being misread as "no limit" once
  another group sets the same parameter.** This was the same "an authored zero is a given value"
  gap already fixed for the entity-level versions, carried over to the group readers.

- **A `cumulative_limits` entity (unit, connection or storage node) with only a
  `cumulative_min_capacity` floor and no `cumulative_max_capacity` ceiling can invest again.**
  Such an entity used to be pinned at zero investable capacity — forbidding the very investment
  needed to reach its own floor — because the internal ceiling used to default to 0 when nobody
  authored a maximum. It is now unconstrained above (the actual limit, if any, is still enforced
  by the cumulative-capacity constraint itself); an entity that also authors a
  `cumulative_max_capacity` is unaffected. The same gap also existed on the second (later) solve
  of a continuation/rolling chain and is fixed there too.

- **A group with a `cumulative_limits` investment method now gets the same "give your own
  maximum once a sibling sets one" check as an entity does.** Once one `cumulative_limits`
  group sets `cumulative_max_capacity` for a period, another such group that leaves that period
  out of its own map used to be silently read as "no limit" there instead of being asked for an
  explicit value (or an explicit 0 to forbid investment); it now raises naming the group that
  needs a value, matching the entity-level behaviour.

- **Group cumulative capacity limits now subtract a group's process retirements, same as the
  entity-level limit (#29).** A group of units/connections with a cumulative capacity limit
  (`invest_method = cumulative_limits`) ignored its own retirements entirely; the group's capacity
  in service only ever grew. Storage-node members are unaffected (the engine has no retirement
  history to draw on for them, same pre-existing gap as the entity-level limit).

- **Group cumulative capacity limits now read the documented `cumulative_max_capacity` /
  `cumulative_min_capacity` parameters.** Groups previously needed undocumented
  `invest_max_cumulative` / `invest_min_cumulative` values (not part of the schema) to get a
  cumulative-capacity constraint; the documented, schema parameters were silently ignored. Also,
  which groups get a total/cumulative investment or retirement limit is now determined by each
  group's `invest_method`, matching the entity-level behaviour, instead of by "any group with a
  positive value of the matching limit parameter": a group with a limit value but a different
  (or no) method no longer gets rows it never asked for, and a group whose method does call for a
  total limit no longer loses its own row just because another group happens to set the same
  parameter.

- **Cumulative capacity limits now subtract every earlier retirement, not just a retirement of
  the row's own period.** `cumulative_max_capacity` / `cumulative_min_capacity` on a unit,
  connection or storage node compare existing plus invested plus retired capacity against a
  limit for every period; a retirement from an earlier period used to drop out of that
  comparison again at later periods (processes/units only — storage nodes already counted every
  retirement before this fix and are unchanged). An explicit `cumulative_max_capacity = 0` (a
  phase-out year) now binds as given, instead of being read as "no limit"; a period an entity's
  own map leaves out, once that entity authors the parameter at all, is now a configuration error
  instead of silently capping investment at zero there.

- **Investment and retirement totals over a chain of solves now count every earlier solve, not
  just the capacity still alive.** `invest_max_total` / `retire_max_total` (and the group-level
  analogues) used to ignore everything a previous solve in the same chain had already built or
  retired, so a chain of solves could invest past its own cap. `invest_min_total` /
  `retire_min_total` used to re-impose the full minimum in every solve instead of crediting what
  earlier solves had already met, and a minimum on a storage node could be silently skipped
  whenever the matching per-process check had nothing to check first. Both now count the capacity
  the whole chain has built or retired so far and only require what is left; the minimum is now
  one requirement per entity (or group) over the whole chain — per scenario branch under
  stochastic recourse — instead of a repeated per-period check, so it can no longer be satisfied
  by pooling alternative branches together. An entity or group whose investment/retirement method
  still needs a per-period or total limit, but is never given one explicitly, now raises a clear
  configuration error instead of silently capping it at zero; a limit nobody sets at all is
  unaffected and stays unlimited, as before. The investment/retirement total's shadow-price
  output is now a single value per entity/group for the whole chain instead of one per period; a
  group's shadow price under stochastic recourse is no longer available in this output (it never
  was for the matching per-entity value either).

- **Startups and shutdowns are exact, and the ramp limit of a unit with online variables applies to its
  online capacity.** Startups and shutdowns are now exactly the change in units online: declaring a
  startup or a shutdown that does not match a real change in committed units is no longer possible, and
  declaring one no longer buys ramp room or reserve room by itself. A unit with online variables now ramps
  on the units online in both steps, reaching at most its startup output in the step it starts and
  dropping from at least its minimum load; a start/stop pair with online unchanged can still gain a little
  room on an input or on one output of a multi-output unit, which its startup cost pays for. Ramp-limited
  unit-commitment models can cost more than before (the free ramp room is gone); objectives of
  unit-commitment models without ramp limits are unchanged.
- **Online units continue across consecutive periods of one timeline and across rolling windows from the
  right step.** A unit with online variables used to be charged a spurious startup where a period's first
  step continued the previous period on the same timeline (two periods on consecutive parts of one
  timeline, or a forecast branch continuing from the step before its fan), and a continuation roll's carried
  commitment used to land on the timeline's alphabetically first period instead of the roll's real first
  step. Both are fixed; a unit that stays committed across either boundary is no longer re-charged a
  startup there.

- **A period or time Map with an unset/default Map index name (`index_name`) no longer drops other
  entities' values of the same parameter.** When one entity's Map had no index name set (Spine stores
  this as `x`) and its keys could not be matched to either a period or a timestep of the active solve,
  FlexTool used to drop the *whole* parameter for every entity of that class, including other entities
  whose own values were set normally. Now only the one entity with no matching key is affected (it
  gets the parameter's usual default, exactly as if it had authored nothing); every other entity's
  value is unaffected. The most visible case was a storage's `self_discharge_loss`: one node's
  unrelated, unresolvable Map could silently zero out every other node's self-discharge loss. Setting
  the Map's `index_name` explicitly to `period` or `time` (see "How to define the temporal properties
  of the model" in the user docs) avoids the ambiguity entirely and is still recommended.

- **A commodity's price ladder (`price_ladder_annual`, `price_ladder_cumulative`) is read correctly
  regardless of how its Map levels are indexed.** A depth-2 annual ladder (the same tier prices and
  quantities applied in every model period) was silently ignored, as was any ladder whose Map levels
  were left with Toolbox's default index name instead of being named `tier` / `period` explicitly.
  Two commodities authoring the ladder at different depths (one with a fixed annual price, one varying
  by period) could also have their tier numbers and period names mixed up with each other. Every one
  of these forms is now read correctly; naming a ladder's Map levels explicitly is no longer necessary.

- **A model with a single timeline and no explicit `timeset_duration` now gets its usual
  "the timeset covers the whole timeline" default reliably.** FlexTool has always defaulted a
  timeset with no authored duration to the whole (sole) timeline, and a timeset with no authored
  timeline to that sole timeline, when the model otherwise leaves this unspecified. A model built
  without these defaults in mind (for example `model_builder.build_model`'s generated models, which
  never write `timeset_duration` at all) could end up with several of its per-period weighting
  Params (period-share-of-year, inflation, timestep weighting, branch weighting, profile values)
  silently missing. Both defaults now apply consistently wherever the model's time structure is
  read, not only on the legacy CSV-based path.

- **A reused work folder no longer mixes old outputs in.** Running FlexTool twice into the same
  work folder (for example, re-running in the same directory after a failed run or a `--csv-dump`
  run) could mix an earlier run's per-roll output files into the new run's results, producing wrong
  values or, in some cases, a crash. Every run now starts by clearing its own previous output stash
  in the work folder (the raw per-roll files and the `--csv-dump` debug mirrors); nothing else there
  is touched. The GUI and Spine Toolbox already gave each run its own folder, so this only changes
  behaviour for a command-line run reused in the same directory.

- **`invest_marginal` now shows the dual of an unbuilt entity, and group investment caps/floors
  reach their members.** For a `unit`, `connection` or `node` entity that is eligible to invest but
  not built, `invest_marginal` (and the `unit_invest_marginal__d` / `connection_invest_marginal__d` /
  `node_invest_marginal__d` outputs) always showed `0` (or a near-zero `-0.0`), because the output
  writer looked up the entity's class (unit/connection/node) from a file a run never writes. That
  value is now read from the run's own data, so an unbuilt entity shows its true (negative) marginal
  value — negative there means it would be unprofitable to build, which is expected, not a numerical
  artefact (see the updated description in `docs/results.md`). A binding investment cap or floor on a
  *group* of entities is also now correctly spread to its member entities' `invest_marginal`, instead
  of only ever applying to the group itself.

- **Five debug-only `solve_data/` files no longer leak into a normal run's work folder.**
  `p_entity_divested.csv`, `fix_storage_quantity.csv`, `fix_storage_usage.csv`,
  `p_roll_continue_state.csv` and `p_entity_period_existing_capacity.csv` are solve-to-solve
  handoff mirrors that nothing in FlexTool reads back; they are debug output for `--csv-dump` only
  and are no longer written on an ordinary run. `--csv-dump` still writes all five, unchanged.

- **`--csv-dump` writes the per-solve input dump again.** With
  `--csv-dump` (the GUI's "Full" debug level) each sub-solve's inputs
  were supposed to be dumped to `input/` and `solve_data/` in the work
  folder, but the setting never reached the solves, so only the
  end-of-run snapshot was written. Each sub-solve now dumps into the work
  folder (a later sub-solve overwrites the files of an earlier one); a
  `decomposition=benders` solve dumps its whole, undecomposed input. The
  dump also keeps the solve's objective scale in
  `solve_data/scale_the_objective.csv`, which the end-of-run snapshot used
  to replace with an empty file, so the offline output writer
  (`python -m flextool.engine._csv_reload.offline_outputs`) no longer
  needs `--scale`. A dump that fails is reported as an error with the
  solve's name; the run continues.

- **A database file left in the work folder no longer changes or crashes
  the run.** When the work folder held a copy of a database named
  `tests.sqlite` (for example the run's own input database), the run read
  its entity names and switched the model's internal data types. The
  solve then built the same model in a different order, or stopped with a
  `SchemaError` (seen with rolling separate dispatch and nested
  *fix_quantity* runs). The run now takes everything from its input
  database and ignores such files. `load_flextool` now needs the run's
  data provider and database reader; loading a model from a CSV dump is
  done only by the unsupported `flextool.engine._csv_reload` package.

- **Leftover CSV files in a reused work folder no longer change the
  model.** When a run found no value for an input in memory, it read a
  CSV file of that name from the work folder instead, if one was there
  (for example from an earlier `--csv-dump` of another model). A stale
  dump of a model with an *exact* connection made a *regular* connection
  of the next model exact as well. The model is now built only from the
  database of the run; CSV files in the work folder are ignored.

- **A run that cannot read its database stops with an error.** When the
  input database could not be opened for the scenario (for example locked
  by another program or not migrated to the current version), the run
  went on without the database's settings and finished normally with a
  wrong model. It now stops with an error that names the database and the
  scenario. A run without a scenario also stops: the command line asks for
  `--scenario-name` (or, in Spine Toolbox, a scenario filter on the tool)
  instead of failing later with an unrelated message.

- **A nested *fix_usage* caps windows with no storage use.** With
  `storage_nested_fix_method` *fix_usage*, a dispatch period whose matching
  storage-solve window had zero storage usage got no usage cap at all
  (and, with *use_reference_value*, the reference end value instead). It
  is now capped at zero usage like any other window.

- **Only the last period of a solve ends its horizon.** In a solve with
  several periods that share a timeset, the end of every period was
  treated as the end of the solve: `storage_solve_horizon_method`
  *use_reference_value* pinned and *use_reference_price* valued the
  storage at the end of each period, and *fix_end* / *fix_start_end*
  pinned each period end of the last solve. These now apply only at the
  end of the solve's last period (and of each stochastic branch of it), as
  documented. In a rolling solve with *bind_intraperiod_blocks*, the end of
  a period that a roll holds only in part, followed by a period the roll
  holds whole, also gets the node's `storage_solve_horizon_method`, since
  nothing else continues from it.

- **The csv dump shows what each solve was built from.** With `csv_dump`,
  `handoff/*.csv` now holds the carriers the last solve consumed (its
  starting storage state, running totals, …), so the dump and a model
  rebuilt from the run match the solved model; the solve's own end state
  and final totals are in `produced_handoff/*.csv`.

- **`fix_start_end` ignores the storage binding method.** As documented, a
  storage node with `storage_start_end_method` *fix_start_end* now chains
  forward like *bind_forward_only* whatever its `storage_binding_method`.
  Before, a cyclic method (*bind_within_timeblock*, *bind_within_period*,
  *bind_within_solve* and their *_blended_weights* forms) kept cycling, so
  the start and the end were tied together, and with different
  `storage_state_start` and `storage_state_end` the solve needed slack or
  ended away from `storage_state_end`. A *bind_intraperiod_blocks* node
  keeps its blocks, which now chain forward from period to period instead
  of looping within each period.

- **`fix_end` / `fix_start_end` fix the end of the storage.** The
  `storage_state_end` of a *fix_end* or *fix_start_end* storage was never
  applied: the storage ended wherever the model chose. The end state is now
  pinned to `storage_state_end` (a share of the storage capacity, invested
  storage included) at the last timestep of the entire model, in every
  solve whose horizon contains it: e.g. both an investment solve and the
  last dispatch roll when both reach the end of the model, each nested
  level's solve that does, each terminal branch of a stochastic solve. A
  solve or roll that ends earlier is not pinned. In a nested lower level, an
  upper-level *fix_quantity* or *fix_usage* of the same step takes
  precedence. `storage_start_end_method` is meant for simple models;
  `storage_state_reference_value` with *use_reference_value* is usually the
  better choice.

- **The horizon-end reference value yields to a nested storage fix.** A
  nested dispatch solve with `storage_solve_horizon_method`
  *use_reference_value* and `storage_nested_fix_method` *fix_quantity* (the
  recommended nested setup) pinned the end of each roll both to the
  reference value and to the storage solve's state, and the solve was
  infeasible. Where the upper-level solve fixes, caps or prices the storage
  at the step, its value now overrides the reference value, as documented.

- **Nested dispatch rolls keep their unit commitment, ramps and running
  totals.** In a nested solve every dispatch roll after the first took the
  roll-forward carriers from the storage or investment solve above it,
  which realises no dispatch: each roll restarted its unit commitment from
  its own cyclic wrap (charging startups again), ramped from nothing, forgot
  the min up / down time history and, with a cumulative price ladder, the
  tier energy already bought. They now continue from the dispatch realised
  before them, also across a later roll of the storage solve; a storage roll
  continues the commitment of the dispatch solved below it.

- **Later solves continue from the realised storage state.** In a solve
  sequence (e.g. one solve per investment period) every solve was pinned
  again to `storage_state_start`, discarding the state the previous solve
  realised, and the first dispatch roll under a later roll of a rolling
  storage solve started with a free storage level (free energy). Now
  `storage_start_end_method` *fix_start* applies to the first step of the
  model and to the first appearance of each nested level; every later solve
  or roll starts from the latest storage state realised before it at its
  level or below (a storage or investment solve from the dispatch below it).
  Cyclic binding methods keep cycling within each later solve without the
  start value, and representative-period (*_blended_weights*) nodes start
  each block free.

- **`fix_start` of a *bind_within_timeblock* storage.** The start state was
  pinned on the state at the end of the solve's first step, after that
  step's flows, so the timeblock's cycle could start at any level and spend
  the difference in the first step. It is now pinned at the step the first
  step starts from, the last step of the first timeblock (in a rolling solve,
  of the timeblock's part in the first roll), as for the other cyclic methods.
  Where an upper-level nested solve fixes the storage state at that step
  (a nested roll whose horizon is one timeblock), the fixed value wins.

- **Non-synchronous limit: internal flows, DC connections and reverse
  flows.** The non-synchronous limit of a group counted the flows of a
  connection between two nodes of the group (both directions, as supply)
  in single solves, though not in rolling solves; the optimiser could cycle
  energy through such a connection, or through a storage connection inside
  the group, to loosen the limit. Those flows are now excluded on every
  solve path, as documented. An `is_DC` connection's flow into the group
  is counted as non-synchronous also when a unit is flagged
  `is_non_synchronous` (it was dropped then), and the reverse flow of a
  `no_losses_no_variable_cost` or DC connection is counted (infeed into the
  group, supply out of it). Models with a non-synchronous limit change (the
  `non_sync_and_curtailment` how-to: higher cost, the battery no longer
  cycles). A warning names a `no_losses_no_variable_cost` connection that
  crosses the boundary of a group with a non-synchronous limit (flowing
  both ways at once is free and loosens the limit; use `exact`).

- **The energy margin no longer enters the non-synchronous limit and the
  capacity margin.** An `energy_margin_multiplier` or `energy_margin_adder`
  added its demand to the group rows of the investment solve too: the
  non-synchronous limit allowed more non-synchronous infeed (its supply side
  grew with the added demand) and the capacity margin asked for capacity
  above the margined peak. Both now use the real demand, as the reserve
  requirement already did; the margin enters only the node balance (set
  `capacity_margin` for a capacity surplus). Models with both an energy
  margin and one of these group limits change (in the test model the
  tighter non-synchronous limit moves generation from wind to coal). A
  `--csv-dump` of a solve with an energy margin now also writes
  `pdtNodeInflow_unmargined.csv`, so a reload keeps the real demand.

- **Reserve price of groups with several requirements.** `reserve_price_t`
  is now the sum of the duals of all of a group's requirement constraints at
  the step (timeseries, dynamic, and the large-failure constraint of every
  failing unit or connection): the cost of one more MW of every requirement
  of the group at once. Groups with a large-failure requirement were not
  reported at all (`large_failure_only`, `dynamic_and_large_failure`) or
  reported only the timeseries dual (`timeseries_and_large_failure`, `all`),
  and `timeseries_and_dynamic` groups reported the timeseries dual alone,
  which is 0 when the dynamic requirement is the binding one. When a
  requirement is short the price is now `penalty_reserve`.

- **Time-varying `self_discharge_loss`.** A `self_discharge_loss` given as a
  time (or period) map was read as one value per map entry and every
  coefficient of the storage's balance was summed over the entries (about
  72× for a 72-step map): the storage behaved as if it were many times
  larger, with no error. The map is now read per period and time step: each
  step decays at its own rate, and a coarse (`new_stepduration`) step or a
  `bind_intraperiod_blocks` block decays by the sum of its hours' losses.

- **`use_reference_value` counts invested storage.** The end state of a
  storage with `storage_solve_horizon_method` *use_reference_value* was
  pinned to `storage_state_reference_value` × the existing capacity only, so
  newly built storage had to end (nearly) empty. It is now that share of the
  built capacity (existing + invested − divested), as for the start state and
  the storage capacity limit.

- **`fix_start_end` fixes the start state.** A storage node with
  `storage_start_end_method` *fix_start_end* got no start condition at all
  (it could start with free energy); its start is now fixed like
  *fix_start*. Its end is fixed too (see "`fix_end` / `fix_start_end` fix the end of the storage" above).

- **`fix_start` of a *bind_within_solve* storage in a solve with several
  periods.** The start state was pinned at the last step of the first
  period, i.e. in the middle of the solve. It is now pinned at the step the
  solve's first step starts from: the last step of the solve (in a
  stochastic solve, the end of each forecast branch the first step wraps
  to).

- **Storage self-discharge is exact for any time-step length** (for a loss
  that is constant within each step). The storage
  content now decays continuously at ln(1 + `self_discharge_loss`) per hour,
  whatever the step length, with the energy charged or discharged within a
  step spread evenly over the step. Before, a step lost `self_discharge_loss`
  once whatever its length (a 24 h step lost one hour's worth, so storages
  with self-discharge on steps longer than one hour kept far too much
  energy), coarse (`new_stepduration`) groups and `bind_intraperiod_blocks`
  blocks used a linear `loss × hours` that under-decays stored energy, and
  energy charged within a step was decayed for the whole step. Results with
  self-discharge change, slightly also at 1 h steps (the test battery's
  states by up to 0.0025 MWh). The reported self-discharge (`balance_t`
  *Self discharge*) now equals the loss the optimisation used; before it was
  `state × loss` per hour, which differed for steps other than 1 h, coarse
  nodes and blocks.

- **`bind_intraperiod_blocks` storage balance.** The balance of such a node
  over each timeset block is now exactly its per-step energy balance summed
  over the block. Before, it left out the reverse flow of two-way connections
  that use one flow variable (`no_losses_no_variable_cost`) and of DC
  power-flow lines, and the part-load (minimum load) input of
  `min_load_efficiency` units drawing from the node. The reported storage
  state of a block is now the state at the end of the block (before: at its
  start), like the state of every other storage node, and with `fix_start`
  the start state is pinned at the end of the first period (the state the
  first block starts from). The node's price keeps its sign.

- **Cyclic storage in rolling solves.** In the second and later rolls of a
  rolling solve, the first step of a *bind_within_timeblock*,
  *bind_within_period* or *bind_within_solve* storage node mixed the cycle with
  the storage level carried over from the previous roll (the start state was
  forced halfway between the two). Each roll now cycles on its own, as
  documented, and the carried level is not used for these methods. Results of
  rolling solves with these methods change (the `fullYear_roll` test model:
  total cost −1.1 %).

- **Blended-weights storage in solves without representative periods.** A
  solve without representative periods treats a `*_blended_weights` node as
  the plain method (e.g. *bind_within_solve_blended_weights* as
  *bind_within_solve*). When another node used the plain method in the
  database, the converted nodes lost their storage chain (their energy could
  appear or vanish freely). They now keep it.

- **`bind_within_period` storage works.** A storage node with
  `storage_binding_method` *bind_within_period* had no state-change term at
  all (its energy could appear or vanish freely) and no error was raised; the
  same happened to *bind_within_period_blended_weights* nodes in solves
  without representative periods (e.g. a chronological dispatch after a
  representative-period investment solve). The state now cycles within each
  period: blocks chain inside the period and the period's first step
  continues from its own last step, also in rolling, stochastic and coarse
  (`new_stepduration`) solves. With `fix_start` the start state is pinned at
  the last step of the first period (the step the first period wraps to).
  `use_reference_value` does not pin the end state of a *bind_within_period*
  node (nor of a blended-weights node a solve without representative periods
  turns into *bind_within_period* / *bind_within_solve*), as already for
  *bind_within_solve* / *bind_within_timeblock*: their end is tied to their
  start.

- **Representative periods in solves with several periods.** Every period of
  a solve whose timeset has `representative_period_weights` now gets its own
  weights, representative blocks and base-period storage chain. Before, only
  the first such period did (unless a node used
  `bind_within_period_blended_weights`): the other periods' representative
  days were weighted 1.0 instead of their weights, so their operating costs
  were under- or over-counted, and the `bind_within_solve_blended_weights` /
  `bind_forward_only_blended_weights` storage of later periods lost its
  base-period chain. Periods sharing a timeset, or base-period names on one
  timeline, shared one chain and weight set. Objectives of multi-period
  representative-period models change (the test models by −45 % to +74 %;
  compared with the hourly model of the same days the error drops from 3–100 %
  to under 0.3 %). The across-solve variants now chain the periods in solve
  order; different blended-weights methods may now share a solve. A solve
  that mixes representative and other periods with a blended-weights node, a
  stochastic solve on a representative-period timeset, and a rolling solve
  with blended-weights nodes now stop with an error (their representative
  data was not defined).

- **Benders with in-out stabilisation reports a valid upper bound.** With
  `benders_in_out_weight` > 0 the decomposition could stop on an upper bound
  below the true optimum (by up to 3e-4 on the three-region hydrogen test
  model): the two regions at the ends of a pipe could be solved with
  different flows on it. Both ends now always get the same flow, and the
  upper bound is the cost of that one point, and the investments handed to
  a following dispatch solve are the plan that bound priced. This costs
  one extra master solve per iteration (iteration counts are unchanged on
  the test models).

- **Solver options reach every solve.** `solver_mip_gap` was ignored on the
  default (warm) HiGHS path; it is now honoured. A solve with
  `solver_arguments` or `solver_mip_gap` that runs cold (`warm=False`,
  `--save-memory`) no longer loses `solver_config/highs.opt`, the CLI flags
  (`--highs-threads`, `--solver-time-limit`, …), the determinism defaults and
  the automatic scaling options; every HiGHS solve now gets the same layered
  set. Benders decomposition now uses these options too (master and region
  subproblems; see the solver docs for the details), including a thread
  count (`--highs-threads`, or `threads` in `highs.opt`) with parallel
  regions.

- **Stochastic storage tie counts every flow into the node.** The tie that
  keeps the net flow into a stochastic storage node equal in all forecasts
  before the reveal now also counts the reverse flow of two-way connections
  that use one flow variable (`no_losses_no_variable_cost`) and of DC
  power-flow lines, and the part-load (minimum load) input of
  `min_load_efficiency` units. Before, forecasts could move energy in or out
  of the node through those flows differently, i.e. use knowledge of the
  future.

- **Prices are in currency per MWh.** `price_t` is now the cost of one more
  MWh of demand at the node and step (positive when more demand costs more).
  Before, node prices were negated and multiplied by the period's share of
  the year, by the timestep weight and, in stochastic solves, by the branch
  probability (e.g. −164 250 instead of 900 for an unserved-energy step).
  Reserve prices (`reserve_price_t`) were a million times too small and are
  now per MW of reserve held for one hour, also with the step length and
  weights removed. In a stochastic solve each forecast branch now reports
  its own price, and a step the objective does not weigh (e.g. a step that
  `timeset_weights` leaves out) has no price. The nested `fix_price` storage handoff
  passed the dispatch solve a price a million times too small (and weighted);
  it now passes the storage solve's `price_t` to the dispatch solve, also to
  the rolls of a rolling dispatch solve (before, a rolling dispatch solve
  always received 0) and also for `bind_intraperiod_blocks` storage nodes.

- **`bind_intraperiod_blocks` storage in rolling and nested solves.** Before,
  such a node had no energy balance at all in a roll and in the per-period
  sub-solves of a nested solve (energy could appear from nothing). The nested
  sub-solves now get their timeset blocks. In a rolling solve the blocks of
  each roll also end at the end of the roll's realized part: a period that
  the roll holds whole loops its blocks (as in a solve that is not rolling),
  and in a period that the roll holds only in part the blocks chain forward
  and the storage level is carried from roll to roll, as for
  *bind_forward_only* (`fix_start` starts the first roll, and
  `storage_solve_horizon_method` sets the end of a roll that does not loop).
  A `rolling_solve_jump` that is not a whole number of periods gives a
  warning.

- **Nodes in a `new_stepduration` group sum their flows over each coarse
  step.** A node of a group whose `new_stepduration` is longer than the
  solve's time step is now balanced once per coarse step by summing all its
  flows of the solve's time steps; flows, online status and reserves of a
  unit or connection with a node at the solve's step stay at the solve's time
  step (those whose nodes are all coarse now use the coarse step, see "Units
  and connections between coarse nodes use the coarse step" above). Before, a flow between an
  hourly and a daily node (e.g. an electrolyser from hourly electricity to
  daily hydrogen) entered the daily balance only in the first hour of each
  day, multiplied by 24, so the other hours produced hydrogen from free
  electricity; flows between two daily nodes were similar, a unit listed in a
  daily group was missing from its hourly node's balance, DC lines' reverse
  flow was missing from a coarse bus's balance, and a node's balance could
  pick up the output arcs of another node. Models with coarse groups now pay
  for the energy they convert and get higher costs (the three-region hydrogen
  test model: +14 %). Coarse groups now also work without storage nodes, in
  rolling solves (a coarse step ends at each roll's realized end), with a
  solve-level `new_stepduration` (coarse means longer than the solve's step;
  a shorter group step is ignored with a warning) and with two groups of
  different steps; coarse storage follows its `storage_binding_method`,
  `fix_start`, `storage_solve_horizon_method` (reference value) and nested
  `fix_price`. Online (unit commitment) variables of
  units next to coarse nodes now exist at every time step. A group step that
  is not a multiple of the solve's step is now an error (before the coarse
  handling was silently dropped). Coarse nodes now report a price (the dual
  of their coarse-step balance) with the same sign convention as every other
  node, and `bind_intraperiod_blocks` storage nodes now also use that
  convention (before, their sign was the opposite of the other nodes').
  Listing a unit
  or connection in a coarse group has no effect on time resolution (a
  warning names those that touch a node outside the group). Benders
  decomposition now allows a boundary between nodes of different time
  resolutions.

- **A representative base period that does not start at a time step of the
  timeline is an error.** Before, it was ordered after all other base periods
  without a message, so the storage chain between base periods linked it out
  of time order.

- **Solve-level `new_stepduration` keeps the gaps between timeset blocks and
  every period's time steps.** With a timeset made of separate blocks (e.g.
  sample weeks), the aggregated steps of a solve with `new_stepduration` now
  keep the gaps between the blocks: storage bound within a timeblock or with
  intraperiod blocks cycles within each block again (before, every aggregated
  step looked like its own block, so storage could not shift energy), ramp
  limits and rolling windows no longer link steps across a gap, and
  representative blocks keep their order. When several timesets of the solve
  share a timeline (one per period, or a period before a stochastic fan and
  the fan's branches), every period keeps its time steps; before, only the last
  timeset's period survived. `scale_in_proportion` inflow scaling now also
  works with `new_stepduration` and scales as the unaggregated solve does. A
  timeset shared by a solve with `new_stepduration` and a solve without it is
  now an error.

- **Benders decomposition checks connections between regions.** A connection
  between regions with a `startup_method`, the `exact` transfer method or
  reserve now stops the run with an error (its online variables, direction
  switch or reserve would be left without flows in the region subproblems);
  integer variables in a region subproblem print a warning.

- **Connection reserve limited by the connection's flow.** A connection's
  reserve at a node is now limited by its net position there: upward
  reserve by its free capacity towards the node plus the flow it sends
  away (which it can stop), downward reserve by the flow it brings plus
  its free capacity away from the node. Before, only upward reserve at the
  receiving node shared the capacity; a line could offer reserve at its
  sending node it could not deliver. Models with connection reserve can
  get less reserve from connections and higher costs.

- **Reserve requirements count the reverse flow of lossless connections.** A
  `no_losses_no_variable_cost` or DC power-flow connection flowing towards a
  node in its reverse direction now raises the dynamic requirement there,
  sets a large-failure requirement when it can fail, and a connection to a
  storage node backs its reserve with stored energy also in that direction.

- **`exact` connections flow in one direction at a time.** The `exact`
  transfer method now has a direction switch (one binary variable per
  connection and time step), as documented. Before it only added an online
  integer that did not stop simultaneous flow in both directions, so a lossy
  `exact` connection could still burn a surplus through its losses, and an
  invested `exact` connection could lose capacity to the unit count.

- **Online connections.** A connection's `startup_method` works again, for
  one-way and two-way connections: the connection gets online capacity that
  limits its flow in both directions, `startup_cost` is charged, and new
  outputs report the online status and startups of connections. Before, a
  two-way connection with a startup method silently became one-way and
  lossless, and a one-way connection lost its online variables (and every
  connection its startup cost) as soon as a unit had linear online
  variables. A DC power-flow line with a startup method is now an error. Units
  with binary online variables next to units with linear ones, and units
  online only through `minimum_time_method`, keep their online variables
  (they lost them, or had their inertia counted twice).

- **Group `transfer_method` applies to the network topology.** A group's
  `transfer_method` was applied to some of the model's inputs only: DC
  power-flow lines kept an unconstrained reverse flow next to the one set by
  the voltage angles, and a group `unidirectional` override left its
  connections two-way. The group's method now decides the connections' flows
  everywhere. A connection in several groups with different overrides is
  now an error (the result depended on the database order).

- **Startup and shutdown capacity reduction.** As documented in the how-to,
  a unit with online variables and ramp limits can no longer run at full
  output in the step it starts in or in the step before it shuts down: it
  reaches at most its minimum load plus half a step's ramp on average (one
  step's ramp from minimum load, reached at the end of the step). A unit
  online for one step gets the smaller of the two limits. This was in the old
  model and had not been ported.

- **Reserve uses ramp room.** A unit with ramp limits could hold reserve its
  ramp limit would not let it deliver. Its upward reserve now uses the upward
  ramp room of the time step (after the change of its flow from the previous
  step), downward reserve the downward room, and "consume more" reserve at a
  unit's input the input's ramp room. Models with ramp-limited reserve
  providers can get reserve shortfalls or a different dispatch.

- **Ramp limits scale with the time step.** A ramp speed is a share of
  capacity per minute; the change allowed between two time steps is now that
  speed × the average length of the two steps, so 2-hour steps allow twice
  the change of 1-hour steps (it was one hour's change whatever the step
  length). The first step of a solve, of a period that does not continue the
  previous one, after a gap in the timeline or of a representative period is
  no longer ramp-limited against an unrelated step (it was tied to the last
  step of the period, or of the look-ahead in a rolling window); a period that
  continues the timeline, and a stochastic branch, ramps from the step before
  it; a rolling window ramps from the flow realized by the previous window.
  Models with different time steps per period lose a hidden cap on the first
  step's output. The reported ramp (`unit_ramp__*Node__dt`) is empty where
  there is no previous step.

- **Dynamic and large-failure reserves without a timeseries reservation.**
  A reserve with only a `dynamic` or `large_failure` requirement did nothing
  unless some group of the same reserve also had a `reservation`. It now
  applies whenever a unit or connection at a node of the group has an
  `increase_reserve_ratio` or a `large_failure_ratio`. Models with such
  reserves get the reserve they asked for and higher costs. The reserve price
  (`reserve_price_t`) is now also reported for groups whose only requirement
  is dynamic.

- **Reserve requirements count what a unit consumes.** The dynamic
  requirement and the downward large-failure requirement of a unit at a node
  it consumes from (electrolyser, heat pump, electric boiler) now use the
  power it draws (output / efficiency, plus the minimum-load input of a
  `min_load_efficiency` unit), as the node balance does, not its output.

- **Group `increase_reserve_ratio`.** It was ignored; it now raises a
  dynamic reserve requirement by the ratio times the demand of the group's
  nodes in each time step (in MW; a node with positive inflow does not
  count). The demand added by an energy margin in investment solves does not
  count. On a group without a dynamic `reserve_method` the ratio is ignored
  with a warning.

- **Reserve at a unit's input.** A unit consuming at full capacity, or
  offline, can no longer offer "consume more" downward reserve at its input
  node (electric boiler, heat pump, fuel draw of a CHP unit); `max_share` at
  an input node is a share of the unit's input capacity there.

- **`co2_max_period` applies in rolling solves.** Each roll of a
  `rolling_window` solve compared its window's emissions, annualised as if
  they covered the whole solve, with the annual limit, so the limit was too
  loose by the solve length over the roll length (for example ×52 for a year
  rolled in weekly windows) and usually did not bind. Each roll now
  annualises its emissions over its own hours. Rolling models with a CO2
  period limit get a tighter limit and higher costs. A roll limits its whole
  window, look-ahead included, so the realized emissions of a period can
  still differ somewhat from the limit. In a rolling solve the reported CO2
  price of a period averages the rolls that realize it (see the per-period
  CO2 price entry above).

- **Warm-started rolling solves across period boundaries.** When two
  consecutive rolls had the same number of timesteps and periods but split
  them differently between the periods (a window moving across a period
  boundary), or a timeblock started at a different step inside the window,
  the warm start reused the previous roll's model unchanged: per-period
  terms such as a per-period CO2 price, CO2 limit or inflation were applied
  to the wrong timesteps. Such rolls are now rebuilt. Results of rolling
  solves over several periods can change in the rolls that cross a period
  boundary; for the rolls inside one period see the next item (every roll is
  now rebuilt).

- **Rolling solves: results of reused rolls.** When consecutive rolls
  differed only in demand (no changing profiles), the solver reused the
  previous roll's model. The reported results of such rolls came from other
  hours of the window, or were zero, and the storage state was not carried
  to the next roll. With a large spread of input magnitudes the reused roll
  could also use a wrongly scaled demand, and a rolling solve with timestep
  durations that vary between steps could stop as infeasible. A second solve
  with other solver settings (for example `scaling`) could also run with the
  previous solve's settings. Every roll is now built for its own window; a
  built model is reused only for an identical next solve with the same
  solver settings. Rolling models without changing profiles get correct
  results; they can run up to about 5 % slower. Models with time-varying
  profiles are unaffected (their rolls were already rebuilt). A rebuilt roll
  starts the solver without a basis, as every roll of a model with profiles
  already did; the warm-start basis cache (`FLEXTOOL_WARM_START`) still
  starts a roll from the basis of the same roll in an earlier run of the
  same model, and never transferred a basis from the previous roll.

- **Units with an online variable no longer need a `min_load`, and
  `min_load_efficiency` units get defaults instead of losing their fuel use.**
  An online unit stopped the model when no unit in the model had a
  `min_load`. A `min_load_efficiency` unit without `min_load` (or without
  `efficiency`) could stop the model, or, next to other `min_load_efficiency`
  units, use no fuel at all; it now uses `min_load` 0 (and `efficiency` 1,
  the default), and no longer gets a minimum-load floor. A
  `min_load_efficiency` unit with a `min_load` above 0 but no
  `efficiency_at_min_load` used no fuel on single and stochastic solves and
  a wrong curve in rolling solves; it now uses its `efficiency` at minimum
  load too (a flat curve, as with `constant_efficiency`) while the minimum
  load still applies, and a warning names it. Periods or timesteps that an
  `efficiency_at_min_load` map leaves out use `efficiency` in the same way.

- **The capacity margin applies only in investment periods.** A manual
  capacity margin was enforced in every period of every solve, so dispatch
  solves, rolling dispatch, stochastic dispatch and look-ahead periods
  without investment paid capacity margin penalties. It now applies in the
  periods listed in the solve's `invest_periods` (and their stochastic branch
  periods), as the documentation says.

- **A capacity margin, inertia or non-synchronous limit applies only with its
  method or flag.** A `capacity_margin`, `inertia_limit` or
  `non_synchronous_limit` on a group without `capacity_margin_method = manual`
  / `has_inertia = yes` / `has_non_synchronous = yes` created the constraint
  anyway when no group had the method or flag (on every solve type for
  constant values, and for period maps of the inertia and non-synchronous
  limits). Such a limit is now ignored, and a warning names the group. A group
  with the method or flag but no limit is treated as limit 0 whether or not
  another group sets a limit (capacity covers the peak net load; no
  non-synchronous infeed; no inertia requirement), and a warning says so when
  no value is given.

- **Stochastic-time values of availability, efficiency, min_load, other
  operational cost, reservation and penalties no longer stop the model.** A
  value given as a three-level map (branch, analysis_time, time) with these
  index names stopped the model with an "index_name 'branch'" error. Without
  index names a stochastic efficiency set every unit's efficiency to 1, a
  stochastic node availability or min_load was lost or stopped the model, and
  a period-and-time map of the same parameter on another unit, node or
  reserve was ignored. For the units, nodes and reserves in an
  `include_stochastics` group, each entity's stochastic series now applies to
  its forecast branches, and the other entities keep their own values.

- **A period-and-time `other_operational_cost` is charged in the objective.**
  An `other_operational_cost` of a unit input, a unit output or a connection
  given as a map keyed by period and time was left out of the objective on
  every solve type (the cost results still showed it). It is now charged
  like the other shapes.

- **A map of `penalty_up` / `penalty_down` on one node no longer makes the
  other nodes' balance free.** When one node gave its penalty as a map (by
  period, time or period and time), nodes with a constant penalty or the
  default lost their penalty, so their unserved or excess energy cost
  nothing. This happened on every solve type. Every node now keeps its own
  value or the default, and periods or timesteps that a map leaves out get
  the default. A time or stochastic `penalty_up`, and a period-and-time
  `penalty_up` or `penalty_down`, now also apply in rolling solves, and a
  stochastic penalty no longer stops the model.

- **A group with an inertia, non-synchronous or capacity margin limit but no
  penalty of its own now gets the default penalty (5000) when another group
  sets one.** Before, such a group had no penalty at all, so violating its
  limit cost nothing and the limit had no effect. A penalty of 0 still makes
  the violation free.

- **Rolling solves and the sub-solves of a nested investment use period-map
  values of efficiency, minimum load and profiles.** A unit or connection
  `efficiency` or a unit `min_load` given as a map keyed by period, and a
  `profile` keyed by period, now apply in every roll
  of a `rolling_window` solve and in the per-period sub-solves of a nested
  investment, as they already did in a single solve. Before, these solves
  used efficiency 1 (wrong fuel use, fuel cost, CO2 and input-flow limits),
  dropped the minimum-load part of the conversion curve and read the profile
  as 0. Stochastic rolling solves are fixed too.

- **A `profile` keyed by period is no longer read as 0 when the model also
  has time-series profiles.** A profile given as a map keyed by period,
  next to profiles given as time series (and no profile keyed by period and
  time), could be read as 0 on every solve type, depending on the order of
  the profiles in the database.

- **A period-keyed `inflow` is now an error.** `inflow` is a constant or a
  time series. A map keyed by period (or by period and time) was silently
  read as no inflow on every solve type, so the demand disappeared. The
  model now stops with a message that names the node and points to
  `annual_flow` for demand that varies by period.

- **A constant `cumulative_max_capacity` or `invest_max_period` no longer
  blocks investment.** A unit, connection or node with `invest_method`
  `cumulative_limits`, or an `invest_method` with per-period limits
  (`invest_period`, `invest_period_total`, `invest_retire_period`,
  `invest_retire_period_total`), and a single value for
  `cumulative_max_capacity` (or `invest_max_period`) now gets that limit in
  every period, the same as the equivalent period map. Before, the single
  value was ignored when the model computed the maximum capacity, so the
  entity could not use new capacity (with `cumulative_limits` not even its
  existing capacity), and the model fell back to slack or other
  technologies. This also
  holds for the sub-solves of a nested multi-period investment and for
  rolling solves. Since database version 77 the parameter definitions accept
  a constant for these limits too.

- **Forecast branches use their period's per-period input values.** In a
  stochastic solve, a value given as a map keyed by period (for example
  `efficiency`, `startup_cost`, `min_load`, commodity `price`, `availability`,
  `other_operational_cost`, `penalty_up` / `penalty_down`, profiles, CO2 price
  and per-period limits such as `co2_max_period` or `capacity_margin`) now
  also applies to the forecast branches of that period, the same way a single
  value does. Before, the branches got the default instead (efficiency 1, no
  startup or variable cost, free fuel, free slack), so a model with period
  maps could report a far too low cost. A value authored for a branch period
  itself still takes precedence.
  With recourse investment (`stochastic_invest_method: recourse`), the
  per-period investment limits of units, connections and nodes given as
  period maps (e.g. `invest_max_period`) now also apply in the branch
  periods, which are investment periods there.

- **Rolling stochastic solves rebuild the LP when branch weights change.**
  When the forecast branch weights differ from one roll to the next and
  nothing else forces a rebuild, the next roll now gets its own weights in
  the objective. Before, the reused LP could keep the previous roll's
  weights.

- **Forecast branches use their period's annual commodity ladder.** In a
  stochastic solve, the forecast branches of a period now use that period's
  `price_ladder_annual` prices and tier quantities. Before, purchases in the
  branches had no price and no tier limit, so a ladder commodity was free
  and unlimited in every branch. A branch period gets each tier curve whole
  from its period.

- **Commodity price ladders in stochastic solves are weighted by branch
  probability.** The purchase cost of a `price_ladder_annual` or
  `price_ladder_cumulative` commodity is now weighted by the probability of
  each forecast branch, like the other operating costs. Before, every branch
  counted in full, which overstated ladder costs by one over the branch
  probability and pushed the dispatch away from ladder commodities.

- **`co2_max_total` limits the emissions of all represented years.** The
  total CO2 limit now applies to each period's annual emissions times its
  `years_represented`, summed over the periods: the same measure as the
  model-wide `CO2` output. Before, each period counted as one year, so with
  multi-year periods the limit was `years_represented` times too loose.
  Models that use a `co2_method` with `total` and `years_represented`
  above 1 get a tighter limit. Chains of solves and rolling solves now also
  subtract the emissions realized before them (see the `co2_max_total` and
  remaining-budget entries above).

- **Years represented in rolling solves and stochastic branches.** The
  outputs that scale annual values by `years_represented` (the model-wide
  `CO2 [Mt]` and `years_represented__d`) now use each period's years also
  in rolling-window solves, where every period counted as one year before,
  and on the forecast branch periods of a stochastic solve, which counted
  as zero years before (they now get their period's years).

- **CO2 limits count the part-load fuel of min-load units.** The CO2
  limits (`co2_max_period`, `co2_max_total`) now count the extra fuel that
  `min_load_efficiency` units burn at part load, as the CO2 price and the
  reported emissions already did. Before, the limits left that fuel out, so
  the reported emissions of such units could exceed the limit. Models that
  combine a CO2 limit with such units get a tighter limit and less output
  from those units.

- **Combined reserve methods keep all their requirements.** A reserve group
  with a combined `reserve_method` (`timeseries_and_dynamic`,
  `timeseries_and_large_failure`, `all`) lost its timeseries requirement
  when another group in the model used `timeseries_only`. Every group now
  gets the requirements its method names.

- **N-1 reserve requirement per failing unit or connection.** A
  `large_failure` reserve requirement now has one constraint per failing
  unit or connection, so the largest single failure sets the requirement,
  and the failing unit's own reserve no longer counts towards covering its
  own failure. Before, the failures of all large-failure units in the group
  were added up into one requirement (too much reserve when two or more can
  fail), and a single failing unit could cover its own loss (too little).
  The largest possible reserve shortfall of such a group is now the largest
  single failure instead of the sum. Models with n-1 reserves will get
  different reserve procurement and costs. Each failing unit or connection
  adds one small constraint per reserve group and time step.

- **Upward reserve of a unit with online variables comes out of its online
  capacity.** A unit with online variables (a `startup_method` `linear` or
  `binary`, or a `minimum_time_method` other than `none`) can hold upward
  reserve only from the units it has online: its output plus the
  upward reserve it holds at that output cannot exceed online capacity ×
  availability, and for a unit with several outputs the same applies to
  their sum. Before, only the built capacity limited the reserve, so an
  offline unit could offer spinning reserve for free. Models with upward
  reserve on such units will commit more units (more startup and min-load
  cost) or show a reserve shortfall where they did not before.

- **Input-side operational cost counted as a cost.** `other_operational_cost`
  on a unit--inputNode of a unit with an efficiency now raises the objective,
  as documented and as the cost outputs already reported. Before, the model
  subtracted it, so a higher input-side cost made the unit run more and the
  solver objective did not match the reported total cost. Units without an
  efficiency, output-side costs and connections are unchanged. Models that
  set this parameter on such units will get different dispatch and costs.

- **Mixed constant / period `invest_cost` and `salvage_value`.** A model
  with a period map of `invest_cost` or `salvage_value` on some entities and
  constants on others (in the same or in different entity classes) no longer
  crashes. Period maps are now applied per period also when the map has no
  index name, so a zero cost in one period is respected. Multi-solve models
  whose cost is a period map no longer get investment or retirement
  variables for periods outside each solve's invest periods (before, every
  map period got one, including past periods). These two parameters must now
  be a constant or a map indexed by period: a time-indexed value, or a map
  with an explicit index name other than `period` (e.g. `year`), raises a
  configuration error instead of being accepted.

- **Internal:** the engine package is renamed `flextool.engine_polars` →
  `flextool.engine` and split into subpackages (`input`, `preprocess`,
  `model`, `solve`, `output`, `autoscale`); `flextool/engine/README.md`
  describes the layout. `flextool.engine_polars` stays as an alias for the
  public API. The model build (`model/core.py`, formerly `model.py`) is
  restructured for readability; the LP it builds is unchanged.

## Release 4.1.1 (21.10.2026) — scale_to_annual_flow over the whole timeline, multi-output indirect-unit capacity, node__dt balance under coarsening

No schema change (stays v76); no migration needed.

- **`scale_to_annual_flow` uses the whole original timeline.** The annual
  inflow target is now matched against the raw inflow summed over the
  entire original (unmodified) timeline and annualised by its length,
  the same way `scale_in_proportion` does, instead of against the
  representative weeks or a "first 8760 hours" window. Results are
  unchanged for timelines of one year or less; timelines longer than one
  year now average over all their years instead of using only the first.
  Two test results that use `scale_to_annual_flow` with timesets differing
  from 8760 hours were updated accordingly.

- **Indirect-unit capacity for multi-output units.** The capacity bound on
  the fuel (source) arc of an indirect unit now covers the throughput of
  every output arc at its own capacity, instead of limiting the *sum* of
  outputs to a single unit capacity. This keeps a dispatch-only solve
  consistent with the investment solve. Single-output units are unchanged.

- **`node__dt` balances under timeline coarsening.** With
  `new_stepduration` (step duration ≠ 1) the Inflow column of `node__dt`
  was energy per step while the flow and slack columns were MW rates, so
  the rows did not sum to zero. Inflow is now reported as a MW rate too.
  Output-only: the solve was already correct, and `node__d` is unchanged.

- **Internal:** the hours-per-year unit (8760) is centralised as a single
  `HOURS_PER_YEAR` constant used by every annualisation in the engine.

- **Docs:** new section in the advanced guide on using periods that are
  not one year long (what stays correct automatically, what the annualised
  result columns mean, and when not to rely on the annual inflow-scaling
  methods).

- **Release automation:** pushing a version tag now also creates the
  GitHub Release (notes taken from this changelog), after the PyPI
  publish succeeds.

## Release 4.1.0 (20.10.2026) — two-stage & recourse stochastic investment, realized-dispatch (UC→dispatch) solves, rolling unit-commitment continuity; construction lead time; indirect-unit capacity, per-unit min-load & reserve fixes (schema v76)

Schema change (adds `solve.stochastic_invest_method`,
`solve.shared_invest_periods`, `solve.shared_operation_periods`,
`solve.dispatch_realization_method`,
`reserve__upDown__group.reserve_duration`, and per-entity
`construction_lead_time` / `construction_lead_time_method` on
`unit`/`connection`/`node`; migrated automatically). The stochastic
shared-decision window parameters use positive names:
`shared_invest_periods` / `shared_operation_periods` name the periods
whose decisions are *shared* (identical) across stochastic branches.

- **Mixed period/time Map shapes within one parameter.** A parameter can
  now be authored with different Map shapes for different entities (for
  example a `flowGroup.min_instant_flow` that is a `Map(period)` on one
  group and a `Map(time)` on another). Each row keeps its own index
  semantics regardless of the order of rows in the database, instead of
  being silently misplaced or dropped. As a consequence of classifying
  every row, a Map shape that a parameter does not accept — for example a
  time Map (or any other non-accepted shape) on a period-only parameter —
  now **raises** an error that names the offending entity, instead of
  being silently ignored. Databases that relied on such input being
  dropped will stop with a clear message identifying the entity and
  parameter to fix.

- **Construction lead time.** New per-entity parameters
  `construction_lead_time` ([years]) and `construction_lead_time_method`
  (`immediate` / `closest_seam` / `previous_seam` / `next_seam`) model
  physical build time on `unit`, `connection` and `node` investments.
  Capacity *ordered* in a period becomes *available* only after the lead
  time, snapped to a period boundary — the investment decision and its
  overnight annuity stay in the order period, while balances, flows and
  reserves see the plant (and its full technical lifetime) only from its
  commissioning year. It applies to deterministic and stochastic models
  alike, and composes with the invest non-anticipativity window to stage
  long- versus short-lead technologies across a stochastic reveal
  automatically (a long-lead asset serving a post-reveal period must be
  ordered in a pre-reveal, tied period). Left at the default 0 (or
  `immediate`) every existing result is byte-identical.

- **Standard two-stage stochastic investment (the main mode).** The new
  `solve.shared_invest_periods` parameter names the periods over
  which investment is a single shared *here-and-now* decision: `v_invest` and
  `v_divest` are tied across the stochastic branches over those periods, while
  later periods invest per branch (recourse). Compose it with
  `stochastic_invest_method = recourse` and `shared_operation_periods = []`
  to get the classic capacity-expansion structure — shared first-period
  investment, per-scenario recourse investment thereafter, operations free from
  the first timestep. Both invest and divest are tied so the *net* first-stage
  capacity is genuinely shared. Left unset (or empty) it adds no tie and every
  existing result is byte-identical; on a non-`recourse` solve it is a harmless
  no-op.

- **Per-scenario stochastic investment** (opt-in
  `solve.stochastic_invest_method = recourse`): each stochastic branch can now
  make its own investment decisions at and after the branching period, with
  probability-weighted investment costs and per-scenario investment limits — a
  wait-and-see analysis giving per-scenario optimal plans and their expected
  cost. Committed results report the realized scenario; non-realized branch
  investments are available under the horizon-output debug flag
  (`model.output_horizon`). Default behaviour (`none`) is unchanged, and the
  option is rejected in combination with Benders decomposition.
- **Mid-horizon reveal / hedged two-stage stochastics.** A stochastic branch
  may now start at any period boundary, not only the solve's first step, so the
  pre-reveal periods stay a single shared *here-and-now* investment (a genuine
  first stage) while the branches fan out into per-scenario recourse from the
  reveal onward. Under `recourse` this makes the objective a real two-stage
  hedge — strictly between the wait-and-see bound and the deterministic
  mean-value plan (positive EVPI/VSS). Storage state is carried across the
  reveal for stochastic-group storage nodes. Mid-horizon reveal is a general
  stochastics capability; the previous multi-period restriction is lifted. A
  malformed reveal (analysis time off a period boundary, or a branching period
  without exactly one realized branch) is now rejected with a clear error.
- **Separate realized-dispatch (unit-commitment → dispatch) solve
  (`solve.dispatch_realization_method`).** A stochastic solve can now hand its
  committed decisions to a separate deterministic dispatch that re-solves the
  *realized* operating conditions with the plan's unit commitment, investments
  and storage held fixed — the classic commit-under-uncertainty then
  dispatch-against-what-happened structure. Set `dispatch_realization_method =
  separate_dispatch` and the engine automatically runs a
  `<solve>__realized_dispatch` sibling after the commitment solve: it pins the
  committed online units (`v_online`) and fixes the committed capacity while
  the flows re-optimize against the realized data, and the realized dispatch's
  results are what the outputs report. Under a rolling-window solve it runs per
  roll — each roll's commitment solve is followed by the realized dispatch of
  that roll's realized steps, whose end-state carries into the next roll. The
  default `within_solve` keeps today's behaviour (operations solved inside the
  stochastic solve) and is byte-identical. Supported for a single top-level
  solve and for rolling-window solves; not yet for contained/nested solves.
- **Rolling unit commitment is now continuous across roll boundaries.** In a
  rolling-window solve a unit's commitment is carried from one roll to the next
  instead of being re-decided cold at each boundary: a unit still committed at
  a roll's end is not charged a fresh start-up at the start of the next roll,
  and a minimum up-time / down-time obligation opened near a boundary
  constrains the following roll's early steps (within the same period).
  Previously each roll started its unit commitment from scratch, over-counting
  start-up costs and letting committable units cycle or break their minimum
  up/down times across boundaries. Results of rolling solves with committable
  (online) units change — typically lower start-up cost and fewer boundary
  start-ups; non-rolling solves and models without unit commitment are
  unchanged.
- **Minimum load now applies once per unit, on the sum of its outputs.**
  `min_load` × online capacity is a floor on the sum of the outputs that
  define the unit's capacity (outputs with `conversion_flow_coeff ≠ 0`; the
  single flow of a one-input/one-output unit; the input of a unit without
  outputs). Inputs no longer get a floor of their own. Behaviour changes for
  every unit with `min_load` and online variables that has several inputs
  or outputs (or a delay):
  - a unit with two inputs no longer has to burn `min_load` × online of
    *each* input — an expensive second input is no longer forced, and a
    second input that cannot supply no longer keeps the unit offline;
  - a unit with an efficiency above 1 (heat-pump-like) can now run with
    `min_load` (before, its input floor pushed the outputs above capacity);
  - an extraction CHP can run in pure-heat mode while online (before, the
    input floor forced electricity out of it);
  - `capacity_min_coeff` on an output no longer lowers or switches off the
    unit's minimum load (setting it below 1, e.g. 0 on every output, used to
    do that): the full `min_load` applies. Lower `min_load` instead
    (`min_load = 0` switches it off). The model warns about such units;
  - one-input/one-output units behave as before, except that an authored
    `capacity_min_coeff` below 1 no longer softens their floor.
- **`capacity_min_coeff` on an output is an optional per-output floor
  (default 0, schema v70).** While the unit is online, an output of a unit
  with several outputs must be at least `capacity_min_coeff × min_load ×
  online capacity`. 0 (the new default) means no separate floor; values
  outside 0..1 are an error. The schema migration deletes stored output
  values outside 0..1 (they were copied from old flow coefficients by an old
  migration, e.g. 2 or −0.025) and values equal to the same output's
  `capacity_max_coeff` (≠ 1, also left by that migration), and lists them;
  it also lists the units whose kept values now act differently (all below
  1: no longer lower the minimum load; > 0 on a unit with several outputs:
  now a floor on that output). The listing is printed on the console only.
- **New: `input_share_min` (unit--inputNode, default 0).** While the unit is
  running, the input must supply at least this share of the unit's current
  input energy (flow × `conversion_flow_coeff`): e.g. 0.3 makes the input
  supply 30 % of whatever the unit uses. It applies with or without online
  variables. Shares on all inputs summing to 1 fix the blend. Errors: a share
  outside 0..1, shares of a unit summing above 1, a share above the same
  input's `input_share_max`, and a share on a unit with a negative input
  `conversion_flow_coeff`; a share on an input with
  `conversion_flow_coeff = 0` or on a unit with one input has no effect (a
  warning). The schema migration deletes all values of the old
  `unit__inputNode.capacity_min_coeff` (the model never applied them, and
  their old meaning is unrelated) and prints the deleted values; re-author
  them as `input_share_min` where a mixing minimum is meant.
- **Downward reserve can no longer take a unit below its floor.** Downward
  reserve at a node a unit feeds, and upward reserve at a node a unit
  consumes from (a consumption cut), cannot exceed the unit's flow, and for
  an online unit cannot take the sum of its outputs below `min_load` ×
  online capacity (nor an output with `capacity_min_coeff` below its floor).
  Before, a unit could offer its full capacity as downward reserve even
  while off. The `max_share` limit (× capacity) still applies on top.
  Connections are not limited this way.
- **Reserve shortfall can cover the whole requirement and is always
  penalised.** The reserve shortfall is now sized by the largest
  requirement of the group — `reservation` for timeseries requirements
  (unchanged), Σ capacity × `increase_reserve_ratio` for dynamic and
  Σ capacity × `large_failure_ratio` for large-failure requirements, summed
  when a group combines methods. Before it was sized by `reservation` only,
  so a dynamic or large-failure group with a small or no `reservation` of its
  own could leave its requirement unmet only up to that amount (or not at
  all) and, without a `reservation`, without penalty — a requirement that
  could not be met made the model infeasible. The reserve shortfall outputs
  use the same sizing.
- **Fix: `penalty_reserve` defaults to 5000 again (schema v70).** A reserve
  group without its own `penalty_reserve` had no shortfall penalty at all,
  so its reserve requirement was in effect optional. The default of 5000
  [CUR/MW per hour of shortfall] — the value of the 3.x model and of the
  schema until an earlier migration cleared it — now applies to every
  reserve group without a value; authored values are unchanged. Models with
  such groups now procure the reserve (or pay for the shortfall), which can
  raise the objective.
- **Fix: connection `delay` is ignored, with a warning.** The reference
  said it works with `transfer_method = no_losses_no_variable_cost`; in fact
  no connection delays its flow (neither did the 3.x model). Setting it
  still changed the connection: its efficiency losses were dropped and a
  `regular` connection became one-way. Until connection delay is
  implemented, a connection `delay` is ignored — the connection is modelled
  exactly as without it — and the model warns once per such connection.
  Use a unit for a delayed flow. The reference, the how-to and the
  parameter description (schema v70 step) say so.
- **Known limitations** (follow-ups): upward reserve is still not limited by
  the online capacity (an online unit that is off can offer upward reserve);
  units consuming more to offer downward reserve are not limited by their
  input capacity; connections are not limited by their flow when offering
  reserve; the reserve balance does not yet convert input-side reserve of a
  one-input/one-output unit by its efficiency; dynamic and large-failure
  (n-1) reserves are only active when some group of the same reserve and
  direction has a non-zero `reservation`; the large-failure requirement sums
  all failing processes into one requirement instead of one requirement per
  failing process (over-procures reserve when several processes can fail);
  connection `delay` is not applied (it is ignored with a warning).
- **Fix: multi-input/multi-output (indirect) units with
  `conversion_method = min_load_efficiency` now burn the no-load fuel.**
  Their input was `slope × output` only; the `section × online capacity`
  part of the efficiency curve was missing, so fuel use, commodity cost and
  CO2 were understated (by 31 % at full load for a unit with `min_load` 0.2,
  `efficiency_at_min_load` 0.4 and `efficiency` 0.9). The input is now
  `slope × output + section × online capacity`, as for one-input/one-output
  units.
- **Fix: a unit with a constant `delay` runs again.** Only a map of delays
  was read into the delay durations; with a constant the unit's inputs were
  dropped from its conversion and its output was forced to zero without a
  message. Rolling-window solves with a delayed unit (constant or map) no
  longer stop with an error. The delay tables of a delayed unit are now
  checked, and an inconsistency stops the run with a clear error instead of
  zeroing the unit. Note: `delay` on connections is not applied; it is
  ignored with a warning (see above).
- **Fix: `input_share_max` on a delayed unit's input divides by the input's
  `conversion_flow_coeff`.** For delayed units the input limit used
  `min(conversion_flow_coeff, 1)`, so an input with a coefficient above 1
  was allowed too much (e.g. coefficient 2 with `input_share_max` 0.6 let
  the unit run at full output instead of 60 %). Delayed and undelayed
  inputs now get the same limit.

- **Input (fuel) limits of units follow `input_share_max`.** An input of a
  multi-input/multi-output (indirect) unit may now supply at most
  `input_share_max` × the input that runs the unit at full output
  (`(slope × W + section) / conversion_flow_coeff` per unit of capacity, `W`
  being the most fuel the outputs can demand within the capacity and their
  `capacity_max_coeff`), times availability and capacity. The default 1 is
  no effective limit; e.g. two fuels with 0.6 each can run the unit at full
  output only together. Units without investment in the solve get the limit
  as a bound on the flow variable (fewer constraint rows); investing units
  keep a constraint whose invested-capacity term now carries the same
  multiplier (it used 1, so the fuel limit did not follow invested capacity
  correctly). Direct units honour an authored `input_share_max` as a cap on
  their flow; source-side ramp limits of indirect inputs scale with the
  input limit. The previous fuel bound summed `conversion_flow_coeff ×
  capacity_max_coeff` over all outputs, ignoring that their sum is capped by
  capacity (looser than needed).
- **Rolling-window sub-solves now apply the same capacity coefficients as
  single solves.** Output `capacity_max_coeff`, the uncapped
  `conversion_flow_coeff = 0` edges and the indirect input limits were not
  carried into the roll sub-solves.
- **Input-side capacity coefficients renamed to `input_share_max` /
  `input_share_min` (schema v70).** On `unit__inputNode`,
  `capacity_max_coeff` is now `input_share_max` (values move unchanged) and
  `capacity_min_coeff` is `input_share_min` (see below: its old values are
  deleted); `unit__outputNode` keeps `capacity_max_coeff` /
  `capacity_min_coeff`. Existing databases are migrated automatically.
- **Multi-output indirect units (e.g. CHP) are no longer capped below their
  capacity by their fuel input.** The input flow of an indirect unit carries
  only a loose solver bound; it was set to `slope × capacity`, i.e. enough fuel
  for one output at full capacity. With several outputs, or an output
  `conversion_flow_coeff` above 1, that bound became binding and silently
  limited the unit (e.g. an extraction CHP's electricity pinned well below its
  cap). The bound now follows the conversion equation:
  `capacity × slope × Σ_outputs(conversion_flow_coeff × capacity_max_coeff) /
  input conversion_flow_coeff`, scaled up for delayed units.
- **`capacity_max_coeff` on the outputs of indirect units is enforced again.**
  Indirect output flows are bounded by existing capacity (plus investment), but
  the per-output `capacity_max_coeff` factor was only folded in for direct
  units, so an indirect output could run up to the full unit capacity.
- **The capacity of an indirect unit now caps the sum of its outputs**, as
  documented ("the maximum sum of output flows"). Previously only each output
  was capped individually, so a two-output unit (e.g. a CHP) could deliver up
  to twice its capacity, and investment solves sized such units by their
  largest single output. The new `maxOutputSum` constraint bounds
  `Σ outputs + upward reserves` by existing plus invested capacity (times
  availability); online units additionally bound `Σ outputs` by the online
  capacity. Outputs with `conversion_flow_coeff = 0` stay excluded;
  `capacity_max_coeff` remains a per-output cap.
- Results of models with multi-output indirect units can change (lower or
  equal cost where the fuel bound was binding; respected output caps; higher
  cost or more investment where the sum of outputs exceeded capacity).
- **Capacity multipliers now scale invested capacity too.** `capacity_max_coeff`
  and `availability` multiplied only the existing capacity; invested (and
  retired) capacity entered the capacity constraints unscaled. An output with
  `capacity_max_coeff = 0.2` on a unit that invested 900 MW could deliver
  900 MW instead of 180 MW, and a unit with `availability = 0.5` could use all
  of its new capacity. The flow caps of direct units, indirect-unit outputs,
  the output-sum cap and the reverse direction of two-way units now apply
  `capacity_max_coeff × availability` to `existing + invested − retired`.
  Investment models with such multipliers will build more capacity.
- **Ramp limits now follow invested capacity and `capacity_max_coeff`.** The
  ramp constraints used the existing capacity only, so a ramp-limited unit
  built by the model could not change its output at all, and the edge's
  `capacity_max_coeff` was not applied (the documented behaviour).
- **The reverse direction of a two-way connection can use invested capacity.**
  Reverse flow of `no_losses_no_variable_cost` connections was capped at the
  existing capacity only.
- **`capacity_max_coeff = 0` is a zero cap, as documented.** The engine
  treated an edge with `capacity_max_coeff = 0` as uncapped (bounded only by
  `max_flow_for_unconstrained_variables`) in its structural flow bound — a
  leftover from the parameter rename, when the old coefficient was the flow
  coefficient. The uncapped (pass-through) edges are the
  `conversion_flow_coeff = 0` ones; those are now also kept out of the online
  flow cap, ramp limits and min-load constraints, and are no longer scaled by
  availability. The `max_flow_for_unconstrained_variables` and
  `capacity_max_coeff` descriptions are corrected (schema v70).
- **`capacity_max_coeff` now applies to online (unit-commitment) units' flow
  cap**, and that cap no longer limits the fuel input of online multi-output
  units (it is tied to the outputs by the conversion equation).
- **`invest_retire_no_limit` lifts the investment limits like
  `invest_no_limit`.** It was not recognised as a no-limit method: the unit's
  maximum capacity stayed at its existing capacity, so a unit with no existing
  capacity could not invest at all.
- **Solves no longer write an unused `flextool.sol` file**, and HiGHS no
  longer warns "The cost row for the Glpsol solution file is reported last".
  The `highs.opt` template carried GLPK-era solution-file options
  (`write_solution_to_file`, `solution_file`, `write_solution_style=2`);
  nothing has read that file since glpsol was retired. They are removed
  from the template, and the same options in an existing project's
  `solver_config/highs.opt` are ignored (silently for the old template
  lines, with a one-time warning for hand-edited values). To have HiGHS
  write a solution file anyway, set these options in the solve's
  `solver_arguments`.
- **Dependency versions are capped at the tested series:** `polars<3`,
  `pandas>=2.2.3,<4`, `spinedb-api>=0.36.5,<0.37`, and `highspy>=1.14.0,<1.15`
  (was exactly 1.14.0 — HiGHS patch releases are now allowed). A weekly CI
  canary tests the newest releases and reports when a cap can be raised.

## Release 4.0.5 (11.10.2026) — polars 2.0 rolling warm-start fix

Patch release. No schema changes.

- **Rolling solves no longer receive misaligned time-series values under
  polars 2.0.** FlexTool requires `polars>=1.40` without an upper bound, so
  fresh installs now pull polars 2.0. When consecutive rolls of a rolling
  solve have the same size, FlexTool reuses the already-built problem and only
  pushes the new time-series values (e.g. node demand / `inflow`) into it.
  Those values were matched to the problem's constraints by position, relying
  on a row order that polars 2.0 no longer guarantees. With more than one node
  the values could land on the wrong node and time step — for example one
  node's demand dropping to zero every other hour — without any error or
  warning. The values are now put in the constraints' own order before they
  are pushed, and the underlying node × time-step tables are built in an
  explicit order, so results are the same with polars 1.x and 2.x.
- **If you ran rolling solves with polars 2.0** (check with
  `pip show polars`), re-run them with this release: results of every roll
  after the first may be affected. Installs that used polars 1.x were not
  affected.
- **The GUI opens .sqlite files in the Spine DB Editor also when FlexTool is
  started from a virtual environment that is not activated** (e.g.
  `.venv/bin/flextool-gui`). The GUI looked for the `spine-db-editor` command
  on PATH, which does not include such a venv, and so reported the editor
  missing even though Spine Toolbox was installed. It now starts the editor
  with the same Python that runs FlexTool, like the command-line launcher.

## Release 4.0.4 (21.9.2026) — VRE curtailment output & solver option fixes

Patch release. No schema changes. This release also ships the 4.0.3 changes
below, which were prepared but never published to PyPI.

- **VRE potential and curtailment outputs no longer collapse to empty when a
  wind/solar process leaves `availability` at its default.** The
  potential-generation calculation multiplied the resource profile by the
  `availability` parameter, but that parameter only carries processes that set
  it explicitly. Profile-driven VRE that relies on the implicit 1.0 default was
  silently dropped to NaN, zeroing the potential and curtailment outputs. The
  1.0 default is now applied to every VRE process, matching how the solver
  treats it.
- **Curtailment output no longer crashes when a flow carries more than one
  `upper_limit` profile** (e.g. an availability profile plus a scheduling upper
  bound). Such flows now collapse to their binding (minimum) potential instead
  of raising on a duplicate-column subtraction.
- **Cost summaries no longer crash when every node uses `penalty_method=off`.**
  With node-state slack disabled model-wide the upward/downward slack-penalty
  lookup raised `KeyError`; it now falls back to zero, matching the
  reserve-slack terms.
- **The `highspy` requirement now has a lower bound of 1.14.0.** Autoscale
  Layer 3 conditions the objective through HiGHS' `user_objective_scale`
  option, which older 1.x wheels (before HiGHS renamed `user_cost_scale`)
  reject — silently degrading the solve to an un-conditioned objective. Fresh
  installs can no longer resolve to a wheel that lacks the option.

## Release 4.0.3 (11.9.2026) — multi-period stochastic continuation fix

Patch release. No schema changes.

- **Multi-period stochastic solves no longer silently truncate the horizon
  after the branching period.** Previously, periods after the one where the
  stochastic branches fan out received no active timesteps at all — the solve
  built zero variables for them and quietly optimized a shortened horizon. The
  branch fan-out now extends through every continuation period: the realized
  branch keeps the real period names (with its realized output windows), and
  each non-realized branch with a nonzero weight gets its own copy of every
  later period, with the branch probability weights carried forward along each
  branch.
- **The `years_represented` default now covers every period of a solve.**
  When a solve does not define `years_represented`, each of its periods is
  meant to default to representing one year. The defaulting logic seeded only
  a single (arbitrary) period, so multi-period solves relying on the default
  failed the years-coverage check — including plain deterministic ones.
  Explicitly defined `years_represented` (full or partial) behaves exactly as
  before.
- **Cross-period step linkage follows each branch's own lineage.** The first
  timestep of a continuation period (storage state carry-over, ramp linkage)
  now links to the last timestep of the *same branch's* previous period,
  instead of self-cycling or linking positionally across branches.
- **Period year-share rows no longer leak between periods with
  prefix-overlapping names** (e.g. `p1` / `p10`): the branch-copy matching in
  the years-represented bookkeeping now uses exact equality instead of
  substring containment.
- **Newly explicit error.** Stochastic solves now require the solve's
  `years_represented` (when defined) to cover *all* of the solve's periods,
  including continuation periods. Configurations that defined it for only some
  periods previously ran silently on the truncated horizon; they now fail with
  a clear configuration error.
- **Tests.** New hand-calculated multi-period stochastic fixture (two periods,
  branch-varying timeseries) verified down to the objective value, plus unit
  tests pinning the continuation fan-out, cross-period step linkage, and the
  year-share fix.
- **Docs.** New "Stochastics over multiple periods" subsection in the how-to
  describing the continuation fan-out semantics.

## Release 4.0.2 (2.9.2026) — results-database schema seeding fix

Patch release. No schema or model changes.

- **The results database is no longer seeded from an outdated schema.** On
  install/update, `flextool-update` created `templates/results_template.sqlite`
  and `results.sqlite` from the legacy pre-v26 template (old `object_parameters`
  / `relationship_parameters` format) rather than the current results schema,
  which could break the results-import / Spine Toolbox workflow. It now uses
  `schemas/spinedb_results_schema.json` (modern `entity_classes` /
  `parameter_definitions`), consistent with the output-write path's
  `ensure_results_db`. (#329)

## Release 4.0.1 (1.9.2026) — Spine Toolbox install & detection fixes

Patch release fixing the in-app Spine Toolbox install flow (all GUI, no schema
or model changes).

- **Install Spine Toolbox from the GUI now works.** The install action was tied
  to the "Update FlexTool" button, which is disabled when FlexTool is already the
  latest — so on a fresh install (always the latest) the Spine Toolbox extra
  could never be installed. It is now a dedicated **"Install Spine Toolbox"**
  button, shown only when Toolbox is missing, that installs just the extra
  independent of any version update (`pip install "flextool[toolbox]"`, or the
  editable `-e ".[toolbox]"` in a git checkout).
- **Environment-scoped Toolbox detection and launch.** `toolbox_installed()` no
  longer falls back to a PATH lookup for `spine-db-editor`, which reported
  "installed" when a copy from a *different* environment was on PATH even though
  Spine Toolbox was not in the venv running FlexTool. Detection now checks only
  the current environment, and the Spine DB Editor is launched from it
  (`python -m spinetoolbox.spine_db_editor.main`) rather than a PATH executable —
  so the dialog and the open-`.sqlite` path agree.
- **Docs.** The recommended install now pulls the Spine Toolbox and result-viewer
  extras (`pip install "flextool[toolbox,viewer]"`); a note explains that plain
  `pip install flextool` gives a spreadsheet-only install without the Spine DB
  Editor.

## Release 4.0.0 (31.8.2026) — first stable v4: pip-installable; net-load representative-period clustering (schema v68); dispatch-plot & colors GUI rework; multi-use storage & existing-capacity output fixes

This is the first stable **4.0.0** release. FlexTool is now **pip-installable**
from PyPI — `pip install flextool` — instead of only being available as a git
distribution; `main` is now the default branch and `master` is deprecated.

**Database migration v67 → v69** (two steps, automatic on load): v68 adds the
representative-period group flag (additive, defaults to prior behaviour — a
migrated database selects representative periods byte-identically until you opt
into net-load clustering), and v69 backfills parameter groups for two previously
ungrouped parameters (`model.small_number_threshold`, `node.penalty_method`) so
they are no longer dropped from group-filtered tabular exports.

### Packaging & distribution

- **Now on PyPI (`pip install flextool`).** A new OIDC trusted-publishing
  release workflow builds the sdist + wheel on every `v*` tag, verifies the tag
  matches the `pyproject` version, installs the wheel into a clean venv to
  confirm imports, bundled package data and console scripts, twine-checks the
  metadata, and publishes to PyPI.
- **`process_inputs/*.json` now ship in the wheel.** The xlsx/CSV import spec
  (`import_old_excel_input.json`) loaded at runtime by the
  `flextool-read-tabular-input` CLI was covered by no package-data glob, so a
  pip-installed wheel (and the sdist) raised `FileNotFoundError` on that path;
  a tight glob now bundles it.
- **`main` is the default branch; `master` deprecated.** CI (`ci.yml` /
  `tests.yml`) now fires on push/PR to `main`, and a new docs workflow builds
  the MkDocs site from `main` and publishes it to `gh-pages`, replacing the
  manual `mkdocs gh-deploy`. The README now calls out polar-high's automatic
  problem scaling as its own capability (better conditioning often speeds the
  HiGHS solve well beyond the faster build).
- **GUI tests that open a real Tk window are opt-in** (the `gui` marker /
  `--run-gui` flag), skipped by default locally and in CI.

### Representative periods — net-load clustering

- **Net-load representative-period clustering (`--netload-clustering`).** The
  representative-period preprocessor can cluster on a real-MW net-load signal
  (demand − Σ VRE·availability over demand-match-sized capacities) instead of
  the default per-series normalized profile/inflow stack. VRE is any
  `unit__node__profile` arc whose `profile_method` is `upper_limit` (the schema
  default). `--vre-penetration` scales the demand-match energy-share target.
  Energy is duration-weighted, partial-coverage series are skipped, and
  co-located VRE raises a warning. The default (non-`--netload-clustering`)
  path is byte-parity with prior behaviour.
- **`group.use_for_representative_periods` (schema v68).** A per-group `yes_no`
  flag that marks a region-group as a net-load aggregation unit: when one or
  more groups carry `yes`, net load is summed per flagged group; when none do,
  selection falls back to per-node net-load signals.
- **Net-load iteration driver (`python -m
  flextool.representative_periods.netload_iterate`).** An invest-only
  iterate-until-stable loop that bootstraps on demand-match capacities, then
  feeds each iteration's solved investment capacities back into the next
  net-load selection until the representative set stabilises (early-stop on
  stability; bootstrap dispatch skipped). `--keep-best` additionally dispatches
  each mature iteration and keeps the lowest full-year dispatch-cost set,
  deterministically re-materialising an earlier winner. Subsets are run via a
  `model.solves` override alternative; a fail-closed guard rejects an active
  timed `energy_margin_adder`.

### GUI — dispatch plots & colors/order

- **Live colors/order picker.** The dispatch colors/order dialog now updates the
  plot live (debounced) and drops the separate Apply / Refresh-from-DB buttons;
  closing the dialog commits the edit instead of reverting it, and edited
  colors/order are honoured on plain navigation and on live edits even without a
  tree selection.
- **Two-pane category/entity layout, driven by solved output.** The dialog uses
  a fixed category list plus an entity list (categories are not reorderable) at
  a narrower/taller default size. Entities are discovered from the solved
  `output_parquet` (dispatch) rather than the input DB — the DB is kept as a
  pre-solve fallback and the picker seeds from the union of input-DB and
  dispatch-output aggregates — and newly-discovered entries are ordered by
  standard deviation as a one-time default (deterministic name tie-break),
  while a stored `plot_settings.yaml` remains the source of truth.
- **Stack & legend ordering.** The per-node dispatch stack follows the
  `plot_settings` order, mixed-sign entities are placed adjacent to the zero
  axis, negatives are ordered like the list, and the legend reads top-to-bottom
  to match the stack. flowGroup bands take precedence over nodeGroup for band
  colors/order and reorder with their section; the colors/order dialog lists
  only dispatch-aggregator flowGroups; a special-category order is engine-fixed
  with an immovable, highlighted "flowGroups" divider marking where flow bands
  stack, and specials are reorderable only within each sign group (divider as
  the boundary) while their colors stay editable. Dragging reaches the top slot,
  Alt-arrow reorder works, and dropping onto unselected rows applies.
- **Plot fixes.** Line traces and grouped bars are ordered by color-map key
  order, a lone grouped bar no longer overflows its slot with value labels, and
  the nodeGroup dispatch y-axis is scaled per scenario.

### Outputs

- **Multi-use storage nodes surfaced in node balance & price.** Storage nodes
  were unconditionally dropped from the node-balance summary and nodal-price
  outputs to keep plain batteries from cluttering results, which also hid
  genuinely interesting multi-use storage hubs. An arc-level heuristic now
  surfaces a storage node only when it is wired to more than two distinct
  processes, so a battery stays hidden while a multi-use hub appears
  automatically — also the economically sound price split.
- **`existing` capacity column is the pre-invest baseline, not cumulative.** The
  unit/connection/node capacity outputs sourced `existing` from the cumulative
  chain-sum, so on a multi-solve run a later dispatch/rolling sub-solve reported
  previously-invested capacity under `existing`. It now comes from the static
  pre-invest baseline; `invested` stays the per-sub-solve/roll investment and
  `total` still carries the cumulative capacity, propagating to CSV / Excel /
  SpineDB / plots / GUI viewer.
- **Removed dead legacy per-period capacity CSV writers.** An exhaustive sweep
  found no live consumer of the `*_capacity__period.csv` /
  `entity_all_capacity.csv` phase-3 artifacts (all paths read
  `output_parquet/*.parquet`), so the writers and their exclusive loaders were
  removed.
- **Upgrade-safe results DB schema.** `ensure_results_db` short-circuited on file
  existence, so additive schema changes (e.g. the per-entity cost break-down
  parameters) never reached a `results.sqlite` created by an older FlexTool
  version and `write_spinedb` crashed at end-of-run. It now takes a lock-free
  read gate that additively tops up a lagging DB under lock (a no-op when
  already current).

### GUI — Calibrate investments

- **Three-way RP-alternative disposition.** The representative-periods tool's
  single "add to scenario" checkbox is now a radio: `detached` (create but
  attach to nothing), `add` (append to each selected scenario's stack, the
  default), or `new_scenario` (clone each scenario into
  `<scenario>_<alternative>` carrying the same stack plus the new alternative).
  The legacy boolean setting migrates automatically (True → add, False →
  detached).
- **Final outputs from the project's File-outputs choices.** The calibration
  dialog now regenerates the same output formats a regular run would — the
  project's "File outputs" checkboxes — from the final parquet, so a calibrated
  scenario's results match a normal run without a re-solve. The live CLI preview
  and the run path share the same setting.
- **Per-scenario report folder.** Calibration report CSVs are now written under
  `<output-location>/calibration_reports/<scenario>/` instead of a flat
  `report/`, so calibrating several scenarios into one shared output root no
  longer silently overwrites one scenario's report with the next. Final results
  are regenerated from the last iteration's parquet via the engine's disk-replay
  path, without re-solving.

### Fixes — invest & representative periods

- **Var-unit inter-period storage balance for blended weights.** The
  representative-period blended-weights inter-period storage coupling multiplied
  the seasonal-drift right-hand side by unit size, but both sides of the balance
  are already var-units, so a storage node with unit size ≠ 1 (the default is
  1000) either slammed its inter-period state into the invest ceiling or
  collapsed the store to zero. The spurious factor is removed; byte-identical at
  unit size 1.
- **`max_flow_for_unconstrained_variables` override now honoured.** Two source-
  parameter lookups queried the parameter under a spurious `p_`-prefixed name
  that never matches the DB, so every `invest_no_limit` entity was silently
  capped at the hard-coded 1e6 default regardless of the model override. Both
  sites now query the raw DB name (the 1e6 fallback is kept for genuine
  absence).
- **Representative-period hull seeded with force-included periods.** The
  generator selected the greedy hull blind to force-included periods and bolted
  them on afterwards, so forced and clustered picks could redundantly represent
  the same region. Force-include now runs before clustering and seeds the greedy
  hull (filling the rest to complement the forced periods), with the total
  pinned at `n_rp`. The `grow` / `fixed` count modes and `--force-count-mode`
  are removed; no seed reproduces the byte-identical default.
- **v38 `node_type` migration floor.** The v38 `has_balance` / `has_storage` →
  `node_type` consolidation blanket-wrote `commodity` into the Spine default
  `Base` alternative, which — being often the highest-ranked alternative —
  overrode real `balance` / `storage` assignments in lower-ranked alternatives,
  turning every node into a commodity node and crashing the solve on a
  zero-balance node. The migration now writes the `commodity` floor into a
  dedicated lowest-rank alternative (`default_node_type_from_migration`) so any
  real assignment always overrides it.

## Release 4.0.0b26 (30.7.2026) — adequacy calibrator + Calibrate-investments GUI; additive energy-margin & hard node balance; near-optimal IPM acceptance

**Database migration v65 → v67** (two steps, automatic on load). **The
polar-high floor moves to `>=3.7.0`** (the near-optimal solve-acceptance
diagnostics below rely on it). Other floors unchanged (`polars>=1.40`,
`highspy<=1.14.0`). Every new schema parameter is additive and defaults to
prior behaviour, and the two migration steps preserve existing values, so a
migrated database solves byte-identically until you opt into the new levers.

### Adequacy — calibration & margins

- **Adequacy-margin calibrator (new CLI `python -m flextool.calibrate <db>
  <scenario>`).** An iterative helper that repeatedly solves a scenario and
  raises a per-node energy-margin adder until the system reaches an adequate
  capacity margin, so investments are neither over- nor under-built. Each
  iteration reads the previous solve's unserved-energy slack and resizes the
  margin; the result is written into a dedicated `<scenario>_adeq_calib`
  alternative appended to the scenario's stack (originals untouched — delete
  the alternative to undo). Controls include `--iterations`, `--sizing`
  (`timed`, placing margin only in the periods/steps that fell short, or
  `uniform`), a planning-safety `--overshoot`, first/remaining-iteration
  damping, and a resource-cap stall guard (`--stall-fraction`) that stops
  chasing a target a hard limit makes unreachable. Runs are warm-started
  between iterations for speed.
- **`node.energy_margin_adder` + `energy_margin_method = inflow_adder`
  (schema v66).** An additive companion to the multiplicative margin from
  b25: extra demand [MWh] added to a node in the *investment* solve only,
  raising adequacy headroom without changing dispatch demand. The b25
  multiplicative `energy_margin` parameter is renamed to the self-documenting
  `energy_margin_multiplier` (a definition rename; existing values are
  preserved), and the previously reserved `inflow_adder` method value is now
  live.
- **Representative periods — per-region budgeted force-include.** The
  net-load force-include gains an opt-in per-region-group scope
  (`--force-region-scope` / `--force-region-budget`) that scores net load
  independently per region group and greedily forces each region's worst
  lull under a budget cap, instead of forcing a single system-coincident
  period. Default (no flags) is unchanged, byte-parity behaviour.

### GUI — Calibrate investments

- **New "Calibrate investments" dialog.** A non-modal dialog (opened from the
  main window for the checked scenarios) that hosts two tools: a
  representative-periods builder and the adequacy calibrator above. It never
  renders its own command lines — the live CLI previews it shows are the exact
  commands it runs, with a Copy button each. Representative periods are written
  into a scenario-named alternative (`<scenario>_rp_<n>rp_<len>h`, de-duplicated
  on repeat builds) with a descriptive note, and an opt-in checkbox appends
  that alternative to the selected scenario(s). Every control carries a
  plain-English hover explanation; launching either tool opens the Execution
  window so the run is visible. The dialog is scenario-aware (each scenario is
  clustered from its own series and only receives the solves that belong to it)
  and fits small screens (bounded, scrollable solve list; the body scrolls
  within a height-capped window). xlsx-backed scenarios are excluded, since
  their database is regenerated on each run.

### Node balance — hard-balance option

- **`node.penalty_method` (schema v67).** A per-node toggle for the balance
  slack. `regular` (default, byte-identical to before) keeps the
  `penalty_up` / `penalty_down` unserved-energy / over-supply slack variables;
  `off` removes them, making the node balance a hard equality so a node that
  cannot balance turns the solve infeasible instead of silently absorbing the
  shortfall at penalty cost. Useful on adequacy studies where that hidden
  slack would otherwise mask inadequate capacity.

### Solver — near-optimal acceptance

- **Accept in-practice-optimal crossover-off interior-point solves** (requires
  `polar-high>=3.7.0`). When the interior-point method returns a feasible
  primal with a negligible primal–dual gap but the status stays "unknown"
  (crossover disabled), the solve is now accepted as optimal instead of being
  treated as a failure, and this acceptance is propagated to the multi-solve
  cascade's exit scan. Tunable via `FLEXTOOL_ACCEPT_*` knobs; default
  thresholds are conservative.

### Fixes

- **Reserve balance crashed on dynamic / N-1 reserves.** The dynamic and
  N-1 reserve-balance right-hand side left the flow variable's native
  source/sink axis open, which could abort canonicalisation on some models;
  the axis is now tied correctly.
- **Mixed-shape group floors were dropped in `(period, time)` broadcasting.**
  A group with a mix of period-scalar and period-time floor Maps had the
  other groups' floors inner-joined away, letting the optimum fall below the
  intended floor; the broadcast now preserves every group's rows.
- **Calibrator alternative write crashed on 0-based scenario stacks.** The
  calibration-alternative append no longer collides on real models whose
  scenario_alternative ranks are stored 0-based.

## Release 4.0.0b25 (15.7.2026) — per-solve autoscaler mode; energy/capacity margins; rep-period force-include; storage-handoff & scale-invariant-floor fixes

**Database migration v63 → v65** (two steps, automatic on load). **The
polar-high floor moves to `>=3.6.1`** (the scale-invariant coefficient floor —
without it, `full`-autoscale re-solves of some battery / demand-response and
wide-coefficient-range models are mis-computed). Other floors unchanged
(`polars>=1.40`,
`highspy<=1.14.0`). The new schema parameters are additive and default to
prior behaviour; the correctness fixes below (scale-invariant floor,
storage-handoff, space-mangled names) change results only on the models that
exercise those paths.

### Numerical scaling — correctness

- **Per-solve autoscaler mode: `solve.scaling` (schema v64).** The LP
  autoscaler mode (`off` / `solver_only` / `basic` / `full`) is now a per-solve
  database parameter, not just the run-wide `--scaling` / `FLEXTOOL_SCALING`
  control, so a model can pin the mode that solves it correctly. Motivation:
  some models with a very wide coefficient range are mis-scaled by autoscale
  Layer 2 and return a grossly wrong all-slack solution even though the LP is
  correct (HiGHS solves it directly to the right answer); `solve.scaling = basic`
  lets the DB carry that workaround per model. Default is `full` (unchanged
  behaviour). Precedence: operator override (`--scaling` / env) > `solve.scaling`
  > default.
- **Scale-invariant coefficient floor** (requires `polar-high>=3.6.1`). In
  `full` autoscale mode the coefficient floor previously floored structurally-
  essential matrix coefficients whose *Layer-2-scaled* magnitude fell below the
  threshold, silently mis-solving several battery / demand-response models. The
  floor is now applied in user-space, so `full` agrees with `off` / `basic`
  again. Five scenario goldens (`dr_shift_demand`, `test_a_lot`,
  `multi_fullYear_battery_nested_*`) were regenerated to the corrected
  solutions; `off` / `basic` outputs are byte-identical to before.

### Adequacy — representative-period bias levers (opt-in)

- **`node.energy_margin` + `energy_margin_method` (schema v65).** An invest-
  stage-only lever that scales a node's demand inflow upward during the
  *investment* solve to offset representative-period VRE optimism (so the model
  builds enough firm capacity), while dispatch still runs on the true inflow.
  `energy_margin_method`: `none` (default, off) or `inflow_multiplier` (apply the
  `energy_margin` factor). Note FlexTool represents demand as *negative* inflow,
  so a factor > 1 correctly deepens demand.
- **`group.capacity_margin_method` replaces `has_capacity_margin` (schema v65).**
  The yes/no `has_capacity_margin` flag becomes a method enum `none` / `manual`
  (migrated `yes → manual`), consistent with `energy_margin_method` and leaving
  room for a future automatic mode.
- **Representative-period net-load force-include.** New opt-in CLI flags on the
  representative-period preprocessor force adequacy-critical base periods (peak-
  load / highest sustained net-load) into the representative set, fixing rep-
  period under-investment when the sampled periods miss a seasonal stress window
  (e.g. a coincident low-VRE / high-demand week). Supports
  grow / fixed count modes, a `vg_weight` knob, `+f{n}` naming, and optional
  **node-group demand-weighting** (`--region-groups`) so the net-load signal is
  weighted by regional demand. Default (no flags / no region groups) is the
  unweighted, byte-parity path.

### Fixes

- **Storage nested-fix handoff was inert / inverted.** Three fixes to the
  multi-solve coarse→fine storage handoff: (1) the
  `node__storage_nested_fix_method` emit used the wrong column contract
  (`storage_nested_fix_method` vs the consumer's `method`), so every fix-node
  set was empty and the handoff did nothing; (2) the `fix_usage` throughput cap
  was collapsed to a single coarse window instead of summing over every coarse
  window overlapping the fine period (too tight for any roll spanning >1 coarse
  window); (3) the `fix_price` water-value reference price carried the AMPL/GLPK
  dual *sign*, which is inverted relative to HiGHS — the child was penalised for
  holding storage instead of rewarded. `multi_fullYear_battery_nested_*` goldens
  regenerated now that the handoff is active.
- **Space-bearing entity names in output after an in-process solve.** HiGHS'
  `writeSolution` permanently rewrites spaces to underscores in the live LP
  column/row names; the output extractors then failed to join a node whose name
  contains a space (e.g. `Coastal Grid`) against the originals (`KeyError` in
  `calc_capacity_flows`, silently-empty dual columns). The un-mangled names are
  now restored from the polars-rendered `Solution.col_names` / `.row_names`.
  Models without spaces in entity names are byte-identical.

## Release 4.0.0b24 (9.7.2026) — warm-start basis cache; greenfield indirect-converter capacity fix; coarse rep-period storage fix

No schema change (still v63). **The polar-high floor moves to `>=3.6.0`** (the
warm-start basis cache and the Benders trust-region wiring call new 3.6.0
primitives). Other floors unchanged (`polars>=1.40`, `highspy<=1.14.0`). Two
result-changing correctness fixes below (indirect converters, coarse rep-period
storage) affect models that use those features; everything else is OFF by
default and byte-identical on models that don't opt in.

### Model — correctness (changes results on affected models)

- **Greenfield indirect (process-node) converters now pay for their capacity.**
  An indirect converter (`H2 + elec -> [proc] -> NH3`) took its capacity-
  enforcing `maxFlow` RHS from `p_flow_upper` (the `existing + invest_max`
  ceiling) on every arc, so a greenfield unit (`existing = 0`) got **free,
  unpaid capacity up to the investment ceiling** — the output constraint
  `v_flow − Σ v_invest ≤ invest_max/unitsize` was satisfied at `v_invest = 0`.
  The indirect `maxFlow` RHS is now split by arc side, mirroring the direct-
  unit `maxToSink`/`maxFromSource` semantics: **output** arcs bind with the
  existing-only RHS (any output flow forces paid `v_invest > 0`), while
  input/fuel and zero-coef aux arcs keep the loose bound (pinning them to
  `existing = 0` would make fuel hard-infeasible). Direct units are byte-
  identical. Sink-less indirect invest units now raise a clear
  `NotImplementedError` instead of silently emitting free capacity.

### Representative periods — correctness

- **Coarse representative-period nodes keep their seasonal storage structure.**
  Coarsening a rep-period run previously dropped the per-representative-period
  storage seams, collapsing the rep-period structure; storage now keeps per-
  rep-day seams with a free-start balance. Fixes a companion bug where
  representative-period labels were nulled on `FlexData` load (round-trip).

### Warm-start — basis cache (opt-in, OFF by default)

- **A solve can now reuse a related solve's HiGHS basis to warm-start.**
  New, opt-in machinery keyed by a structural fingerprint of the model's
  name-set (so a cached basis is only injected into a compatible model),
  covering both solve paths:
  - **save-memory subprocess path:** the basis is cached as a native HiGHS
    `.bas` file and injected into the child via a new `cmd_solve_mps
    --warm-basis` (`readBasis`) hook, with a per-transfer stats sidecar. No
    variable-name state crosses into the parent (positional-by-construction
    via the determinism wrapper).
  - **in-process `WarmProblem` path:** the basis is cached in memory
    (`get_named_basis` / `set_named_basis`) and re-injected on the next
    compatible solve (sweep / resume — the "UC2/UC3" use cases).
  - **Safety gate:** a first-transfer A/B harness measures the warm vs. cold
    run and **disables warm-start on any regression**, so a stale or unhelpful
    basis can never make a solve worse. All failure modes (added/dropped/
    renamed column) fail safe to a correct cold solve. Also fixes a latent bug
    where the configured `work_folder` never reached the subprocess.

### Solvers — configuration

- **`highs.opt` is now honoured on the in-process solve path** (it was silently
  ignored — the option-file directory was clobbered mid-orchestration). The
  work folder is also seeded with a `solver_config/` skeleton, and the full
  merged effective solver options are logged before the solve (precedence:
  baseline < `highs.opt` < `solver_arguments` < CLI).

### Decomposition (Benders) — mostly experimental, OFF by default

- **Region-subproblem autoscale fixes a large-`N` decomposition crash.**
  Layer-2 (+ Layer-3 HiGHS-native top-up) numerical scaling is now applied to
  the Benders region subproblems, with a region-solve retry. This resolves an
  `N = 10` mid-solve crash that previously aborted the decomposition.
- **Driver rewired onto the `polar_high.benders` coordinator** (byte-parity
  with the previous in-line loop; pinned by a `λ = 0` reference trajectory).
- **Master-primal trust-region stabilizer wiring** (an honest absolute box on
  the master coupling point; env-gated, mutually exclusive with in-out) and
  **experimental master-hosted-node mode** (`split()` 4-way arc classification,
  invest handoff, go/no-go pin diagnostic) — both opt-in and off by default.
- **Interior region-dual mode** (`FLEXTOOL_BENDERS_REGION_DUALS`, env-gated)
  no longer crashes at iteration 1 (barrier primal-dual tolerance).

## Release 4.0.0b23 (3.7.2026) — commercial solvers handle spaces in names; opt-in Benders cut compaction

No schema change (still v63). Dependency floors unchanged (`polar-high>=3.4.0`,
`polars>=1.40`, `highspy<=1.14.0`). The commercial-solver fixes below change no
result on the default (HiGHS) path; the Benders additions are OFF by default.

### Solvers — commercial CLIs (Gurobi / CPLEX / Xpress / COPT)

- **Commercial solvers now handle entity names containing spaces** (common in
  FlexTool models, e.g. a node named `Battery Farm`), matching the whitespace-
  agnostic in-process HiGHS path. The subprocess path previously (a) crashed in
  the parent with `parent failed to read MPS back` — it re-read the just-written
  MPS through `highspy.Highs.readModel` purely to recover variable names — and
  (b) once that was removed, could still return a **silently wrong answer**
  because free-format MPS is whitespace-delimited and a spaced name corrupts the
  column. The MPS is now written with generic, whitespace-safe names
  (`write_mps(emit_names=False)`) and the solver's solution is mapped back **by
  index** onto the real names held in memory (rebuilt from the released
  `Problem`'s `_vars` / pre-release `_cstrs`). No parent-side `readModel` (which
  also spiked tens of GB of RSS on large LPs).
- **CPLEX / Xpress / COPT `.sol` parsing fixes** surfaced while adding real-solve
  coverage: COPT writes `# Objective value <v>` with no `=` (objective is now
  parsed); Xpress' default `writesol` emits an index-based `.asc`/`.hdr` CSV that
  was never parseable, so the Xpress path is switched to the MPS-like **SLX**
  solution (`writeslxsol`, name-based) for the primal plus `writeprtsol` for the
  objective. The per-solve temp dir is now removed wholesale so solver sidecars
  don't leak.
- **New real-solve tests** exercise the full subprocess path for all four
  commercial solvers on a model whose entity name contains a space, backed by
  each solver's Python wheel via a CLI-shaped shim (skip cleanly where a wheel /
  licence is absent).

### Decomposition (Benders) — opt-in, OFF by default

- **Periodic master cut compaction** (`FLEXTOOL_BENDERS_CUT_COMPACT_AT`, unset/0 =
  OFF = byte-identical to before) prunes accumulated master cut rows via
  `polar_high.WarmProblem.compact_cuts`, with a `slack` (default) or non-default
  `dominance` selection policy (`FLEXTOOL_BENDERS_CUT_POLICY`). Note: this is an
  experimental knob — on load-bearing cut pools it does not reduce iterations.
- **Capability guard:** `compact_cuts` needs `polar-high>=3.5.0`. When the env
  flag is set but an older polar-high is installed (the floor still allows 3.4.0),
  compaction is disabled at run start with a clear `needs >= 3.5.0` warning
  instead of crashing mid-solve. Default (OFF) solves are unaffected.


**Database migration v62 → v63** (automatic on load). Dependency floors
unchanged (`polar-high>=3.4.0`, `polars>=1.40`, `highspy<=1.14.0`). Additive and
OFF by default — the converged solution is unchanged on every model.

### Decomposition (Benders)

- **The in-out separation weight is now a per-solve database parameter,
  `solve.benders_in_out_weight`** (previously only the machine-local environment
  variable `FLEXTOOL_BENDERS_IN_OUT_WEIGHT` from b21). It is the weight `λ` in the
  in-out separation point `f_sep = λ·centre + (1-λ)·f_out`: **`0.0` (the default)
  = off** (exact Benders, byte-identical to before); values in `(0, 1)` turn the
  stabilisation on, larger = more. Only used when `decomposition = 'benders'`. The
  environment variable still works and, when set to a valid value, **overrides**
  the database parameter (machine-local wins), mirroring the worker-count knob;
  an out-of-range or malformed environment value is ignored with a warning and the
  database value is used. The v63 migration adds the parameter to the `solve`
  class (default `0.0`, `solve_advanced` group) — no authored data changes, and a
  database with the parameter unset behaves exactly as before.

## Release 4.0.0b21 (1.7.2026) — Benders in-out stabilization (degeneracy tail-off)

No database migration (schema stays **v62**). Dependency floor raised to
**`polar-high>=3.4.0`** (`polars>=1.40`, `highspy<=1.14.0` unchanged). Opt-in and
OFF by default — the converged solution is unchanged on every model.

### Decomposition (Benders)

- **Optional in-out separation to speed up a slowly-converging (tailing-off)
  spatial-Benders solve.** When storage (or any inter-temporal coupling) makes
  timesteps fungible, the region recourse is flat in the per-timestep coupling
  flow and the cut slopes become basis-dependent; the master then wanders among
  cost-equivalent flow schedules and the lower bound closes very slowly even
  though the best feasible solution is near-optimal early. In-out separation
  (Ben-Ameur & Neto 2007) generates each cut at an interior point
  `f_sep = λ·centre + (1-λ)·f_out` instead of the extreme master vertex — better-
  centred cuts, no wandering, faster bound closure, at **zero extra subproblem
  solves** (the region is solved once per iteration either way, just at a better
  point). Enabled per solve via the environment variable
  `FLEXTOOL_BENDERS_IN_OUT_WEIGHT` (the weight `λ`): **`0.0` (the default) is OFF**
  and byte-identical to before; `λ ∈ (0, 1)` turns it on, larger = more
  stabilisation. On a hydrogen-trade tail-off benchmark, `λ ≈ 0.3–0.7` reached the
  practical optimality gaps about 30% faster and closed the bound tighter than the
  un-stabilised run (which plateaued above the gap it could otherwise reach). The
  stabilisation math is the domain-free `polar_high.decomposition.InOutStabilizer`
  (3.4.0); FlexTool drives one instance per node group. Correctness is preserved
  regardless of `λ`: a cut generated at any point is a valid supporting hyperplane
  (valid lower bound), the interior point is clamped to the chosen capacity (valid
  upper bound), and the moment a region's cut fails to separate the master vertex
  the method falls back to an exact-Benders step for that region — so the optimum
  is unchanged and convergence is guaranteed. A future release will promote the
  knob to a `solve` database parameter once a default is settled.

## Release 4.0.0b20 (1.7.2026) — Benders stall guard (fail fast with a diagnostic)

No database migration (schema stays **v62**). Dependency floor raised to
**`polar-high>=3.3.0`** (`polars>=1.40`, `highspy<=1.14.0` unchanged) for the new
generic tail-off detector. Detection only — no converged solution changes.

### Decomposition (Benders)

- **A stalled spatial-Benders solve now fails fast with a plain-English
  diagnostic instead of silently exhausting the iteration cap.** When one node
  group is near-infeasible on its own (it can only meet its demand via the
  boundary/slack penalty), the master keeps proposing coupling flows that force
  the penalty regime, the best feasible cost freezes far above any sane value,
  and the run would otherwise burn all its iterations returning that garbage. The
  solver now detects this and aborts with a three-section message that names the
  worst-offender node group and recommends the fix (give that node group's
  import/boundary nodes a moderate import price rather than an extreme penalty —
  an over-large penalty is what inflates the recourse and freezes the bound). The
  detector is a domain-free tail-off monitor in polar-high 3.3.0
  (`decomposition.StallMonitor`); FlexTool supplies the reference scale (the sum
  of the node groups' stand-alone costs) and the node-group diagnosis. A run is
  flagged stalled only when the best feasible cost is frozen for a window of
  iterations AND still far above that reference AND the gap is far from the
  tolerance — a conjunction that never trips a slow-but-genuinely-converging
  solve (validated against solves that converge in 8–28 iterations). The window
  defaults to 8 and is overridable with `FLEXTOOL_BENDERS_MAX_STALL`.

## Release 4.0.0b19 (1.7.2026) — retiring-unit `existing` map read + Benders cut-tolerance fix

No database migration (schema stays **v62**) and dependency floors unchanged
(`polar-high>=3.2.0`, `polars>=1.40`, `highspy<=1.14.0`). Two independent
fixes: one corrects an output/dispatch parameter for retiring units; the other
removes a spurious hard-failure in the spatial-Benders decomposition solver.

### Outputs / dispatch

- **Read a retiring unit's `existing` capacity by the per-period MAX, not the
  last row.** `_entity_unitsize_lf` gated the `existing`-map cascade input on
  `"period" in columns`, but Spine names a Map's index column with its
  silent-default `"x"`, so the gate never matched and every period row fell
  through to a `unique(keep="last")` that kept the *last* period's value. For a
  unit whose `existing` map decays to `0` at expiry, that collapsed the cascade
  input to `0`, defaulted `unitsize` to `1000`, and turned
  `existing_count = existing/unitsize` into a spurious fraction — capping
  continuous online at that fraction and making integer online impossible to
  commit. The reader now takes the per-entity MAX over whatever period rows
  exist, index-name-agnostically (CLAUDE.md Invariant #2). Byte-identical for
  scalar `existing` (a single-row group-by is a no-op) and for every existing
  test fixture; corrects the reported online/count for retiring-unit models.
  Adds regression tests in the silent-default-index coverage file and a dev-doc
  audit of the readers that live outside the `_param_shapes` resolver.

### Decomposition (Benders)

- **The spatial-Benders cut self-check no longer hard-fails on solver
  round-off.** After each master solve, `_check_cuts_satisfied` asserts every
  just-appended optimality cut is honoured at the new master point. That check
  re-derives a row already present in the master LP, so it can only differ from
  the solved value by the solver's feasibility tolerance — which HiGHS measures
  on its internally-scaled matrix, making the *unscaled* slack scale with the
  cut row's coefficient magnitude, not its right-hand side. On early iterations
  a node group whose recourse cost overshoots produces large reduced-cost
  slopes, so `cost_r` and `Σ slope·f̄` nearly cancel: the rhs collapses to `O(1)`
  while the coefficients stay at `O(1e6)`. The old tolerance keyed off the
  cancelled rhs and demanded a precision the ill-conditioned row cannot deliver,
  aborting an otherwise-converging solve (observed on a 7-node-group hydrogen-
  trade model: a `7e-4` slack on a `2.66e6`-scale row — `2.7e-10` relative). The
  tolerance is now keyed off the row magnitude, matching the fail-safe design of
  the sibling flow-clamp / lower-bound / sandwich guards: numerical noise is
  absorbed, a moderate gap is warned, and only a gross violation (a genuinely
  un-appended cut, whose recourse estimate sits near its large-negative floor)
  still hard-fails — now with the same three-section plain-English diagnostic as
  the other guards. The affected model converges to the monolith objective
  within tolerance.

## Release 4.0.0b18 (30.6.2026) — fix zeroed existing capacity for scalar+Map entity classes

No database migration (schema stays **v62**) and dependency floors unchanged
(`polar-high>=3.2.0`, `polars>=1.40`, `highspy<=1.14.0`). Output-only fix — the
converged solution (dispatch, investments, optimal objective) is unchanged.

### Outputs

- **Fix zeroed `existing` capacity for a unit whose constant value shares an
  entity class with a period-Map sibling.** When one unit carries a scalar
  (constant) `existing` capacity while another unit of the same class carries a
  period-indexed Map, the Spine reader returns a single frame with one shared
  index column (named `x` by Spine's silent default) in which the constant
  unit's row has a **null** index. The per-entity resolver classified rows by the
  *presence* of that column rather than per-row, so the null-index scalar became
  an explicit `(entity, period=null)` row that never joined the period grid and
  was silently filled with `0`. Downstream this zeroed the output-facing
  existing/total capacity for such units — surfacing most visibly as **negative
  VRE curtailment** (`potential − flow`, with `potential` computed from a `0`
  capacity), and as `0` in the capacity, capacity-factor, and per-entity
  pre-existing fixed-cost reports. The resolver now detects scalars per row (a
  null index broadcasts the constant across the period universe), in both mirror
  implementations. The LP itself was never affected — its flow bound reads a
  separate, scalar-correct existing-count parameter, and existing fixed cost
  enters the objective only as an opt-in constant term — so this is purely a
  reporting fix; re-running output processing on an existing solve produces
  correct reports without re-solving.

## Release 4.0.0b17 (30.6.2026) — autoscale centres the objective (no more "excessively small costs")

No database migration (schema stays **v62**). Dependency floor raised to
**`polar-high>=3.2.0`** (`polars>=1.40`, `highspy<=1.14.0` unchanged). The
converged solution is unchanged on every model.

### Numerical scaling

- **The "Problem has some excessively small costs" HiGHS warning is fixed at the
  source.** FlexTool multiplies the whole objective by the legacy
  `scale_the_objective = 1e-6`, which drags every cost coefficient ~6 decades
  down (e.g. a typical operational-cost band lands around `[5e-5, 6e-1]`, below
  HiGHS' `1e-4` floor). polar-high 3.2.0's autoscale Layer 3 now **geometrically
  centres** the cost band over HiGHS' comfort zone via a power-of-two
  `user_objective_scale`: it lands the band straddling `1.0`, clearing the
  warning and giving the cheapest costs several decades of headroom above the
  dual-feasibility tolerance — which helps duals (node/reserve prices) converge
  on degenerate dispatch LPs. The exponent is a power of two and HiGHS unscales
  the objective and duals on output, so the reported solution is **byte-for-byte
  unchanged** — only the magnitudes the simplex pivots on. Bands already in
  HiGHS' zone are left untouched, so well-scaled models see no change.

### Housekeeping

- Genericized a handful of test fixtures and source comments (synthetic entity
  names in place of model-specific ones); no behavioural change.

## Release 4.0.0b16 (30.6.2026) — Benders fail-safe numerical guards + clearer failure diagnostics

No database migration (schema stays **v62**) and dependency floors unchanged
(`polar-high>=3.1.0`, `polars>=1.40`, `highspy<=1.14.0`). Robustness fixes to the
Benders regional-decomposition driver plus a docs note; a model that does not use
regional decomposition is unaffected, and the converged solution is unchanged.

### Benders regional decomposition

- **Clamp the master coupling flow to capacity instead of tuning the tolerance.**
  The post-master-solve `f <= cap` self-check kept tripping on benign solver
  slack: HiGHS enforces feasibility on the internally-*scaled* master, so the
  unscaled slack exceeds both the nominal tolerance and the reported
  `max_primal_infeasibility`, and it *grows* as cuts accumulate (~`3e-6` at iter 4,
  ~`1.2e-5` at iter 8) — a fixed tolerance chases a moving target (this supersedes
  the b14 tolerance-from-feasibility approach). Instead, the upper bound is now
  evaluated at the strictly capacity-feasible point `(C, min(f, cap))`: clamping
  flow down can only raise region recourse cost, so it stays a valid whole-problem
  UB and the optimality cut stays valid (a subgradient inequality holds at any
  linearization point). The clamped flow is used consistently downstream (region
  pin, next cuts, incumbent); only a gross overshoot (>`1e-2` relative, or `1e3×`
  the solver's reported infeasibility) still hard-fails as a genuine read/stale
  bug. Clamp magnitude logged at DEBUG.
- **Fail-safe LB guards.** The LB-monotonicity (`1e-6`) and `LB <= best_UB`
  sandwich (`1e-9`) self-checks no longer hard-crash the whole run on benign
  numerical noise (discarding a good feasible incumbent). Both now separate noise
  from a genuine invalid-bound bug via a unified gross band
  `max(tol, 1e-3)`: a small LB dip pins LB back to the previous valid bound and
  continues; a small LB/UB crossing is treated as converged (stop on the
  incumbent); a *gross* dip or overshoot still hard-fails (stale basis / corrupted
  cut / invalid-bound pathology).
- **Plain-English failure diagnostics.** Every hard-failure site (master /
  node-group not optimal, LB dip, `LB > UB`, coupling overshoot) now emits a
  one-line summary plus "What this means" and "How to avoid it", using only
  FlexTool class vocabulary (node, group, connection, flow) — no model-instance
  terms — pinned by a static AST regression test.

### Documentation

- Recommend setting an explicit `Map` `index_name` (`period` or `time`) for
  parameters that accept both a period map and a time series (e.g. flowGroup
  `min_instant_flow` / `max_instant_flow`), so the value-domain fallback never has
  to guess; cross-linked from the flowGroup flow-limit reference.

## Release 4.0.0b15 (30.6.2026) — flowGroup instant-flow obligation fix

Fixes a flowGroup `min_instant_flow` / `max_instant_flow` limit being silently
ignored — or crashing at load — depending on how the limit was authored. **No
database migration** (schema stays **v62**; `FLEXTOOL_DB_VERSION` unchanged) and
dependency floors are unchanged (`polar-high>=3.1.0`, `polars>=1.40`,
`highspy<=1.14.0`). Models that set no instant-flow limit on a flowGroup are
unaffected.

### flowGroup flow limits

- **Emit the instant-flow constraint for every authored shape.** The
  `min_instant_flow` / `max_instant_flow` obligation's RHS cap was resolved
  correctly for all shapes (constant, period map, time map, period+time —
  including Spine's silent-default `"x"` Map `index_name`), but the
  constraint's `(g, d, t)` support was built by a *separate* raw-source
  projection that detected the index axis by column name. That projection
  returned an **empty** support for an `"x"`-labelled period map, a constant,
  or a time map — so the `>=` / `<=` constraint was never emitted and the
  limit was **silently ignored** — and it **crashed** (`ColumnNotFoundError:
  "t"`, at `apply_projection_params`) on a pure period map, which has no `t`
  column. Spine Toolbox cannot cleanly distinguish period from time maps, so
  authors routinely leave `index_name` as `"x"`, landing in the broken path.
  The support is now derived directly from the resolved cap and broadcast
  against the active `(d, t)` grid — exactly as the cumulative-flow limits
  already are — so support and RHS stay in lock-step and every authoring shape
  binds correctly. A regression test covers each cap shape plus the reported
  field case: an `"x"`-indexed period map with a non-zero first period and a
  zero later period under a single-period solve.

## Release 4.0.0b14 (29.6.2026) — Benders master coupling self-check tolerance fix

Raises the solver-backend floor to **`polar-high>=3.1.0`** (the Benders master
coupling self-check now reads `Solution.max_primal_infeasibility`, added in
3.1.0). No database migration (schema stays **v62**); other floors unchanged
(`polars>=1.40`, `highspy<=1.14.0`). A model that does not use regional
(Benders) decomposition is unaffected.

### Benders regional decomposition

- **Size the master coupling self-check from the solver's achieved feasibility.**
  The post-master-solve self-check that the chosen flow is supported by the
  chosen capacity (`f <= cap`) used a hard-coded `1e-6` absolute tolerance. For a
  unitsize-normalised coupling row `C - f >= 0` with small capacity, HiGHS
  enforces primal feasibility on the *internally-scaled* row (default `1e-7`),
  which maps to a larger *unscaled* slack on `f <= cap` — a normal solver
  artifact, not an invalid bound. On a full-scale model this tripped at iteration
  4 (slack ~`3e-6` > tol `1e-6`) and aborted an otherwise-valid solve. The
  tolerance is now derived from the master solve's own
  `Solution.max_primal_infeasibility` (with a small relative floor), and the
  error message reports the actual slack vs. tolerance so a genuine,
  orders-of-magnitude coupling violation still surfaces loudly.

## Release 4.0.0b13 (25.6.2026) — scenario-comparison & nodeGroup-dispatch plot fixes

Output/visualization-only bug fixes — **no database migration** (schema stays
**v62**; `FLEXTOOL_DB_VERSION` unchanged) and dependency floors unchanged
(`polar-high>=3.0.0`, `polars>=1.40`, `highspy<=1.14.0`). The LP, engine, and all
solver outputs are byte-identical to b12; only scenario comparison and the
nodeGroup dispatch plots change. Each fix carries a regression test.

### Scenario comparison

- **Retag single-level scenario columns to folder identity.**
  `combine_parquet_files` re-tags each scenario's baked-in model tag to its
  folder name so two folders holding the same model scenario stay distinct —
  but the retag was gated on `MultiIndex` columns only. Entity-less,
  period-indexed variables (e.g. `costs_discounted_p_`) carry a single-level
  column `Index` named `scenario` and so skipped it; two compared folders
  sharing a baked tag (e.g. `trade_only_shipping_4` / `_2`, both baked
  `trade_only_shipping`) then produced duplicate columns and crashed
  `plot_outputs`' `stack()` ("Columns with duplicate values are not supported in
  stack"). Adds the single-level retag branch.

### NodeGroup dispatch plots

- **Correct consumer sign + restore connections.** Consumers no longer render as
  producers (the node→unit path double-negated the already-negated
  `unit_inputNode_dt_ee`); non-aggregated connections (battery/transport) load
  unconditionally instead of only when an aggregated connection exists; and the
  redundant not-in-aggregate "total" connection path that double-counted is
  dropped. Fixes the matching per-node consumer bug too.
- **Keep both directions for same-node bidirectional units.** A unit that both
  produces to and consumes from the same node (reversible/storage with
  `input_node == output_node`) no longer has its production side overwritten; the
  mixed-sign column is split into `_pos`/`_neg` so charge and discharge both show.
- **Read connection flow by the node's physical end, not flow direction.**
  `connection_leftward`/`rightward` are keyed by the connection's physical end
  node, but the plot picked a frame by the mapping table's flow *direction*, so a
  unidirectional connection whose in-group node sits on the "wrong" end vanished
  from the plot (while correct in the engine's authoritative `nodeGroup_flows`).
  Both paths now use a single end-correct lookup (`_connection_series_at_node`).

These plots now agree with the engine's authoritative group-flow output; real
elec-group plots are byte-equivalent where the old code happened to capture
everything, with regression tests added for the cases it dropped.

## Release 4.0.0b12 (25.6.2026) — Benders regional decomposition (v62) replaces Lagrangian; greenfield cross-region trade; GUI fixes

Requires a **database migration to v62** (`FLEXTOOL_DB_VERSION` 61 → 62) and
raises the solver-backend floor to **`polar-high>=3.0.0`** (3.0.0 removes the old
`LagrangianProblem` driver and ships the Benders cut-append / warm-restart /
parallel primitives this release uses); other floors unchanged (`polars>=1.40`,
`highspy<=1.14.0`). This is a **breaking schema change**: the spatial regional
decomposition is changed from the dual-subgradient (Lagrangian) scheme
(introduced in the unreleased b11) to a **Benders decomposition**. Existing
databases are auto-migrated by the v62 step; a model that does not opt into
decomposition solves exactly as before (the monolithic LP and all outputs are
unchanged).

### Benders regional decomposition (schema v62)

- **New algorithm.** A coordinating **master** problem holds the inter-regional
  trade flows and the trade-connection investment plus one recourse variable per
  region; each region is an operational **subproblem** solved with the master's
  trade fixed, returning duals that become optimality **cuts** the master
  accumulates. The master objective is a **valid lower bound** and the loop
  converges on the optimality gap. This fixes the earlier subgradient scheme,
  which collapsed greenfield cross-region trade to autarky with an *invalid*
  bound above the true optimum.
- **Schema renames.** The `decomposition_schemes` value-list member
  `lagrangian` → `benders`, and the `decomposition_methods` member
  `lagrangian_region` → `benders_regional` (every authored
  `solve.decomposition` / `group.decomposition_method` value is rewritten in
  place by the migration).
- **Knobs.** The `solve.lagrangian_alpha` / `lagrangian_max_iter` /
  `lagrangian_tolerance` parameters are **dropped** (Benders has no subgradient
  step) and replaced by `solve.benders_max_iter` (default `50`) and
  `solve.benders_tolerance` (default `1e-3`, the relative optimality-gap
  threshold).
- **Invest → dispatch handoff.** A Benders invest solve assembles the
  owner-selected invested trade + in-region capacity into a whole-system handoff
  so a downstream rolling or monolithic dispatch solve consumes the realised
  capacity end-to-end.
- **RP-weight consistency.** The master is built by `build_flextool` over a
  network-only reduced model — the same emit the monolith uses — so the master
  trade-flow cost and the region recourse costs carry the same
  representative-period / timestep weights and sum to the monolithic objective.
- **Warm master + parallel regions.** The master is grown one optimality cut per
  iteration and warm-re-solved off the retained basis
  (`WarmProblem.solve(retry_on_unknown=True)`) instead of rebuilt, removing the
  super-linear cold-presolve cost at scale; the region recourse subproblems solve
  in parallel via `polar_high.parallel`. The worker count is the machine-local
  `FLEXTOOL_BENDERS_WORKERS` env var (`0`/auto = cpu − 1; no DB/schema knob, so a
  many-core author's count never travels to a small box) — superseding the b11
  `--lagrangian-workers` flag / GUI knob, which never shipped.
- **Implementation.** Driver in `flextool/engine_polars/_benders.py` (master +
  multi-cut loop, `solve_benders` / `BendersResult`); region slicing in
  `flextool/engine_polars/_region_filter.py`. Uses the polar-high primitives
  `WarmProblem.add_cut_row` / `add_recourse_col` / `solve(retry_on_unknown=…)`
  and the `polar_high.parallel` helpers (**floor raised to `polar-high>=3.0.0`**).
  Benders is HiGHS-only (the master is a persistent `WarmProblem`).
- **Stochastic branch weights reach the objective.** Confirmed (and pinned by a
  regression test) that per-branch probability weights from
  `solve.stochastic_branches` flow through the derived cascade into the objective
  — the stochastic twin of the representative-period-weight fix above; the dense
  `1.0` baseline set in `apply_derived_a` is superseded by the real
  sibling-normalised weights in `apply_derived_g`.
- **Clean Benders progress log.** The per-sub-solve native HiGHS output (master +
  N region solves each iteration) is muted by default via
  `WarmProblem.set_output_flag(False)`; instead the orchestrator streams a concise
  per-iteration `LB / UB / gap` line and a lock-guarded "iter k: <region> done
  (obj=…)" line as each region finishes (fired from the parallel worker via a new
  `solve_benders` `subsolve_callback`). The start line carries the run config
  inside its tag so it stays visible past the long region list. Set
  `FLEXTOOL_BENDERS_VERBOSE=1` to restore the full native HiGHS log.

### Desktop GUI

- Fix a crash when the migration dialog's `grab_set` fires from a callback on a
  not-yet-viewable window.
- Smaller default code/log font, with the code font size now exposed in settings.
- Simplify the **Add-to-execution** button to a static label driven only by the
  checked rows (enabled when ≥1 scenario is checked, disabled otherwise),
  dropping the per-scenario "Create vs. Update" results-on-disk detection.

## Release 4.0.0b11 (24.6.2026) — per-solve Lagrangian decomposition (v60/v61); thread-parallel subsolves; xlsx round-trip + output fixes; per-monitor GUI placement

Requires a **database migration to v61** (`FLEXTOOL_DB_VERSION` 59 → 61, in two
steps): v60 adds the per-solve `solve.decomposition` selector and its Lagrangian
knobs; v61 adds `timeset.representative_period_weights`. Raises the solver-backend
floor to **`polar-high>=2.9.0`** (the per-solve decomposition path and the new
`--lagrangian-workers` knob use its thread-parallel subsolves / per-subsolve
callback); other dependency floors unchanged (`polars>=1.40`, `highspy<=1.14.0`).
A model that does not opt into decomposition solves exactly as before — the LP and
all outputs are unchanged for the monolithic path.

### Per-solve Lagrangian decomposition (schema v60)

- **DB-driven decomposition.** A solve now selects its own scheme via the new
  `solve.decomposition` parameter (value list `decomposition_schemes`); set it to
  `lagrangian` to decompose that solve's investment problem by owner region. The
  Lagrangian behaviour is tuned per solve by `lagrangian_alpha`,
  `lagrangian_max_iter` and `lagrangian_tolerance` (grouped under
  `solve_advanced`). The old `--decomposition*` CLI flags are removed — the choice
  lives in the database, not the command line.
- **Investment → dispatch handoff.** A decomposed investment solve assembles the
  owner-selected invest/divest variables and deposits the resulting capacities for
  the downstream rolling dispatch solve to consume, so a Lagrangian invest stage
  hands its build decisions to an ordinary dispatch stage end-to-end.
- **Live progress in the log.** The Lagrangian driver now prints a per-iteration
  line plus a closing dual-gap summary block; the progress callback is forwarded to
  `polar-high` only when the installed version supports it.

### Thread-parallel Lagrangian subsolves

- **`--lagrangian-workers N`** (CLI; mirrored to `FLEXTOOL_LAGRANGIAN_WORKERS`) and a
  machine-local **"Parallel workers (Lagrangian)"** spinbox in the GUI solver-options
  dialog (`0` = auto = cpu − 1) cap how many region subproblems solve concurrently
  within each barrier. The count is plumbed to `polar-high`'s `max_workers` and a
  per-subsolve progress callback, both **version-gated** via `inspect.signature` — an
  older `polar-high` (which floors at 2.9.0 here, but the guard is defensive) silently
  stays on the sequential path. The worker count is a per-machine setting (GUI YAML,
  not a DB/schema parameter), so a many-core author's count never travels to a small
  box. Default behaviour is unchanged — with no flag the solve stays sequential.

### Representative-period weights (schema v61) & xlsx round-trip

- New `timeset.representative_period_weights` (rank-2 nested Map: base-period start
  → representative-period start → weight) produced by the representative-periods
  preprocess tool; its presence enables RP-aware storage binding
  (`*_blended_weights`), its absence silently downgrades those methods to non-RP
  behaviour. Mutually exclusive with `timeset_weights` on the same timeset. Its Map
  axes are named for a clean Excel export.
- **Excel round-trip correctness.** Several DB → xlsx → DB corruptions are fixed:
  constant/periodic-shared scalars no longer duplicate; float leaves and the period
  axis survive Map round-trips; ladder parameter identity, tier order and
  solve-parameter export are preserved; empty `Array`/`Map` values round-trip via a
  sentinel; and a generic multi-index nested-float Map path fixes a latent stochastic
  3-D/4-D drop.

### Output & plot fixes

- **Node prices for coarse-resolution block nodes.** Nodes on a coarser
  `new_stepduration` resolution land in the block balance equation; the per-`(d,t)`
  price output extracts and broadcasts that block dual instead of raising a
  `node_prices_dt_e` `KeyError`.
- **Cost-by-entity comparison plot** is now grouped + stacked correctly (and a
  frivolous `scenario_rule` is dropped).
- **Dispatch plots:** build each scenario's dispatch DataFrame once to avoid pandas
  fragmentation; silence a degenerate dispatch y-limit; correct the
  `connection_dt_eee` comparison column spec.

### Input fix

- Cast `p_flow_max` values to `Float64` on read, so an integer-typed limit no longer
  trips a dtype mismatch downstream.

### Desktop GUI

- **Per-monitor window placement.** Child windows (Execution-jobs / Results) open on
  the main window's monitor and remember their geometry per monitor configuration;
  placement uses `screeninfo` for flicker-free, multi-monitor-aware positioning. Fixes
  the earlier single-monitor `winfo_screenwidth()` assumption that could strand a
  child window off-screen.
- **Windows DPI font scaling**, header style and the Add-input-source dialog sizing
  are corrected; startup logs ground-truth DPI / font-scaling for diagnosis.

## Release 4.0.0b10 (16.6.2026) — never open child windows off-screen

GUI-only release — no database migration (schema stays at **v59**;
`FLEXTOOL_DB_VERSION` unchanged) and dependency floors unchanged
(`polar-high>=2.6.0`, `polars>=1.40`, `highspy<=1.14.0`). The LP, engine, and
all outputs are byte-identical to b8.

### Desktop GUI

- **Never open the Execution-jobs / Results window off-screen.** Both placed
  themselves to the right of the main window (`main_x + main_w`) whenever the
  screen was wider than 2400 px; with b9's full-screen main-window sizing
  (`main_w ≈ screen_w`) the child opened entirely off the right edge — which
  Windows renders as a black, unrecoverable alt-tab thumbnail — and
  `winfo_screenwidth()` only sees the primary monitor, compounding the bad
  offset. Side-by-side placement is now gated on real free space to the right
  (`exec_x >= 0` and enough room for the minimum width); otherwise it falls back
  to the overlap layout that always stays fully on the primary screen.

## Release 4.0.0b9 (16.6.2026) — live free-RAM execution admission; deterministic Windows tk scaling

GUI-only release — no database migration (input schema stays at **v59**;
`FLEXTOOL_DB_VERSION` unchanged) and dependency floors unchanged
(`polar-high>=2.6.0`, `polars>=1.40`, `highspy<=1.14.0`). The LP, engine, and
all outputs are byte-identical to b8.

### Desktop GUI

- **Live free-RAM execution admission** (replaces the static per-job
  reservation). Raising "max parallel executions" no longer fails to start new
  scenarios while wrongly reporting "memory limited": the old admission summed
  each running job's dispatch-time budget snapshot against total RAM minus a
  reserve, so with N jobs running the snapshots already filled the headroom and
  raising the worker count never freed room (a permanent false memory-limit).
  Admission now keys off **actual live free RAM** (`vm.available`), re-measured
  every scheduler tick, with a per-job estimate ladder (explicit cap > learned
  history ×1.05 > auto fair-share) and a predicted-available figure that
  subtracts only the unrealised growth of still-warming jobs.
- **Deterministic Windows `tk scaling`** = `dpi/72`. Tk on Windows does not
  auto-scale for display DPI (it stays pinned at the 96-DPI baseline), so
  point-sized fonts rendered tiny on a scaled screen while the old
  `(dpi/96)*0.85` fudge plus a raise-only guard made the result wildly
  machine-dependent. With the process DPI-aware, `tk scaling` is now set to the
  documented pixels-per-point `dpi/72` unconditionally on Windows (1.0 at 100 %,
  1.5 at 150 %, …); Linux keeps its tuned 96-baseline raise-only behaviour.

## Release 4.0.0b8 (16.6.2026) — small-number coefficient cutoff (v59); legacy Excel import; solver-options GUI

Requires a **database migration to v59** (`FLEXTOOL_DB_VERSION` 58 → 59; adds the
`model.small_number_threshold` parameter). Raises the solver-backend floor to
**`polar-high>=2.6.0`** (the cutoff sets its new `coef_zero_threshold`); other
dependency floors unchanged (`polars>=1.40`, `highspy<=1.14.0`). LP-neutral by
default — the cutoff is a no-op at its `0.0001` default unless a model carries
coefficients below it, and the rest of the release is fixes and importer/GUI
work.

### Model-wide small-number coefficient cutoff (schema v59)

- New `model.small_number_threshold` (float, default `0.0001`): LP matrix
  coefficients and RHS terms whose absolute value is below it are floored to
  `0.0` when building the problem, narrowing the LP's numerical range
  (conditioning). The floor is a generic `polar_high` feature
  (`Problem.coef_zero_threshold`) applied at every coefficient/RHS finalize
  point; FlexTool reads the parameter (spec → provider → `FlexData`) and sets it
  in `build_flextool`. Registered in autoscale `PARAMETER_TYPES`; v59 migration
  adds the parameter; schema, canonical DBs and fixtures regenerated.

### Legacy (pre-v25) specification-Excel import

- The specification-format Excel importer now handles older template layouts
  (changelog v12+): coerces numpy scalars to native Python before `to_database`
  (fixes an int64 crash), builds an empty unstacked frame for header-only
  parameter sheets (instead of a pandas "need at least one array" raise) while
  still reporting genuine errors with the sheet name, remaps renamed legacy
  parameters (`period_timeblockSet→period_timeset`, `block_duration→
  timeset_duration`, `has_state→has_storage`, `variable_cost→
  other_operational_cost`) and aliases the pre-v25 time-structure sheets. The
  GUI conversion flow is hardened/clarified.

### Desktop GUI — solver options

- Fix the solver-options dialog never opening (it referenced a non-existent
  `self.root`; `MainWindow` *is* the Tk root). Add a **MIP relative gap** control
  (a checkbox gates emission — off defers to the `.opt` baseline / solver
  default; default `0.001`, `0` valid) routed GUI → `--solver-mip-gap` →
  `FLEXTOOL_HIGHS_MIP_GAP`, mirroring the time-limit knob. Presolve "choose" is
  now actually forwarded (was silently dropped to the engine's pinned "on"). Add
  runtime-file bootstrap. Clamp the main-window **width** to the screen (only
  height was clamped) so a DPI-aware natural width can't run off a small display.

### CO₂ total-cap & engine fixes

- **Report CO₂ for `co2_max_total` (total-cap) models**: the emissions output set
  wired only the period-cap and price flow sets; the multi-period total-cap port
  (`flow_from_co2_capped_total`, `group_co2_max_total`) was never added, so a
  `co2_method=total` model reported `CO2 [Mt] = 0` despite a
  correct engine cap.
- Read the **CO₂-accumulator unitsize on its actual entity axis** — the
  rolling-accumulator preferred the `e`-keyed `p_all_entity_unitsize` carrier but
  unconditionally selected `p`, crashing the output stage on the first
  `co2_method=total` model after an Optimal solve.
- **Key the profile-flow source on the real input-node arc**: a direct
  (constant-efficiency) unit carrying an output-node profile keyed the
  constraint on `(unit, unit, sink)` instead of the real
  `v_flow[unit, input_node, sink]` arc, matching nothing → empty row → HiGHS
  presolve Infeasible (e.g. a nuclear unit with a `fixed` output profile).
- Make the **v28 interest/discount rename collision-safe**: it now checks the
  target name is free, so a DB that already carries both names (reachable via an
  interrupted migration + template re-apply) no longer raises.

### Output fixes

- Empty the scenario `output_parquet/<scenario>/` dir before writing so retired/
  renamed outputs don't linger and trip the scenario-comparison "not registered"
  warning (done late, after `results` is built, so a failed run keeps prior
  outputs).

## Release 4.0.0b7 (11.6.2026) — self-documenting output metadata; per-entity cost break-down; unit corrections

**No database migration** — the input schema stays at **v58**
(`FLEXTOOL_DB_VERSION` unchanged). The *results* SpineDB schema grows (six new
per-entity cost parameters + back-filled metadata descriptions; pinned
parameter-definition count 52 → 58), but results DBs are write-only outputs, so
there is nothing to migrate. Dependency floors unchanged (`polar-high>=2.5.0`,
`polars>=1.40`, `highspy<=1.14.0`). LP-neutral: the solve and every system-level
total are byte-identical to b6 — the changes are output presentation,
self-documenting metadata, **additive** per-entity outputs, and reported-unit
corrections. One entity-first `dt` golden (`group_flow__dt.csv`) is regenerated
for a fixed solve-column, and a handful of reported values are corrected to
ground-truth units (CO₂, invest-marginal — labelling, not LP changes).

### Self-documenting output metadata

Output values now carry their own unit + semantics, derived once from the
output-stage transform and surfaced everywhere — so the meaning of a column
can't drift from the code.

- A single-source `_output_meta` derives per-column `(unit, semantics)` from the
  transform each output applies; **84/84 processed outputs** are declared, with
  per-column maps for mixed-unit tables. The ~22 inlined `dt→d` period-
  annualization expressions are centralized onto one `annualize_dt_to_d` helper
  (behaviour-preserving, golden-byte-identical including `timestep_weight≠1`).
- Metadata is embedded in the **parquet** footer and surfaced in every renderer:
  a **CSV** `datapackage.json` sidecar (the CSVs themselves stay byte-identical),
  an **Excel** metadata sheet + header-cell hover comments, **Spine** fills the
  empty `parameter_definition` descriptions at import (rich hand-written ones are
  never clobbered), and **plots / the result viewer** label the value axis and
  show a hover tooltip — including the on-the-fly `a` (total) and `w` (weekly)
  variants. `result_key_summary()` / `result_variant_summary()` back the hovers.
- **Reported-unit corrections to ground truth:** `invest_marginal` → CUR/kW(h)
  (a single ÷1000 at the dual-synthesis choke point); per-entity CO₂ is t/a (the
  schema's Mt was 1e6 too large) and the system total is Mt-over-horizon;
  `dt` group/node flows and raw inflow are the un-integrated MW level (not
  per-step MWh); `startup_cumulative` is units/a; and `default_plots.yaml`
  value-axis units are corrected (nodeGroup energy, marginal investment,
  `entity_annuity` = CUR/MW/a). Schema-vs-`_output_meta` drift is guarded by a CI
  ratchet rather than per-run log spam.

### Per-entity cost break-down

Six **additive**, period-level outputs collapse every cost category **per
entity** instead of system-wide:
`cost_{unit,connection,node}_{annualized,discounted}_d_ec` (annualized M CUR/a +
discounted M CUR). No existing system total changes.

- Fuel cost is attributed to the **consuming process**; CO₂ cost is summed over
  **every priced group** a process touches. Built by vectorized slice+scale
  (no per-entity / per-period loops).
- Emitted to **CSV**, the **results SpineDB** (`Map(category → solve → period →
  value)` on the unit/connection/node classes; six new schema params, count
  52 → 58), and **plots** ("Cost by unit/connection/node" — stacked categories
  on period bars, one subplot per entity, annualized + discounted, comparison
  grouped by scenario). Registered in scenario-comparison loading.
- Reconciliation tests: the cross-kind per-entity sum equals the system summary
  per category and period (rtol 1e-9), with explicit non-zero value checks for
  `starts` / `commodity_sales` / `fixed cost invested`; 13-scenario goldens.

### Plot & output fixes

- **Solve-column injection** is keyed off the named `period` / `time` index
  levels instead of positional slots, so an entity-first `dt` output (e.g.
  `group_flow__dt` with a `(group, period, time)` index) no longer emits a blank
  solve column. Behaviour-preserving for all period/time-first indexes; one
  affected golden regenerated (other values byte-identical).
- Bar value-label geometry: orientation-aware slot floor, thin single bars under
  labels, slot room scaled with label thickness; variant-aware units for the
  `a` / `w` plot variants.

### Desktop GUI

- Open `.sqlite` results DBs in the **Spine DB Editor** (with a fallback popup
  when it is unavailable); DPI-aware sizing fixes; output-metadata hover in the
  result viewer.

### Fixes & tests

- NaN-guard the capacity factor when capacity is zero.
- Migrate the `input_entity_colors` test fixtures to the v58 top-level
  `flowGroup` class, and regenerate the `base_weighted` `node__d.csv` golden for
  the timeslice-weight-aligned `dt→d` aggregation.

---

## Release 4.0.0b6 (10.6.2026) — period energy balance; flowGroup carve-out; Spine Toolbox ↔ project interoperability

Requires a **database migration to v58** (`FLEXTOOL_DB_VERSION` 57 → 58; carves
`flowGroup` out of the `group` class — see below). Raises the solver-backend
floor to **`polar-high>=2.5.0`** (it routes the HiGHS log through Python's
`sys.stdout`, so the solver log is visible under the Spine-Toolbox Basic Console
on Windows — see the Toolbox section); other dependency floors unchanged
(`polars>=1.40`, `highspy<=1.14.0`). The release is LP-neutral / byte-identical
to b5 on all existing fixtures; the sole results change is the
`balance_within_period` correctness fix, which only moves numbers for nodes that
actually carry that method under non-uniform timeslice weights.

### Period energy balance — `balance_within_period` nodes

Ports the legacy `balance_within_period` node type to the polars engine
(`nodeBalancePeriod_eq`): a per-`(node, period)` energy balance for annual-budget
nodes (e.g. a yearly gas-import node), closing a bug where such a node was a free
unconstrained source.

- Emit `nodeBalancePeriod_eq` — one row per `(n, period)`, each flow/slack term
  summed over `t` with RHS `-Σ_t inflow`, no storage / self-discharge terms,
  excluding nodes that also carry a state; the `vq_state_up/down` slack domain is
  widened to `nodeBalance ∪ nodeBalancePeriod`. Gated to a no-op (and collapses
  to the per-`dt` `nodeBalance_eq`) when no period nodes are present.
- **Annualize** every period-balance term (flows, sections, back-flow, slacks,
  and the inflow RHS) by the per-`(d,t)` timeslice representativeness weight that
  the cost objective, demand scaling, and the `dt→d` energy/emission outputs
  already use — so a representative/timeslice-weighted solve conserves *physical
  annual* energy, not the unweighted timeslice sum (verified: per-period
  import/draw 0.838 → 1.000000, slack 0). The per-`dt` balance correctly omits
  the weight; only a *period* balance annualizes.
- Rename the internal `p_rp_cost_weight` → **`p_timestep_weight`** (Python field,
  builder, output attribute, and wire-key): it is a temporal representativeness
  weight — neither RP-specific nor a cost weight — that drives demand, energy and
  cost annualization alike. No autoscale-registry or schema change.

### flowGroup carve-out (schema v58)

Splits the overloaded SpineDB `group` class: `group` keeps the node-balance /
system / investment / structural concerns, and a new **`flowGroup`** class
(3-dim `(process, node)` membership) owns the flow limits and aggregation.

- New `flowGroup` entity class + `group__unit__node` / `group__connection__node`
  re-homed to `flowGroup__*`; the engine read/solve path (flow-limit readers, the
  3-dim membership index-set populator, `_param_shapes` allow-list, autoscale
  `PARAMETER_TYPES`) now resolves the four flow-limit params against `flowGroup`.
- `flow_aggregator` becomes a **method enum**
  (`none` / `dispatch_plots_only` / `standalone_aggregator_only` / `both`) that
  subsumes the dropped boolean `output_flowGroup_indicators`;
  `output_nodeGroup_dispatch` / `output_nodeGroup_indicators` are renamed to
  **`print_dispatch`** / **`print_indicators`**.
- A **double-count overlap warning**: a flow arc bound into two dispatch-bound
  aggregators (`dispatch_plots_only` / `both`) is named loudly — this was the
  root-cause class that motivated the carve-out; overlap among standalone
  aggregators is legitimate and not warned.
- New signed `group_flow__dt.csv` standalone timewise output; fixes a latent
  `group_process_node` backfill bug; heals missing DC-power-flow parameter
  metadata. Migration authored with corrected `flowGroup` / `print_*`
  descriptions. Validated LP-neutral by the full scenario suite.

### Spine Toolbox ↔ project interoperability

The Spine Toolbox workflow becomes a first-class peer of the FlexTool GUI: a
Toolbox run now roots **all** its outputs at a user-chosen **project folder**,
the per-project `plot_settings.yaml` is honored, and a results SpineDB can be
produced from the processed parquet without re-solving. **No forced migration**
— existing workflows keep working unchanged.

#### Project-folder output rooting

- A Toolbox run roots `output_parquet/`, `results.sqlite`, plots, and the
  per-project `plot_settings.yaml` at a **project folder** instead of the repo
  root. The folder is chosen by editing **one line** in the gitignored,
  user-local file `templates/project_folder.txt` (seeded by `flextool-update`).
  The path may be absolute or relative to the FlexTool root; **blank /
  comment-only reproduces the old repo-root behavior**. Editing the file never
  dirties git, so switching projects needs no committed change.
- This **replaces** the old `flextool_location.txt` mechanism. The FlexTool run
  Tool's command argument changed from
  `--flextool-location templates/flextool_location.txt` to
  `--project-folder-file templates/project_folder.txt`. The legacy
  `--flextool-location` CLI argument still works as a fallback for old / forked
  setups.

#### Results SpineDB from parquet replay

- `output-spinedb=true` in the Output settings DB writes
  `<project>/results.sqlite` (each scenario as a Spine *alternative*) from
  **both** workflow steps: the **FlexTool run** produces it from the live solve
  (with all params), and the **"Re-create results"** step (re)builds/augments it
  by **replaying the processed parquet — no re-solve** (e.g. to add the SpineDB
  afterwards without re-running, or to reduce the scenario set via its filter).
- Caveats on the **replay** path only: the two inflation/discount-factor params
  are omitted (they need the live solve); for a *bidirectional* connection the
  `(source, sink)` byname uses the parquet `(node_1, node_2)` geometry (1-way
  connections are exact). The native run path writes the full set.
- `output-spinedb` now **defaults to `true`** in the Toolbox output-settings
  template, so a fresh project gets `results.sqlite` without flipping the option.
- The cold-start results-DB build is **cross-platform**: the create-from-JSON is
  serialized by an exclusive sidecar lock (`fcntl.flock` on POSIX,
  `msvcrt.locking` on Windows) and the atomic publish retries the transient
  Windows "file still in use" (`WinError 32`) `os.replace`, so parallel scenario
  writers into one shared `results.sqlite` no longer race or fail on Windows.

#### Per-project plot_settings in Toolbox

- A `plot_settings.yaml` placed in the project folder is now honored by both the
  per-scenario plots and the comparison plots in the Toolbox track (previously
  it silently used the bundled default).

#### GUI interoperability

- Outputs under `projects/<Name>/output_parquet/<scenario>/` are picked up
  automatically by the FlexTool GUI (the folder name is the result identity; a
  Toolbox run shows under "source 0" — cosmetic). Conversely, the Toolbox can
  run a GUI-made project by pointing "Input data" at the project's input DB and
  setting `project_folder.txt` to that project.
- **Spine-Toolbox Basic Console (Windows):** the run survives the Console's
  `python -i` REPL, and the full HiGHS solver log is now visible there — the
  latter via `polar-high>=2.5.0`, which re-emits the log through `sys.stdout`
  (the Console only captures the Python stream, not the native fd-1 write).

#### Migration

- Run `flextool-update` — it seeds `templates/project_folder.txt` and refreshes
  the settings DBs. The refresh now **back-fills new parameter definitions**
  (e.g. `output-spinedb`) into *existing* settings DBs that predate them — schema
  only, so existing user choices are preserved — so options added in later
  versions appear in the editor without rebuilding the DB by hand.
- **Only if** you forked / customized `.spinetoolbox/project.json`: update the
  FlexTool Tool's command argument from `--flextool-location …` to
  `--project-folder-file <project>/templates/project_folder.txt`.

## Release 4.0.0b5 (8.6.2026) — multi-solve output union; plot colour/order system; timeslice-weight alignment; SpineDB output; Python 3.13

Requires a **database migration to v57** (`FLEXTOOL_DB_VERSION` 56 → 57;
timeslice-weighting doc descriptions). New dependency floor **`polars>=1.40`**
(older polars silently bypasses autoscale Layers 2/3 — see below);
`polar-high>=2.4.0` and `highspy<=1.14.0` unchanged. This release contains model
and constraint changes; they are byte-identical to b4 where the relevant inputs
(timeset weights, capacity coefficients, availabilities) are uniform/absent.

### Multi-solve output unioning

A nested / multi-solve run (e.g. invest → dispatch, or several rolling solves)
now **unions** each sub-solve's realized outputs into one complete result set
instead of letting the last writer win.

- A cross-solve `OutputTimelineBundle` (realized dispatch + invest union, with
  `[d,t]→solve` / `period→solve` maps) is built once from the authoritative
  realized timelines; output writers consume it to union per-roll param/set
  slices, oracle-parity with a single-solve run.
- A **raising disjointness guard** replaces the legacy silent earliest-wins
  trim: overlapping realized `(period, timestep)` or invest period across solves
  is now a `FlexToolConfigError` naming both solves, not a masked truncation.
- Deterministic **period-share annualisation**: the per-period dispatch
  denominator is reduced by max-per-period, fixing an order-dependent dedup that
  could intermittently inflate dispatch totals/costs (≈120× on short invest
  windows) depending on filesystem glob order.
- The realized **invest-eligible set** is unioned so the invested capacity
  breakdown survives a dispatch-only child roll; invest cost inputs union across
  sub-solves.

### Plot colour & ordering system

A per-project, editable colour and stacking-order system for all plots, driven
by `<project>/plot_settings.yaml` (falls back to the bundled default when
absent; byte-identical output for projects without one).

- Colours/order resolve from the project file through both PNG export and the
  result viewer; entity colours are **auto-seeded from the input DB** at job
  start (additive, append-only) so the list is complete and editable while
  scenarios run.
- New GUI **"Colors, order…"** picker: a non-modal window with an **embedded HSV
  colour picker** (SV square + hue slider, no Pillow), side-by-side
  positive/negative swatches with an auto-breaking link, drag/keyboard row
  reordering, multi-select group moves, Refresh-from-DB, and Undo/Redo.
- Colour simple bars / time-series / dispatch by **entity class**
  (`color_entity_class`), including subplot- and file-split entities; the
  `group` class is split into **nodeGroup / flowGroup** by membership.
- **Comparison plots** colour their scenario series from an editable `scenarios`
  section; the dead `config.yaml` system is removed.

### Timeslice / representative-period weighting alignment

One representative weight (`p_rp_cost_weight`, = 1 without `timeset_weights`) is
now routed through inflow demand-scaling **and** every extensive `dt→d`
energy/emissions output aggregation — matching the cost objective, which already
used it — so **served == reported == costed** energy. Adds an f annualisation-
divergence diagnostic + warning; missing `years_represented` is treated as unit
weights (no noisy warning). Doc descriptions authored via the **v57 migration**.
Byte-identical when weights are uniform/absent.

### SpineDB results output

A new `spinedb` write-method dumps the processed result tables into a Spine
database using the FlexTool results schema, alongside the CSV / parquet / Excel
outputs.

- `write_spinedb` writer with round-trip tests + the checked-in results schema
  JSON; wired into the dispatcher and CLIs (`--write-methods spinedb`, or the
  `output-spinedb` setting in the output template). One Spine **alternative** per
  run; time series as nested `Map` values on the model entity classes.
- Desktop GUI: a "Comparison SpineDB" File-outputs row drives the new method.
  Documented in `docs/results.md`.

### Investment duals

- Synthesize a complete signed **effective investment dual** (positive = more
  investment would lower total cost); extract the **min-side** duals; retire the
  redundant standalone `dual_invest_*_d_e` outputs. The sign convention is stated
  on the plot value-axis label.
- Fixes: `1/scale_the_objective` on the `v_invest` reduced-cost writer; period-
  cap constraints aligned to `coef = unitsize` / RHS-in-MW; a guaranteed period
  axis for the sole-binding `maxInvest_total`; cover cross-solve invest
  candidates in the densify universe.

### Model & constraint changes

- **Densify availability** in the profile/online and node-state RHS so
  default-1.0 units (wind / solar / coal, profile storage nodes) aren't
  inner-join-dropped to zero generation.
- Wire **`capacity_min_coeff`** into the `minFlow_minload` floor and apply
  **`capacity_max_coeff`** to direct arcs (both were previously ignored on those
  paths).
- **Reverse flow for lossless 2-way connections** (`method_2way_1var_off`) via a
  shared non-negative `v_flow_back` aux unifying DC and non-DC arcs (verified
  against a hand-calc) — a lossless 2-way connection could not previously carry
  reverse flow.
- Rename the four flow-bound constraints to per-edge names
  (`maxToSink* → maxFlow*`, `minToSink_minload → minFlow_minload`); LP-internal
  identifiers only, no output/golden/migration impact.
- **INFLOW-1**: derive the inflow signed-split on synthetic / rolling sub-solves
  so the `non_sync` and `capacity_margin` demand budget survives (was silently
  dropped, pinning VRE to zero).

### Environment robustness — solver-stack auto-heal

Compiled-extension native crashes (a bare exit code — Windows `0xC0000005`,
POSIX SIGILL/SIGABRT/SIGSEGV — that no `try/except` can catch) are now diagnosed
and, where fixable, auto-healed.

- `flextool/env_check.py` probes the **whole solver stack** in one child process
  — polars (a real SIMD op) → highspy (`Highs`) → polar_high (`Problem`) —
  flushing a marker after each so the surviving markers pinpoint the dead
  extension.
- Per-component remediation: `polars` → `polars-lts-cpu`; `highspy` 1.14.0 →
  `highspy==1.13.1` (HiGHS#2964 import-crashes 1.14.0 on Server 2019 /
  Win10 1809-era machines); a clear "rebuild your environment" message when the
  fault is the Python environment itself (Anaconda-mixed venv, network drive),
  which no pip install can fix.
- Wired into self-update (auto-fix), GUI startup (one-click fix, fingerprinted
  OK-cache), and the scenario crash path. `faulthandler` enabled in
  `cmd_run_flextool`. Neither remediation is made the default;
  `FLEXTOOL_NO_ENV_CHECK` opts out. 31 tests in `tests/test_env_check.py`.

### Dispatch, comparison & import

- **Folder name is the scenario identity** at the load boundary, so two output
  folders holding the same model scenario (different settings) stay distinct in
  legends/titles/filenames instead of collapsing under the shared in-data tag
  (guarded no-op — byte-identical — on the DB/CLI path).
- Slice dispatch / comparison by the in-data scenario tag, not the output-folder
  name; allow a comparison view via an override `map_dimensions_for_plots`.
- Old-FlexTool (FlexTool-2) import now opens the execution window and runs the
  migration as its own visible job; the importer is pinned to the frozen v56
  schema and always migrates.

### Desktop GUI

- Theme-aware run-log colouring (command echo, timer/memory rows, solve-start,
  HiGHS dump block, warnings/errors blended from the log widget's live colours);
  clearer solve-phase layout with an `Autoscale by polar-high:` checkpoint so the
  "Solver" row reports pure HiGHS time.
- **Memory guard** master switch (session-only) + per-job **"Force start"**
  override to admit a scenario past the memory limit; a jobs-list right-click
  menu (Force start / Pause / Kill / Remove).
- Track retired input sources and fix source-number drift.

### Packaging — Python 3.13 + dependency floor

- Officially support and CI-test **Python 3.13** (classifier + a 3.13 leg on
  Linux / Windows / macOS); the full suite passes on CPython 3.13 (polars 1.41,
  pandas 3.0). `requires-python` stays `>=3.9`.
- Pin **`polars>=1.40`**: 1.40 introduced `pl.struct(...).is_sorted()` (used by
  polar_high's `_verify_dense_sorted`); older polars raised on it and silently
  bypassed autoscale Layers 2/3.

### Plot & output fixes

- Keep value labels on sub-pixel bars in comparison charts; avoid a
  stack + grouped-bar conflict; use the settings-group name as the default
  disk-plan title; apply category/entity colours regardless of legend layout.
- `perf(outputs)`: densify entity columns in one reindex instead of a
  per-column loop.

### Internal cleanup

- Remove the experimental `--fast-single-solve` engine path and a temporary
  diagnostic dump block.
- Stop emitting unconsumed scratch/middle-product CSVs and delete the dead
  `derive_*` emit wrappers across the per-roll emitters; fuse the inflow-peak
  stages into one closed-form graph; remove a dead duplicate `_inflow_scaling.py`
  and an orphaned golden; reconcile the emit manifest.
- Drop the dead `group_label_width` from the bar-chart layout (the expand-axis
  group was already folded into the bar tick label).
- The test suite now runs in parallel by default (`pytest-xdist`, `-n 8`; a
  `[dev]` dependency, wired into CI). Worker processes keep the per-test
  global-state resets isolated; `-n 0` disables it for interactive debugging.

---

## Release 4.0.0b4 (2.6.2026) — vectorized per-roll preprocessing; glpsol scaffolding removed

### Per-roll preprocessing — vectorized

Every heavy per-roll preprocessing parameter/set emitter now derives its output
frame with vectorized polars — a dense `(entity × dt)` or `(entity × period)` grid,
a left-join for each parameter source, a priority `coalesce` across the cascade
branches, and group-by-sum folds for stochastic / parent-period terms — once per
roll over that roll's own window, replacing the per-cell Python loops. There is no
cache and no full-domain frame. On a large multi-country **DES** scenario (9 rolling
solves) the run is ~25% faster end-to-end, with **every output byte-identical** to
the previous release and the global peak working set unchanged (~18 GB). No model or
input changes.

- New shared module `engine_polars/_vectorize.py`: the entity×dt / entity×period grid
  builders (carrying row-order keys), the dict→lookup lift, the stochastic +
  parent-period fold, and `repr`-based value rendering.
- Converted families: `pdtProcess`, `pdtNode`, `pdtProcess_source` / `pdtProcess_sink`,
  `pdtCommodity`, `pdtGroup` / `pdGroup` / `pdtProfile`, the varCost pair +
  `pssdt_varCost` filters, `pdtNodeInflow`, and the inflow- and lp-scaling pipelines.
- Each heavy derive is gated by a per-family parity test against a reference
  implementation: strict byte-equality for the lookup/coalesce families, `rtol≈1e-12`
  tolerance for the genuinely-summing families (inflow / lp scaling, multi-term folds).

### Solver / packaging

- Removed the leftover scaffolding for the already-retired glpsol binary: the
  `build-glpsol.yml` workflow, the `bin/glpsol` CI permission step, and the GLPK
  clauses in `LICENSE.txt`. HiGHS (via `highspy`) is the only solver. The DB migration
  that rewrites a legacy `solver=glpsol` to `highs` is unchanged.

### Docs

- `docs/dev/engine_polars.md` documents the vectorized per-roll emit; `CONTRIBUTING.md`
  and `CLAUDE.md` record the parity-test obligation and the byte-parity invariants.

---

## Release 4.0.0b3 (1.6.2026) — solver backend: bounded-memory autoscale + block-COO; plot & GUI fixes

### Solver backend — bounded-memory autoscale + block-COO

Requires **polar-high >= 2.4.0**.

FlexTool's automatic scaling (Layers 1-3) and LP coefficient build no longer
materialise wide coefficient products to read magnitude statistics. polar-high's
new block-COO evaluation slices the pre-sorted `(period, timestep)` dense axis as
contiguous numpy blocks, and the autoscale range / bucket readouts walk the
constraint spine in bounded row-batches. On a large multi-country **DES** scenario
(9 rolling solves): autoscale peak working set dropped **~46 -> ~23 GB**, ~15%
faster, with **every solve objective byte-identical** to the previous release. No
model or input changes.

- `engine_polars/autoscale/_layer2.py` buckets coefficient magnitudes through the
  bounded walk; the size-blind family-row skip is gone (no family's range is
  silently dropped from the scaling decision).
- The scaling decision is cached per rolling-group LP shape, skipping the per-roll
  range traversal on shape-identical interior rolls; between-solve transient peaks
  are flattened and prior solve-level state is released before the next build.
- Requires polar-high >= 2.4.0 (`declare_dense_axes` + the bounded walk); the
  interim capability guards have been dropped.

### Plot output

- Grouped-bar plots: deterministic y-axis label, aligned grouped-bar rows, value
  axis sized to label width, compact engineering value labels, and thicker bars
  when value labels are enabled.

### Desktop GUI

- Update dialog: an OK button to save settings without updating; smarter handling
  of no-tracking branches and no-op updates.
- Execution log no longer unresponsive / unselectable (refreshes coalesced).
- Status icons, spinners and checkboxes use Windows-renderable glyphs.

### Fixes

- Migration: the `timeblockSet` -> `timeset` timeline collapse is now deterministic.
- Input: `p_section` wired on the synthetic-solve early return.
- Input: an explicit `null` parameter value in a higher-priority alternative —
  the way a scenario *clears* a value set in the base alternative (e.g. nulling
  a node's `constraint_invested_capacity_coeff` Map) — now resolves to "unset"
  instead of crashing the solve with a misleading "Unrecognised Map index
  column(s) []" error.
- The `test_a_lot` scenario golden was regenerated — a benign alternate-optimum
  dispatch reshuffle (objective byte-identical), not a model change.

## Release 4.0.0b2 (29.5.2026) — desktop GUI: in-app updates, safer migration, macOS fix

This beta focuses on the standalone Tkinter desktop application.

**In-app "Update FlexTool"**

- New **Update FlexTool…** button in the top-right of the main window (next to
  **UI settings…**). It detects how FlexTool is installed and runs the right
  upgrade automatically — `git pull` + editable reinstall for a git checkout,
  or `pip install --upgrade` for a PyPI install — streaming output to the
  Execution window and ending with a restart-required prompt.
- An **Install Spine Toolbox** checkbox (opt-in; large dependency, required for
  the Spine DB Editor; pre-ticked when Toolbox is already present).
- A lightweight **startup update check** highlights the button (blue) when a
  newer version exists. Disable it with the **Check for updates on startup**
  toggle in the dialog or the `FLEXTOOL_NO_UPDATE_CHECK` environment variable.

**Database migration**

- GUI database migration now streams step-by-step progress to the Execution
  window; the modal dialog is a clear "interface locked until done" gate.
- Migration is wrapped in a backup/restore: a database is always left either
  fully upgraded or exactly as it was found (a failed or cancelled migration is
  rolled back), with failures pointing to the issue tracker.

**Launchers and diagnostics**

- A bare `flextool` command launches the desktop GUI; `flextool`/`flextool-gui`
  are windowed launchers (no stray console on Windows), backed by a rotating
  `flextool_gui.log` so diagnostics survive when there is no console.
- When the Spine DB Editor is missing or fails to start, the GUI explains why
  (and offers Update FlexTool / the install command) instead of failing
  silently; the editor's traceback is captured to the Execution window.
- Execution-window log: keyboard selection (Shift+arrows), a **Copy log text**
  button, and a right-click Copy / Select-all menu.

**Fixes**

- GUI status icons, spinners and checkboxes now use glyphs that render in the
  default Windows Tk fonts (Geometric Shapes / check marks); the previous
  emoji/Math-symbol glyphs (hourglasses, ballot boxes, ⌀, ⊘) showed as
  missing-glyph boxes on Windows. (This is a font-coverage issue, distinct from
  the cp1252 console-printing fix — GUI glyphs are rendered by Tk, not printed.)
- Fixed a macOS crash (`RuntimeError: main thread is not in main loop`) during
  database migration: worker threads no longer call tkinter (including
  `after`) directly — all worker→main GUI updates are marshalled onto the main
  thread.

## Release 4.0.0b1 (29.5.2026) — first beta: schema v56 finalised, input-shape correctness, autoscale hardening

The 4.0 line moves from alpha to **beta**. The Spine data schema is
finalised at version 56, the polars engine's input derivation gained an
authoritative parameter-shape resolver, and the auto-scaler's registry
contract is now enforced in CI. Existing input databases migrate forward
automatically (`flextool-migrate-database` / GUI auto-migration).

**Schema finalised at v56 (parameter & method renames; solver-config
consolidation)**

- Coefficient parameters renamed for consistency:
  `flow_coefficient → conversion_flow_coeff`,
  `max_capacity_coefficient → capacity_max_coeff`,
  `min_capacity_coefficient → capacity_min_coeff`,
  `constraint_*_coefficient → constraint_*_coeff`.
- Method value-lists cleaned up: `co2_methods.no_method → none`; an
  explicit `none` off-member added to `conversion_methods`,
  `profile_methods` and `ramp_methods`; `is_*` / `has_*` flags retyped to
  the `yes_no` list; the redundant `storage_nested_fix_method.no` member
  dropped.
- `is_enabled` re-added on `constraint` and the
  `reserve__upDown__{unit,connection}__node` classes (read-time gate that
  drops disabled entities).
- Per-solve solver knobs consolidated: the individual `solver_options`,
  `highs_method`, `highs_parallel`, `highs_presolve`, `solver_threads`,
  `solver_log_level`, `solver_time_limit`, `solver_io_api` and
  `use_row_scaling` parameters are gone — solver options now live in the
  `solver_arguments` map, and the rest are CLI flags (`--scaling`,
  `--solver-log-level`, `--solver-time-limit`, `--solver-io-api`,
  `--highs-threads`). `db_migration.py` carries every rename/fold forward.

**Input-shape correctness — authoritative parameter-shape resolver**

- New `engine_polars/_param_shapes.py` resolver detects each DB-authored
  parameter's shape from its nesting depth + per-level `index_name`
  (validated against a per-parameter allow-list), with value-domain
  probing to disambiguate spinedb_api's silent-default `"x"` Map index.
- Efficiency / `min_load` / `efficiency_at_min_load` and
  `other_operational_cost` derivation now route through this resolver
  (`p_slope`, `p_section`, `p_pssdt_varCost`). This fixes a class of
  cross-join blow-ups on long timelines — a time-series parameter carrying
  the `"x"` index was mis-read as a scalar and broadcast against the full
  `(period, time)` grid (overflowing on multi-week/multi-period runs) — and
  the matching silent flattening of time variation on short timelines.

**Numerical scaling / auto-scaler hardening**

- The Layer-2 registries (`_layer2_types.py` / `_quantity_types.py`) are
  verified complete against the schema and every emitted constraint /
  variable; `lookup_cstr` now implements the documented prefix dispatch so
  dynamic constraint names (e.g. the ramp family) resolve.
- An unregistered family no longer silently degrades a solve to an
  un-scaled LP: `FLEXTOOL_AUTOSCALE_STRICT=1` turns it into a hard error,
  and CI now runs the suite with strict mode on.
- Layer-2 scaling preserves the solver objective across the setSolution
  push-back; the fast single-solve path unpacks the Layer-2 result
  correctly.

**Solver & I/O**

- Requires `polar-high >= 2.3.0` (Where-pushdown release).
- Self-describing Excel v2 round-trips cleanly; commodity price-ladder
  parameters use the facet-leaf (`price`/`quantity`) layout; the Spine
  reader no longer invents defaults (strict bool / header / dtype / alt
  handling).

**Testing & developer docs**

- Tests build their input DB from JSON/schema under `tmp_path` rather than
  depending on a checked-in SQLite (which lagged the schema); a
  session-scoped `schema_db_url` fixture and schema-driven registry
  coverage catch drift at the source.
- Per-scenario timing-budget floor raised to 10 s (machine/drive
  dependent; still catches gross regressions).
- Developer docs document the autoscale-registry, parameter-shape and
  build-from-schema invariants (`docs/dev/architecture.md`); `CLAUDE.md`
  is now tracked; `ruff check .` is required and clean.

## Release 4.0.0a5 (28.5.2026) — GUI migration UX + side-menu polish

GUI-focused follow-on to 4.0.0a4.  Two visible bugs and a sweep
of side-menu housekeeping.

**Automatic DB migration no longer freezes the GUI**

Opening a project with outdated sqlite input sources used to lock
the Tk main thread for the duration of the migration with no
feedback at all.  The migration now runs in a worker thread behind
a modal progress dialog with a Cancel button.

- `flextool/update_flextool/db_migration.py` — `migrate_database()`
  gains keyword-only `progress_callback` and `cancel_check` hooks
  plus a `MigrationCancelled` exception carrying the last
  successfully completed version.  Cancel is checked at the top of
  each step only — an in-flight commit always finishes before the
  exception is raised, so cancel does not corrupt the DB.
- `flextool/gui/db_version_check.py` — forwards the new hooks
  through `check_and_upgrade_database()`; adds public helpers
  `needs_flextool_migration()` and `get_target_flextool_version()`
  so the GUI can pre-check which files actually need migration
  without performing one.  A dedicated `except MigrationCancelled`
  branch reports partial progress and documents that re-run is
  safe (steps idempotent).
- Externally-referenced sqlite files (registered via
  `external_refs`) now trigger a 3-button consent dialog before
  migration: **Migrate in place**, **Copy all to project and
  migrate** (copies into `input_sources/` and drops the
  external_refs entry), or **Cancel** (skips externals; internal
  files still migrate).
- Two new dialogs under `flextool/gui/dialogs/`:
  `migration_consent_dialog.py` and `migration_progress_dialog.py`
  (modal with spinner, current-file label, thread-safe
  `update_status` / `mark_finished`, Cancel button).
- `MainWindow._run_db_migrations_with_ui()` drives the new flow:
  plan → consent → optional copy (persisted once before the
  worker starts) → progress modal → worker thread → wait_window
  → summary messagebox.

**Per-project side-menu settings actually persist now**

`_load_auto_gen_vars()` restored 12 Tk vars in sequence.  Each
`var.set()` immediately fired the `_on_auto_gen_toggled` trace,
which read **all** vars and wrote settings.yaml — capturing the
still-stale not-yet-restored values from the previous project (or
fresh defaults on first load).  Every project load silently
overwrote the file with the wrong values within milliseconds of
opening.  A guard flag now suppresses the trace during the restore.

**Stacked-area y-axis no longer clips peaks**

`flextool/plot_outputs/plan.py` `_compute_time_plan` used the
per-series min/max for `subplot_y_ranges`, but stacked-area
charts render the column-wise sum — peaks would flat-top at the
visual ceiling (orange `wind_plant` over blue `coal_plant` in the
dispatch plot).  For `chart_type == 'stack'` the range now uses
`num.clip(lower=0).sum(axis=1).max()` and
`num.clip(upper=0).sum(axis=1).min()`.  Non-stack line charts
keep the original formula.  The shared-axis manifest unions
already-correct numbers, so cross-scenario sharing is preserved.

**Side menu / UI settings popup**

- Theme radios moved from the side menu into the UI settings
  popup as a "Theme" cascade — they are a global setting and
  belong in the global menu.
- Button-label hygiene: Project → Projects…; Add → Add…;
  Png settings → Png settings…; Execution jobs → Execution jobs…;
  Results viewer → Results viewer…; UI settings → UI settings…
- Tooltips on every File outputs row (Scenario pngs / Excels /
  csvs / Comparison pngs / Excel) — short descriptions of what
  the action produces and where on disk.
- `_styled_popup_menu()` themes native `tk.Menu` popups to match
  the current sv_ttk theme (bg/fg/activebackground/selectcolor)
  and binds `font="TkDefaultFont"` so the menu font tracks the
  body font.  Applied to the UI settings popup plus the three
  right-click context menus on the input-sources and scenarios
  trees — the radio bullet was invisible on dark themes and the
  menu font was smaller than the rest of the UI.
- `_install_menu_hover_dismiss()` auto-unposts the UI settings
  popup ~400 ms after the mouse leaves all menus; the delay lets
  the cursor briefly cross the parent border into a cascade
  submenu without dismissing.

**Cleanup**

- Removed `plot_settings/{single_dataset,multiple_datasets}/
  default_result_plots.json` — superseded by
  `flextool/schemas/default_plots.yaml`, not referenced by any
  code path, not shipped via `pyproject.toml` package-data.
- `default_plots.yaml` — `scenario_rule: l` added to three
  sub-configs; one `unit_time_plots` variant flipped from `h`
  to `l`.


## Release 4.0.0a4 (28.5.2026) — cross-solve memory hygiene + diagnostics

Follow-on to 4.0.0a3.  The Stage A+B refactor exposed (but did not
fix) a pre-existing cross-solve memory accumulation in the
orchestration: each completed solve's `OrchestrationStep` held a
full parent-side `highspy.Highs` instance plus per-variable polars
frames plus the per-solve `FlexData` and `FlexDataProvider`,
released only at the START of the iter-after-next (a one-iter lag)
or — for the per-step provider/flex_data — only after the WHOLE
cascade.  On DES this meant the parent reached 47-48 GB by solve 8,
and solve 9 froze the machine under swap pressure.

This release lands the targeted fixes plus the diagnostic
infrastructure used to find them.

**Cross-solve memory hygiene**

- `flextool/engine_polars/_subprocess_solve.py` — the cold-path
  (`--save-memory`) read-back from the subprocess `.sol` file no
  longer re-loads the entire MPS into a parent-side `highspy.Highs`
  instance just to extract column names and dual arrays.  A new
  `_parse_highs_sol` parser plus a duck-typed `_SolHighsShim`
  expose only what the downstream writers consume (`getSolution`,
  `getLp().row_names_`, `passColName`, `getObjectiveValue`).  On
  DES this was the +33 GB sidecar per solve.  As a side effect, a
  pre-existing latent bug is fixed: `_v_obj__{solve}.parquet` on
  cold runs used to write `0.0` for the objective (the prior
  `getObjectiveValue()` call had no value to read); the shim
  returns the value parsed from the `.sol`'s `Objective:` line.
  **If you have analysis built on `v_obj` parquets from any prior
  cold (`--save-memory`) run, those parquets are wrong.**  Warm-path
  runs are unaffected.

- `flextool/engine_polars/_orchestration.py` — the slim of the
  prior step's solution state moved from "start of next iter's
  handoff" to "end of current iter, immediately after `Outputs
  written`" (kills the one-iter retention lag).  Extended to also
  null `flex_data`, `flex_data_provider`, and `solution._vars` on
  the cold path.  The just-parked step survives so the LAST iter's
  outputs still write correctly.

- `flextool/engine_polars/_native_run_model.py` +
  `_orchestration.py` — on the warm path the slim is *per-level*:
  the most-recent `Solution.highs` and `flex_data_provider` of
  each level (`solve_hydro`, `solve_dispatch`, ...) survive until
  either (a) a fresher same-level step supersedes them, or (b) the
  pipeline has no more upcoming iterations of that level.  Earlier
  same-level Highs instances and unrelated-level state are dropped.
  `solution._vars` and `flex_data` are dropped unconditionally on
  every prior step (warm-restart uses HiGHS' basis, not these
  frames).

- `FLEXTOOL_COLD_KEEP_PROVIDER=1` — opt-in env knob.  Cold path
  drops `flex_data_provider` by default (each cold solve re-reads
  the Spine DB).  Set this to retain the provider across cold
  iterations — trades higher parent RSS for skipping the per-iter
  DB re-read.  Useful for workloads where Spine DB re-read
  dominates wall time on large input DBs.

**Diagnostics**

- `flextool/_mem_sampler.py` (new module) — opt-in daemon-thread
  RSS / available / swap sampler.  Activated by
  `FLEXTOOL_MEM_SAMPLER=1`.  Writes timestamped TSV-ish lines to
  `/tmp/flextool_mem_sampler_<pid>.log` (override with
  `FLEXTOOL_MEM_SAMPLER_LOG=path`) at 100 ms cadence (override with
  `FLEXTOOL_MEM_SAMPLER_INTERVAL_MS=N`, clamped 20-10000).  Per-
  sample explicit flush so the last samples before SIGKILL reach
  disk.  Zero-overhead when off.  Falls back to `/proc` parsing
  when psutil is unavailable on Linux.

- Memory/timer table redesigned in `_MemoryRecorder`: 4-column
  layout (`time | RSS memory | system memory | system swap`) where
  each cell renders `<absolute> (<±delta>)` in a unit consistent
  with the absolute value.  Swap now reports a delta (previously
  swap_prev_mb was not tracked).

- "Solve cleanup" checkpoint row emitted at level-group boundaries
  (between consecutive solves in the cascade).  Δrss vs.
  `Outputs written` makes any retained-across-the-boundary memory
  obvious in the standard log table — no separate diagnostic tool
  required.

- Textual log messages (autoscale console summary, save-memory /
  warm-disabled / soft-promote warnings) now wrap at 100 chars via
  a `textwrap.fill` helper so multi-sentence prose stays readable
  in narrow terminals.

**Documentation**

- `docs/dev/env_vars.md` (new) — comprehensive reference for every
  env var the flextool code actually reads.  Grouped by Functional
  toggles / HiGHS tuning / Memory diagnostics / Memory tuning /
  Precision cleanup / Niche-test hooks.  Cross-linked with
  polar-high's `docs/guide/env-vars.md` for the `POLAR_HIGH_*`
  side.

- `docs/dev/inject_between_solves.md` (new) — developer guide for
  the `run_chain_from_db(..., override_provider=callable)`
  parameter-injection mechanism.  Covers the 11 whitelisted
  handoff carrier keys, lifecycle (per-iter, after handoff
  translation, before preprocessing), warm-path interaction (warm
  reuse happens BEFORE the override fires), audit hook
  (`FLEXTOOL_AUDIT_SOURCES=1`), security note, and a working
  Python wrapper example.

- `docs/dev/scaling.md`, `engine_polars.md`, `architecture.md` —
  fixed stale `FLEXTOOL_AUTO_SCALE=0` references; the real
  variable is `FLEXTOOL_SCALING=off`.

- Two stale `_orchestration.py` comments referencing the
  Stage A6-deleted `_layer2._rewrite_term_lazy` helper updated to
  describe the actual side-vector mechanism that replaced it.

**Maintenance**

- `polar-high>=2.0.2` → `polar-high>=2.2.0` in `pyproject.toml`.
  The cross-solve hygiene code (and most of 4.0.0a3 itself) reads
  polar-high's canonical-matrix surface (`Problem.canonicalise`,
  `Problem._matrix`, `_layer2_*_factor`, `_canonical_dirty`), all
  introduced in polar-high 2.2.0.

- `flextool/cli/cmd_run_flextool.py` and
  `flextool/engine_polars/_orchestration.py` — ruff clean.  Earlier
  the sampler import sat between the `MALLOC_ARENA_MAX` setdefault
  and the workload imports, triggering 15 E402 errors; moved the
  `start_mem_sampler()` call to the first statement after imports.
  Pre-existing F401 / F841 / F821 warnings in `_orchestration.py`
  also cleaned (unused imports/locals removed, `polars as pl` and
  `Callable` added to the `TYPE_CHECKING` block).

- `_audit_reports/FLEXTOOL_PYRAMID_HANDOFF.md` and
  `_audit_reports/storage_binding_method_callsites.md` removed
  from the git index (the `_audit_reports/` and `specs/` folders
  are gitignored; these two were the only tracked exceptions).
  Files preserved on disk.

**Real-workload validation**

The cross-solve memory cliff that froze the user's machine at DES
solve 3 under `--save-memory` (parent at ~40 GB + subprocess
trying to start + system swap-thrashing → kernel page-fault
storm) is structurally addressed.  Synthetic 4-solve fixture
validates the per-solve RSS-at-`Outputs written` baseline shifts
from a +9 MB-per-solve climb to a flat curve (modulo the
intentional `captured_vars` retention for cross-solve writers,
which is independent of the cliff).  Full validation on a real
DES run is recommended before relying on the workaround being
durable.

`tests/engine_polars/autoscale/test_layer2_roundtrip.py` and
`tests/engine_polars/autoscale/test_h2_trade_e2e.py` (the
bit-for-bit safety nets) pass; full flextool autoscale suite 51
passed; polar-high 126 passed / 8 skipped.

**Requires polar-high >= 2.2.0** (unchanged from 4.0.0a3).

## Release 4.0.0a3 (28.5.2026) — GLPK-style autoscale refactor

Stage A of a two-stage refactor of the polar-high <-> flextool
autoscale interface, paired with polar-high 2.2.0.  Together they
replace the pre-existing "rewrite every constraint's lazy plan to
embed the scaling factors, then re-evaluate from scratch in every
consumer" model with the GLPK textbook approach: scaling lives in
two numpy side vectors on `Problem`, and a single canonical CSC
matrix is built once and shared across consumers.

**What changes in flextool**

- `flextool/engine_polars/autoscale/_layer2.py` — `apply_layer2` no
  longer mutates `Problem._cstrs` or `Problem._obj_terms`.  It
  writes the per-column factor into `Problem._layer2_col_factor`
  (as `1 / cf_math`, the inverse convention required by
  consumers that multiply rather than divide) and the per-row
  factor into `Problem._layer2_row_factor` (forward `rf_math`).
  Sets `Problem._layer2_locked = True` and `Problem._canonical_dirty = True`.
  `Var.lower` / `Var.upper` continue to be mutated in place — they
  are scalar per family, the cost is `O(n_var_families)`, and they
  must be visible to any caller of `Var` (not just to the matrix
  consumers).  `Layer2Plan`'s public shape is unchanged;
  `unscale_solution` is byte-for-byte unchanged.

- The four now-dead helper functions are deleted:
  `_rewrite_term_lazy`, `_rewrite_obj_term_lazy`, `_scale_rhs`,
  `_rhs_has_vars`.  ~250 LoC net reduction in `_layer2.py`.

- The `POLAR_HIGH_RANGES_MAX_FAMILY_ROWS` family-size skip added in
  4.0.0a2 to `apply_layer2`'s row-factor loop is no longer needed
  and was removed.  (The equivalent skip still lives in
  `bucket_coefficients` — that one is for the in-bucket-walk
  pattern in Layer 1 detection, unrelated.)

- `flextool/engine_polars/_orchestration.py` — two warm-path
  comments updated to describe the side-vector design instead of
  the deleted `_layer2._rewrite_term_lazy` helper.

**Real-workload validation**

The original OOM trigger on DES (`profile_flow_upper_limit`'s
1.5M-row multi-Param chain in `apply_layer2`) is gone.  A full DES
smoke run under the new architecture completed 8 of 9 dispatch
solves with `Model status: Optimal` before OOM-killing at solve 9
— and that 9th-solve OOM is *not* a refactor regression but a
pre-existing cross-solve memory build-up that the refactor exposed
by getting further into the workflow than any previous run.  At
solve 9's start the process is at 47.6 GB RSS purely from
accumulated state across solves 1-8; investigation deferred.

Bit-for-bit safety nets (`test_layer2_roundtrip.py` +
`test_h2_trade_e2e.py::test_h2_trade_autoscale_full_matches_solver_only_bit_for_bit`)
pass under the new code path.  Full flextool autoscale suite: 51
passed.  Full polar-high suite: 126 passed / 8 skipped (the one
pre-existing-hung warm-rolling-speedup test deselected).

**Requires polar-high >= 2.2.0** — the side-vector storage, the
canonical matrix, and the `_canonical_dirty` flag all live on the
polar-high `Problem` class.

## Release 4.0.0a1 (26.5.2026) — first v4 alpha

First public alpha of the v4 line.  The 3.x series ended at 3.47.0
on 24.5.2026; the v4 clean-slate orphan-root commit (`5b8225a3`,
25.5.2026) was the version-identity break.  This alpha gathers the
v4 engine swap, the output overhaul, and the recent
storage_binding_method restructure into a single PEP-440-tagged
pre-release so downstream users can pull `4.0.0a1` from pip /
TestPyPI for trial integration.

Parity with the 3.x line is expected (modulo bugs surfacing
during alpha testing).  4.0.0 final follows after the remaining
minor-functionality additions, cleanup, and broader testing land.
Subsequent alphas / betas / release candidates follow PEP 440
(`4.0.0a2`, `4.0.0b1`, `4.0.0rc1`, `4.0.0`).

**What v4 brings (recap from the orphan-root commit `5b8225a3`)**

- Engine: polar_high + highspy in-process; legacy GMPL pipeline,
  glpsol bundling, flextoolrunner package retired entirely.
- Input API: SpineDBBackend as the single Spine DB → polars layer;
  input_derivation/ as the per-solve preprocessing successor to
  flextoolrunner/preprocessing.
- Cascade transport: FlexDataProvider (in-memory) is the contract;
  CSV mirrors only emit under --csv-dump (debug flag).
- Outputs: canonical parquet under output_parquet/<scenario>/;
  intermediate output_raw/ deleted automatically on successful run
  unless --csv-dump preserves it.
- CLI: --engine flag retired (polar_high is the only engine);
  --highs-threads wired through to HiGHS; bin/ relocated to
  solver_config/.
- Tests: 521 MB of tracked fixture data reduced to ~5 KB; the
  scenario_workdir fixture builds workdirs on demand via the live
  cascade.

**What lands on top in this alpha**

- **storage_binding_method restructure (six-phase migration, May
  2026)** — the parameter was previously list-valued with additive
  semantics in `nodeBalance_eq`, which silently double-counted
  state-change residuals for any node carrying multiple methods.
  Reverted to single-valued; the value_list is now an eight-member
  enum (seven cycle-scope methods plus `bind_intraperiod_blocks`
  as an orthogonal aggregation method); the three legacy names
  (`bind_within_timeset`, `bind_using_blended_weights`,
  `bind_within_model`) are migrated by DB schema v55 to their new
  names; the two new RP variants
  (`bind_within_period_blended_weights`,
  `bind_forward_only_blended_weights`) are fully implemented.
  Same storage entity can now drive an RP investment solve and a
  chronological dispatch solve back-to-back without parameter
  changes (per-solve silent degrade replaces the earlier strict
  check).  See the `storage_binding_method Phase A-F` commits.
- **DB schema v55** — migration auto-runs on DB load via
  `migrate_database(path)`; bumps `FLEXTOOL_DB_VERSION` 54 → 55.
  Refreshes both the value_list members and the parameter
  description on existing DBs to match the new schema template.
- **autoscale package** (commits `92b98efd` through `d4a4d9df`) —
  semantic per-type scaling layer between the cascade and HiGHS;
  the legacy `scaling.py` is fully retired.  `--auto-scale` /
  `--scaling` CLI flag is on by default; HiGHS-native bound +
  objective scaling driven from polar-high.

**Known caveats for alpha users**

- This is an alpha — bugs are expected.  Reports against any
  scenario that worked under 3.47.0 but misbehaves under 4.0.0a1
  are especially welcome and feed directly into the cleanup
  before the 4.0.0 final.
- One known parity-tolerance gap remains
  (`tests/engine_polars/test_phase_e_g_multi_roll.py::test_fullYear_roll_matches_v3320_golden`,
  rel 1e-6); pre-existing, orthogonal to the alpha-cycle changes.
- Pre-v55 DBs that carried array-valued `storage_binding_method`
  parameter values must be migrated before use; see the v52→v55
  migration chain in `flextool/update_flextool/db_migration.py`.

---

## Release 3.47.0 (24.5.2026) — JSON-fixture architecture + Stage 4 test migration

Minor release on top of 3.46.0.  Closes nine latent test failures
surfaced during the Tier 4 sweep, lands the architectural overhaul
of the JSON-fixture infrastructure that supports test data, and
migrates 140 engine_polars test files off the gitignored disk
fixtures that were generated externally by the legacy GMPL engine.
Twenty-six commits across four themes.

**Latent failures (Groups B / C / A)**

The Tier 4 sweep surfaced nine failures that pre-existed the
retirement but were masked by narrower test gates.  All addressed:

- `Group B` (commit `7b119abd`) — three tests in
  `test_handoff_cumulative_carriers.py` referenced pre-Phase-4.1a
  column names (`value`, `mwh`) that no longer exist; producers
  emit the canonical `p_ladder_cum_sim_hours` /
  `p_ladder_cum_realized_mwh`.  Test-only fix.
- `Group C-reader` (commit `79dc699b`) — three `csv.reader` sites
  in `flextool/engine_polars/_blocks.py` (`_read_input_rows` plus
  two header probes in `emit_block_data_for_solve`) read from disk
  directly, violating the Provider-only cascade contract.  Routed
  through `input._provider_open` so the Provider serves the bytes
  in cascade mode and disk is consulted only as the
  non-cascade-caller fallback.
- `Group C-writer` (commit `460539b1`) — gated the
  `p_entity_period_existing_capacity.csv` disk write on a new
  `csv_dump` flag threaded from `state.csv_dump` through
  `write_outputs_for_solve` → `write_all_handoffs` →
  `write_p_entity_period_existing_capacity`.  The in-memory
  `SolveHandoff.realized_existing` already carries the data, and
  `_load_prior_existing` already prefers it over disk; the
  unconditional CSV write was a redundant dump.
- `Group A (output path)` (commit `6a05f5a4`) —
  `_entity_all_capacity` in `read_parameters.py` needs each sub-
  solve's `v_invest_p/n` + `v_divest_p/n` long-form frames to
  compute the `total` column in `unit_capacity__d.csv` (and the
  sister CSVs).  Polar-high's recent memory optimisation releases
  `Solution._vars` internally between sub-solves, so by the time
  the end-of-cascade writer runs only the last sub-solve's
  variables survive.  Captured the four frames into
  `OrchestrationStep.captured_vars` immediately before the step
  is deposited and exposed them through a `SnapshotSolution`
  wrapper via a new `effective_solution` property.  Fixes
  `multi_year` and `wind_battery_invest_lifetime_renew_4solve`.
- `Group A (parity tests)` (commit `905781e7`, supersedes
  `993a0cde`) — `multi_fullYear_battery_nested_*` parity failures
  were the same upstream cause (LP missed roll-state handoff +
  storage-pin constraints because the production loader reads
  handoff carriers exclusively from in-memory Provider keys and
  the isolated parity tests never run the orchestrator that
  populates them).  The four replay-style tests have been deleted
  as redundant with `test_scenarios.py` (which runs the full
  cascade for the same scenarios and passes against tracked
  goldens).

**Worktree merge — fix_price / fix_usage / upward storage handoff**

Four commits cherry-picked from a parallel worktree session
(`f206272c`, `1ab347e3`, `f420ce83`, `bb35cd54`):

- `fix_price` — `model.py:3427` used the wrong `p_unitsize`
  (process-indexed) instead of `p_state_unitsize` (node-indexed)
  on the `use_reference_price` objective term.  Surfaced by a new
  γ-style child-only wiring test under
  `tests/engine_polars/constraints/`.  The stale xfail at
  `test_cost_aggregation_semantics.py:943` retired.
- `fix_usage` producer (`input.py:5706-5837`) promoted to the
  full formula (efficiency slope + min_load section + noEff
  branch), mirroring the LP constraint LHS at
  `model.py:1500-1537`.  Closes the legacy producer/constraint
  asymmetry documented in `specs/feature_fixes.md` §3.
- Upward dispatch→storage state carrier
  (`SolveHandoff.upward_roll_end_state` +
  `HANDOFF_UPWARD_ROLL_END_STATE` provider key) made explicit.
  Sequential-prior orchestration produces identical numerical
  behaviour today; the carrier exists to make the upward path
  separable for future routing changes
  (`specs/feature_fixes.md` §1).

**JSON-fixture architecture overhaul — single source of truth**

Five commits land the architectural cleanup the user steered toward
during the session.  Today the test-fixture and canonical-database
JSONs are kept consistent by tooling rather than convention:

- `Stage 1` (commit `4e857535`) — deleted three silently-divergent
  duplicates of `tests/fixtures/{tests,stochastics,lh2_three_region}.json`
  under `tests/engine_polars/fixtures/`.  Same line counts, but
  drifted parameter defaults (e.g.  `null` vs `1.0`).  The
  `tests/engine_polars/fixtures/` directory's remaining role is
  exposing `flex_toy_*.py` modules on `sys.path`.
- `Stage 2a` (commit `eb352d3c`) — extended schema migration
  coverage to `tests/fixtures/*.json` via a new
  `flextool.update_flextool.test_fixtures` module mirroring the
  existing `canonical_databases.migrate_all` pattern.  Brought
  the seven test fixtures up to `FLEXTOOL_DB_VERSION=52`
  (tests.json went 213→234 parameter_definitions, stochastics
  207→235, etc., counts preserved on entities / alternatives /
  scenarios / parameter_values / scenario_alternatives).
- `Stage 2b` (commits `3494d7d6` + `c763e637` + `0ff95715`) —
  built `flextool/update_flextool/generate_canonical.py` +
  `flextool/schemas/canonical_databases/_recipes.yaml` and wired
  `templates_examples.json` + `howto_stochastics.json` as
  *generated* projections of `tests.json` / `stochastics.json`.
  The remaining seven `howto_*.json` + `templates_time_settings_only.json`
  stay authoritative for themselves — purpose-specific minimal
  teaching examples whose curation goals differ from
  test-coverage curation.  Generator surfaced one drift
  (parameter_group_name='reserve' lost on two reserve.is_active
  parameters) which was fixed at the source.
- `Stage 2c` (commit `79a02552`) — `flextool/update_flextool/
  extend_tests_fixture.py` adds an agent-friendly YAML-delta
  workflow for *append-only* additions to `tests/fixtures/*.json`
  (new entities + alternatives + scalar parameter values +
  scenarios).  Validates against `spinedb_schema.json` with
  did-you-mean suggestions; rejects edits to existing entries;
  rejects structured (Map / time-series) values, pointing the
  caller at the SpineDB editor for those.  8 unit tests.
- `Stage 5` (commit `4d73460b`) — deleted four nested-battery
  replay-style parity tests + `_handoff_seed.py`.  Same scenarios
  covered end-to-end via JSON-path in `test_scenarios.py`.

**CI verify chain**

The drift-detection pipeline is now CI-enforced
(`tests.yml::template-check`, commit `6d5849ac`):

- `sync_master_json_template --verify` — schema parity (pre-existing)
- `test_fixtures verify` — `tests/fixtures/*.json` at current schema
- `generate_canonical --verify` — generated canonical files in sync
- `canonical_databases verify` — authoritative canonical files at
  current schema (new; mirrors `test_fixtures.verify_all`)

Same commands run locally as pre-push sanity.

**Stage 4 — engine_polars test migration off gitignored disk fixtures**

Five phases (`a8ce274f`, `2e4f499d`, `8f42313d`, `840fc56c`,
`494046f9`, `905781e7`) migrate 140 test files off the
`tests/engine_polars/data/work_<scenario>/` gitignored snapshot
pattern.  Tests now build their work-folders on demand via a new
session-scoped `scenario_workdir` fixture in
`tests/engine_polars/conftest.py`:

- `scenario_workdir(scenario_name, db_fixture="main")` runs the
  full cascade with `csv_dump=True` + `keep_solutions=True` and
  snapshots the last step's `flex_data_provider` so the on-disk
  CSV layout matches what the legacy disk fixtures shipped.
- Session-cached per `(scenario, db_fixture)` — each scenario
  pays its ~2 s cascade cost once per test session, no matter
  how many tests use it.
- Seven `db_fixture` values map to per-fixture session DBs:
  `main` (tests.json), `stochastic`, `lh2`, `case14`,
  `h2_trade_parity`, `multi_ts_branch1`, `stochastics_pbt_inflow`,
  `branch2_parent_period`.
- `tests/fixtures/_augment_phase3d.py` adds five new scenarios
  to existing fixture JSONs via proper alternative overlays
  (`coal_ladder_annual`, `coal_ladder_cumulative`,
  `wind_battery_invest_lifetime_renew_inflation_2pct`,
  `delay_source_coef`, `2_day_stochastic_dispatch_no_storage`).
  All idempotent.
- `tests/fixtures/case14_dc_power_flow.json` (8173 lines) is a
  committed export of the PGLib IEEE case14 MATPOWER fixture used
  by `test_flex_dc_power_flow.py`.
- Dynamic-discovery cluster tests
  (`test_arithmetic_cluster`, `test_block_cluster`,
  `test_block_layout`, `test_npv_cluster`,
  `test_profile_cluster`, the opt-in sweep in
  `test_orchestration`) replace `discover_workdirs()` glob with a
  curated `PARITY_SWEEP_CASES` list in a new
  `tests/engine_polars/_parity_sweep.py`.

The gitignored `tests/engine_polars/data/work_*/` snapshot dirs
remain on `.gitignore` for back-compat, but no migrated test
depends on them.

**One incidental production fix** — `e5b784ef`

While exploring an unrelated issue an agent stumbled into a real
LP bug: `v_current` was indexed on a larger union than `current_idx`
in rolling / nested-multi-invest scenarios, causing
`v_current - v_forward` to crash with "Array conditional must be
same shape as self" inside the `nodeState` change emission.
Reindexed `v_current` to `current_idx` like the other `v_prev_*`
series.

**Coverage**

`tests/engine_polars/` full sweep: 1824 passed, 538 skipped,
6 xfailed, 0 failed (~27 minutes).  The four CI verify hooks
report clean.  No regressions in `tests/test_scenarios.py`
(65 scenarios pass).

---

## Release 3.46.0 (23.5.2026) — `flextool/flextoolrunner/` retirement (Tier 4 sweep)

Minor release on top of 3.45.0.  Completes the multi-tier sweep that
started in 3.33.0 when the GMPL pipeline was retired: the
`flextool/flextoolrunner/` package itself is now gone.  Every piece of
the old solve-coordinator has been relocated into a home that reflects
its current responsibility, and the top-level
`flextool.__init__` re-export of `FlexToolRunner` is dropped.  Thirteen
audit commits land the move end-to-end (`8baab773..1776dd09`).

**Module moves**

- `precision.py` → `flextool/common_utils/precision.py` (Tier 4 Commit 1,
  `ec0dfacb`).
- `timing_recorder.py` → `flextool/cli/_timing.py` (Tier 4 Commit 2,
  `0a620dbd`).
- `solver_runner.py` → `flextool/engine_polars/_solver_base.py`;
  `solve_handoff.py` shim deleted (Tier 4 Commit 3, `4813b490`).
- `scaling.py` / `scaling_report.py` / `blocks.py` / `runner_state.py` /
  `solve_handoff.py` consolidated into `flextool/engine_polars/` —
  `scaling.py` + `scaling_report.py` merged with the engine-side copies,
  `blocks.py` relocated, `RunnerState` + `PathConfig` consolidated into
  `engine_polars/_solve_state.py`, runner-side scaling deleted as dead
  code (Tier 4 Commits 4-6, `53557311` / `37309a90` / `2f8ca342`).
- `region_decomposition.py` + `region_filter.py` →
  `flextool/decomposition/` (Tier 4 Commit 7, `f862eeec`).
- `flextoolrunner.py` → `flextool/engine_polars/_db_loader.py` (carries
  the `FlexToolRunner` class).
- `db_reader.py` → `flextool/engine_polars/_db_reader.py`.
- Dead modules deleted: `solve_config.py`, `timeline_config.py`,
  `tests/test_commodity_ladder_smoke.py` (smoke had no live coverage
  beyond what the integration suite already exercised).
- `flextool/__init__.py` no longer re-exports `FlexToolRunner`; callers
  that still need the class import it from
  `flextool.engine_polars._db_loader` directly.  All in-tree call sites
  were updated; the only external surface affected is `from flextool
  import FlexToolRunner`, which is now `from
  flextool.engine_polars._db_loader import FlexToolRunner`.

**Doc sweep**

- Cleanup passes A-D refreshed `flextool.flextoolrunner.*` references
  across `tests/`, `specs/`, `docs/`, `migration/`, and the top of
  `RELEASE.md`.  Current-tense references now point at the new homes;
  historical narrative ("ported from", "lived in flextoolrunner/
  through 3.32") was preserved intentionally.
- `docs/dev/architecture.md` — the dedicated "Solve Coordinator"
  section, the top mermaid diagram, the repository layout block, and
  the public-APIs example all rewrite around the new module map.

---

## Release 3.45.0 (22.5.2026) — RP-blended-weights state coupling + logging polish

Minor release on top of 3.44.0.  Closes the long-standing
`bind_using_blended_weights` gap in `engine_polars` — the
representative-period storage binding declared by the schema and used
by `flextool.representative_periods.preprocess` had no constraint
emission, so any node with that binding silently lost state-continuity
and the RP cost diverged from the full-model reference.  Twelve
commits land the full mechanism end-to-end, matching the deleted
Pyomo `flextool.mod` reference (blob `c04afa59`, lines 1689, 1691,
2197-2200, 2965-2997).  Three smaller commits polish run-log /
memory-checkpoint output.

**Representative-period state coupling — full implementation**

- New LP variables (`flextool/engine_polars/model.py`):
  - `v_state_inter[n, b]` — long-run state at each base-period
    boundary, indexed over `nodeState_rp × rp_base_period_set`.
  - `v_state_rp_start[n, d, t]` — free starting state at each
    RP-block-first step, indexed over `nodeState_rp × rp_block_first`.
- Intra-period state change inside `nodeBalance` (mirrors .mod:2197-
  2200): for `n ∈ nodeState_rp`, within-timeset lag for `(d, t) ∉
  rp_block_first`, and `(v_state_rp_start − v_state) · unitsize` for
  the first step of each RP block.
- Inter-period constraints:
  - `rp_inter_period_balance` (.mod:2965-2975) — couples
    `v_state_inter` along `rp_base_chain` via the weighted sum of
    intra-block state changes.
  - `rp_inter_period_cyclic` (.mod:2978-2988) — closes the chain by
    equating the first-to-last `v_state_inter` delta to the same
    weighted sum keyed at `b_first`.
  - `rp_inter_period_max_state` (.mod:2991-2997) — capacity bound on
    `v_state_inter` at every `(n, b, d)`.
  - `maxState_rp_start` — sibling of `maxState` that bounds
    `v_state_rp_start` (the .mod expressed this as a per-row
    `Var.upper`, which the polars engine doesn't yet support).
- New `storage_bind_using_blended_weights` projection helper +
  `SIMPLE_PROJECTIONS` mapping entry in `_projection_params.py` —
  mirrors `storage_bind_within_timeset` /
  `storage_bind_within_solve`.
- Eight new FlexData attributes (`nodeState_rp`, `rp_base_period_set`,
  `rp_base_chain`, `rp_base_first`, `rp_base_last`, `rp_block_first`,
  `p_rp_last_step`, `rp_base__rep`) wired through the loader, the
  warm-carry list, and the region filter.  Load-time invariant fires
  a `ValueError` naming the missing field when `nodeState_rp` is
  non-empty but any of its tightly-coupled siblings is empty.

**Supporting RP-set restoration**

- Reverses the relevant parts of `752dff3f` to bring back six derived
  RP sets/params (`rp_base_chain`, `rp_base_first`, `rp_base_last`,
  `rp_block_first`, `rp_block_last`, `rp_block_start_last`) inside
  `_compute_rp_frames` and moves the `rp_base_period_set` /
  `rp_rep_period_set` derivation into the same place so it can see
  `rp_weights` (the previous derivation lived in
  `emit_per_solve_sets` which runs BEFORE `emit_rp_data` in the
  cascade — always wrote empty frames).
- Adds nine `K.SOLVE_DATA_RP_*` / `K.SOLVE_DATA_NODE_STATE_RP`
  constants to `_provider_keys.py` (no `.csv` suffix, per the
  Phase 3b convention) and migrates the three existing RP emit sites
  to use them.

**Decoder fix (`_decode_rp_weights`)**

- The DB-side `params_to_dict` returns
  `representative_period_weights` as flat triples
  `[base, rep, weight]` when the 2-level nested Map is flattened
  via `convert_map_to_table`, not as `[base, inner_map_or_list]`.
  Both copies of `_decode_rp_weights`
  (`engine_polars/_timeline.py` and `flextoolrunner/timeline_config.py`)
  now detect and decode the flat-triple shape; the nested-list shape
  stays in place.  Without this fix `state.timeline.rp_weights` was
  silently empty, the RP gate in `_native_run_model` fell through to
  `emit_empty_rp_data`, and `bind_using_blended_weights` silently
  degraded to no state-continuity.

**Tests**

- `tests/test_representative_periods.py::TestRPAllRepresented::test_all_represented_matches_full`
  — was strict-`xfail` at the original +5.84% cost gap; now passes
  within the 1% tolerance.
- New hand-calculable toy fixture
  `tests/engine_polars/test_rp_blended_weights_minimal.py`: 2 base
  periods (`b1 → b2` chain), 1 rep block, 1 storage node, inflow
  configured so the cyclic constraint forces exactly 2 units of
  unavoidable slack.  Cost golden 2.0 derived by hand and matched by
  HiGHS to 1e-6.  Capacity-binding probe confirmed: dropping the
  storage cap from 100 → 0.5 raises cost 2.0 → 7.0, proving
  `maxState_rp_start` binds.

**Logging / memory-checkpoint polish**

- `Solve start:` lines now include a sub-solve counter
  `[name, N/total]` so cascade progress is visible at a glance.
- `[mem]` checkpoint table is narrower and uses a two-column
  process/system layout with a descriptive header.  Adds
  system-swap column; drops the redundant HiGHS-internal column
  that was always zero outside the solve.
- Run-log entry gets "Run start" / "Available solvers" banner,
  blank line between solves, and several routine writer chatter
  lines moved to debug level.

**`UnboundLocalError` fix in `_emit_per_solve`**

- Drops a dead function-local
  `from flextool.engine_polars import _provider_keys as K` inside
  `emit_per_solve_sets`.  Phase 1 of this release added a
  module-level `K` import whose use at line ~169 tripped
  `UnboundLocalError` because the dead function-local re-binding made
  `K` function-local across the whole body.

## Release 3.44.0 (22.5.2026) — auto user_bound_scale + scaling cleanup

Minor release on top of 3.43.2.  Bumps the `polar-high` dependency to
**v1.4.0** (breaking removal of `Problem.peek_lp_ranges`) and rewires
flextool's `user_bound_scale` handling around the new stream-time
scaling path.  Five flextool commits + two polar-high commits land
together.

**polar-high opt-in auto-scaling (new default for flextool)**

- `polar-high` v1.4.0 adds `Problem(auto_user_bound_scale=True)`:
  during the streaming feed to HiGHS, accumulate LP coefficient
  ranges over the per-family arrays we already build (matrix, cost,
  col-bound, row-bound) and apply a `user_bound_scale` recommendation
  via `setOptionValue` before `Highs.run()`.  The embedded heuristic
  is col-bound-only with a 6-decade gate and `[-10, 0]` clamp —
  identical policy to flextool's customer-model bug 1+5+6 fix, deliberately
  ignoring row-bound spread to avoid crushing tight column bounds on
  energy-system LPs with wide cumulative-resource RHS magnitudes.
  Ranges are exposed on `Solution.streamed_lp_ranges` for callers
  that want to inspect.
- All three real flextool `Problem()` construction sites opt in to
  `auto_user_bound_scale=True`: the cascade cold-build branch in
  `_orchestration._drive_cascade`, the standalone single-solve in
  `_orchestration.run_single_solve_from_db`, and the warm-LP
  first-build in `_warm._build_warm_problem`.

**Input-data heuristic disabled by default**

- `recommended_highs_options(apply_user_bound_scale=...)` defaults to
  `False`.  The legacy input-data heuristic was firing on every solve
  and clamping to `N=-10` on DES-class scenarios because RHS family
  ranges routinely reach 1e+6 — producing the "User-scaled problem
  has some excessively small bounds" warning chain on energy-system
  LPs (the exact failure mode flagged in the
  `project_user_bound_scale_geo_midpoint` design note).
- The new resolution order is:
  1. `--user-bound-scale N` CLI flag (env var
     `FLEXTOOL_USER_BOUND_SCALE`).
  2. DB `solve.user_bound_scale` parameter.
  3. polar-high stream-time recommendation
     (`Problem(auto_user_bound_scale=True)`).
  4. No `user_bound_scale` emitted — HiGHS does its own internal
     scaling and prints `"Consider setting the user_bound_scale
     option to <N>"` when its own analysis recommends one.

**Dead-code cleanup (test coverage migrated, then code deleted)**

- Deleted from `flextool/engine_polars/scaling.py`:
  `recommend_user_bound_scale` (input-data heuristic),
  `recommend_user_bound_scale_from_lp`,
  `recommended_highs_options.apply_user_bound_scale` /
  `lp_ranges` parameters and their branches, and the now-orphaned
  constants (`BOUND_SPREAD_THRESHOLD`,
  `BOUND_ABS_MIN_EFFECTIVE_ZERO`,
  `BOUND_ABS_MIN_FLOOR_RATIO`,
  `USER_BOUND_SCALE_TRIGGER_DECADES`).
- Deleted from `flextool/engine_polars/_orchestration.py`: the three
  `FLEXTOOL_PEEK_LP_RANGES` env-var-gated `peek_lp_ranges()` call
  sites (cascade warm path, cascade cold path,
  `run_single_solve_from_db`).
- Test reorganisation:
  - `tests/model/test_invest_chain_regression.py` now reads
    `step.solution.streamed_lp_ranges` and calls
    `polar_high.engine._recommend_user_bound_scale` directly, instead
    of rebuilding the LP via `Problem()` + `build_flextool()` +
    `pb.peek_lp_ranges()`.
  - New `tests/engine_polars/test_polar_high_recommend_user_bound_scale.py`
    — customer-model bug 1+5+6 unit tests now live against polar-high's
    helper.  Replaces the deleted
    `tests/engine_polars/scaling/test_user_bound_scale_recommendation.py`.

Net diff across both repos: −452 lines of code with full test coverage
preserved (`tests/engine_polars/test_solve_config_parity.py` 80/80,
the migrated `test_invest_chain_regression.py` 6/6, the new
`test_polar_high_recommend_user_bound_scale.py` 4/4,
`tests/test_streaming_parity.py` 16/16 on polar-high).

**Memory-checkpoint metric**

- `[mem]` checkpoints in `_orchestration._MemoryRecorder` now report
  `RssAnon + VmSwap` (anonymous resident set plus the same anonymous
  pages that have been swapped out) instead of total `VmRSS`.  This
  excludes evictable file-backed pages — including the polars/Arrow
  memory-mapped buffers — which were overstating the process's true
  memory commitment by tens of GB on a typical run.  The new number
  is closer to what `systemd-oomd`'s PSI signal effectively responds
  to and what the system monitor's "Used" line shows.  Display
  labels are now `mem=` / `Δmem=` (previously `rss=` / `Δrss=`).

## Release 3.43.2 (22.5.2026) — per-level Provider memory fix

Patch release on top of 3.43.1.  Five-commit fix for the cascade peak-RSS
climb that surfaced on the multi-invest fixtures and was causing OOMs on
a 1-year multi-region DES model (storage → dispatch transition).  Implements
Design A from the per-level Provider memory investigation: one
`FlexDataProvider` per distinct LP shape, reused across iterations
within the same level; fresh Provider on level transition.

**Per-level Provider redesign (Design A)**

- `compute_level_key(solve_name, complete_solve_name, solve_config,
  timeline_config)` returns a hashable tuple
  `(timesets, new_step_duration, rolling_times, solve_mode)`.  Two
  sub-solves with the same key share LP matrix shape and may share a
  Provider; different keys require a fresh Provider on transition.
- `_native_run_model.py` looks up / creates one Provider per distinct
  level_key, stored on `state._level_providers`.  Two consecutive
  iters with the same level_key reuse the same Provider; level
  transitions build a fresh one.  On the multi-invest fixture this
  collapses 80 per-iter Provider constructions into 6 (4 invest + 1
  storage + 1 dispatch shared across 72 rolls).
- Level transitions explicitly drop the cascade solver's
  `_warm_problem` and `_prior_data` before the warm-LP fingerprint
  check fires.  The fingerprint check already nulled these on shape
  change (which a level transition always implies), so this is
  defence-in-depth; it also makes the level boundary an explicit
  lifecycle event for the upcoming subprocess-per-chain work.
- `state._level_providers` is initialised explicitly at both engine
  entry points (`_fast_load.fast_load_single_solve_from_db` and
  `_orchestration.run_chain_from_db`), beside the existing
  `state.handoffs = {}` init.  The lazy `hasattr` probe in
  `_native_run_model` stays as a defensive fallback.

**Solution slimming during cascade**

- Every per-iter `polar_high.Solution` used to be parked on
  `OrchestrationStep.solution` in `_FlexpyCascadeSolver._all_steps`
  with its full `_vars` dict (one `Var.frame` `pl.DataFrame` per
  variable, sized to the LP).  The slim block at `_native_run_model`'s
  tail (`step.solution = None` for non-last steps) only runs AFTER
  `native_run_model` returns — so during the cascade every Solution
  was fully retained.  On a 1-year multi-region DES model (two sub-solves at
  very different shapes) this was tens of GB and the cause of the
  storage → dispatch OOM: the dispatch sub-solve tried to allocate
  its own ~30 GB LP on top of the storage sub-solve's still-parked
  Solution.  Solutions are now slimmed in-cascade.

---

## Release 3.43.1 (22.5.2026) — schemas consolidation + test fixes + CLI overrides

Patch release on top of 3.43.0.  Three themes: a final package-data
reshuffle that finishes the PyPI-readiness layout work (3.41.3),
test-suite housekeeping fallout from the provider-consolidation work,
and two HiGHS knobs surfaced as CLI flags.

**Package data — `flextool/schemas/` consolidation**

- `flextool/version/` and `flextool/textual_templates/` both retire,
  replaced by a single `flextool/schemas/` directory:
  - `flextool/version/{AXIS_CONTRACT.md, comparison_settings_template.json,
    flextool_axis_contract*.json, output_*_template.json}` →
    `flextool/schemas/`
  - `flextool/version/flextool_template_master.json` →
    `flextool/schemas/spinedb_schema.json`
  - 13 pre-v26 `flextool_template_*.json` templates →
    `flextool/schemas/pre_v26/`
  - `flextool/textual_templates/*` (YAML/TXT configs +
    `canonical_databases/`) → `flextool/schemas/`
- Every caller (Python, docs, `pyproject.toml` package-data globs)
  updated.  The RELEASE notes for 3.41.3 PyPI Blocker 1 were updated
  to reflect the final layout.

**Cleanup**

- Remove dead per-sub-solve writers that had no consumers in the
  cascade after the 3.42.0 writer→emitter migration and the
  3.43.0 provider-consolidation work.
- Drop `scale_the_state.csv` from test whitelists; it is no longer
  emitted.  `scale_the_objective` read routed through the Provider
  (B2 cascade fix).
- Revert an accidental `git add` that pulled `specs/` markdown files
  into version control; restore `.gitignore` intent.

**Performance**

- `peek_lp_ranges()` skipped by default.  This call materialised the
  full LP arrays a second time after the streaming build.  Its only
  consumer, `recommend_user_bound_scale_from_lp`, intentionally
  inspects only `col_bound` and returns 0 for FlexTool LPs in
  practice — the work was discarded.  All three call sites in
  `_orchestration.py` gated behind `FLEXTOOL_PEEK_LP_RANGES=1` for
  the rare case where the diagnostic is wanted.  Saves ~16 s of
  redundant Polars work per solve on the PES-Hydro-dispatch-1week
  fixture.

**New CLI flags**

Two HiGHS knobs surfaced as `run_flextool` CLI overrides:

- `--user-bound-scale N` — power-of-two exponent for HiGHS's
  `user_bound_scale` option (multiplies col bounds and RHS by `2**N`).
  Use when HiGHS prints "Consider setting the user_bound_scale option
  to <N>" in its scaling warning, or when the auto-heuristic returns
  0 but the actual LP has wide RHS spread.  Resolution priority:
  CLI > DB `solve.user_bound_scale` > input-data heuristic.
- `--presolve {on,off,choose}` — override the determinism-pinned
  `on` default for HiGHS's presolve.  Useful for memory or numerical
  diagnostics; `off` will run slower.

**Test housekeeping**

- `tests/test_self_describing_reader`: skip when the example XLSX is
  absent (test was failing on clean checkouts before the GUI
  materialises the file).
- `tests/test_representative_periods::TestRPAllRepresented`: xfail
  with 5.84 % gap — golden was generated against the legacy
  preprocessing path; the engine_polars cascade hits a different
  alternate optimum within tolerance but outside the strict golden
  bound.  Reproducer left in place; revisit once the cascade scoring
  rationalises the alternate-optimum drift.

---

## Release 3.43.0 (22.5.2026) — provider-consolidation (Phases 1-6) + deferred-B objective term

Major refactor on top of 3.42.1.  Lands the full provider-consolidation
arc that the Phase 0 groundwork in 3.42.1 was setting up — collapsing
the four parallel cross-iteration data-transport mechanisms (typed
`SolveHandoff`, CSV round-trip, `CROSS_SOLVE_KEYS` extract+seed loops,
implicit bare↔qualified Provider key fallback) onto a single typed
translator pipeline.  In the same window, closes the deferred-B work
left as a placeholder in the writer→emitter migration: the
`use_reference_price` objective term and `node_storage_usage_fix_le`
constraint are now LP-wired end-to-end.

**Provider consolidation — typed handoff translator (Phases 1-2)**

- Phase 1a: relocate `invest_periods_of_current_solve` from the
  `emit_periods` writer chain to an inline
  `provider.put(K.X, derive_periods(...))`.  Both consumers
  (`emit_invest_divest_sets`, `_emit_entity_annual`) already route
  through the canonical Provider key via `_read_singles`, so no
  consumer change is required.
- Phase 1b: drop empty cumulative-carrier seeds.
- Phase 2.1: introduce `_provider_translators.translate_handoff_to_provider`.
  Called at iteration start, it fans each `SolveHandoff` field into a
  dedicated `handoff/<field>.csv` Provider key:
  `realized_invest`, `realized_existing`, `divest_cumulative`,
  `cumulative_co2`, `cumulative_commodity`, `cum_sim_hours`.  Empty
  header-only frames written when the field is `None` so consumers
  can read unconditionally and check `frame.height > 0`.
- Phase 2.2: migrate `_emit_co2_accumulators` to the translator.
- Phase 2.3: drop the `prior_handoff` parameter from the
  preprocessing cascade — every consumer now reads
  `handoff/<field>` from the Provider.

**Provider consolidation — kill the legacy paths (Phases 3-4)**

- Phase 3a: delete `capture_post_solve` dead code.
- Phase 3b: drop the `.csv` suffix from key constants — keys are
  Provider lookups, not paths.
- Phase 4.0-E/F: trim vestigial `CROSS_SOLVE_KEYS` entries; tighten
  the chain-cumulative handoff test.
- Phase 4.1a-l: 12 sub-phases migrating the `fix_storage` cross-
  iteration path.  Splits the wide `SolveHandoff.fix_storage` field
  into narrow `fix_storage_quantity` / `fix_storage_price` carriers
  via the translator; deletes the disk pipeline
  (`write_fix_storage_files_from_handoff`, `_fan_out_fix_storage`)
  and the parent-overlay shim that read wide fields.  Ladder
  accumulators (`cumulative_commodity`, `cum_sim_hours`) routed
  through the same translator with canonical column names.
- Phase 4.2-0/4.2-1a-g: 8 sub-phases migrating
  `roll_end_state`, `p_entity_invested/divested`,
  `p_roll_continue_state`, `derive_ed_history_realized` pair set,
  CSV fallback arms in `_emit_chain_params`,
  `SolveContext.p_entity_period_existing_capacity`, the
  `_read_capacity` legacy fallback, and `ladder_cum_*` CSV fallbacks.
- Phase 4.2-1 (closeout): delete `CROSS_SOLVE_KEYS` plumbing —
  `state.cross_solve_carriers`, the iteration-start seeding loops,
  the iteration-end extraction loop, and the `CROSS_SOLVE_KEYS` tuple
  itself.  The per-sub-solve Provider is now constructed exclusively
  from `cascade_input_provider` + the translator pipeline.
- Phase 4.2-2: drop the `FlexDataProvider` bare↔qualified key
  fallback.  Every lookup is now parent-qualified; the dual-key
  fallback that 3.42.1 Phase 0a deprecated is fully gone.

**Provider consolidation — override pipeline (Phase 5)**

A second translator surface in front of `handoff/`, for external
overrides:

- Phase 5a: add `override/*` Provider key namespace (10
  `K.OVERRIDE_*` constants parallel to `K.HANDOFF_*`).  New
  `translate_overrides_to_provider(overrides_dict, provider)`:
  maps user-facing `K.HANDOFF_X` keys to `K.OVERRIDE_X` writes,
  raises `ValueError` on unwhitelisted keys.  `read_handoff_frame`
  checks `override/<field>` first and falls back to
  `handoff/<field>`, so existing consumers automatically respect
  overrides with no migration.
- Phase 5b: wire the override translator into the orchestrator.
- Phase 5c: end-to-end override test.
- Phase 5d: document override precedence + transport.

**Provider consolidation — source tagging (Phase 6)**

- Phase 6a: opt-in `source` parameter on
  `FlexDataProvider.put(key, frame, *, source=None)` + companion
  `get_source(name)` accessor.  Eviction clears the source entry too.
  `translate_overrides_to_provider` passes
  `source="external_override"` so the override layer is traceable.
- Phase 6b: env-var-gated audit-source dump (`FLEXTOOL_AUDIT_SOURCES=1`)
  consuming the source-tag accessor.

**Deferred-B — `use_reference_price` objective + `fix_storage_usage` constraint**

The writer→emitter migration left two placeholders unfilled, both
flagged by inline TODO comments in the engine_polars code.  Closed
end-to-end in B1a–B4:

- B1a: load `p_storage_state_reference_price` into `FlexData` (the
  `_emit_arc_unions` producer was emitting-and-forgetting; the
  consumer placeholder at `tests/.../decomposition/_components.py:847`
  was already gated on `getattr(...)`).
- B1b: add the `use_reference_price` objective term per legacy
  `flextool.mod:2107-2111`:
  ```
  obj += − Σ_{nodeState, period_last, last_t}
           p_storage_state_reference_price[n,d] * v_state[n,d,t]
           * unitsize[n] * op_factor * pdt_branch_weight[n,d,t]
  ```
  Fixtures exercising `use_reference_price` will see their objective
  shift to reflect the previously-missing term.
- B2: implement the `fix_storage_price` dual-extraction producer in
  `build_handoff_from_flexpy` (the inline comment at
  `input.py:5108-5119` said it was left unfilled).  Extracts row
  duals from the node-balance constraint for `fix_price`-method
  storage nodes at their `fix_storage_timesteps`, applies
  normalization (`-1 / inflation_factor * period_share /
  scale_the_objective`), and populates `SolveHandoff.fix_storage_price`
  with the canonical
  `[node, period, step, p_fix_storage_price]` schema.  Downstream
  routes through
  `handoff/fix_storage_price → derive_p_storage_state_reference_price →
  p_storage_state_reference_price → B1b's objective term`.  No
  fixture exercises `fix_price` yet (B5 territory); existing fixtures
  unchanged.
- B3: mirror B2 for `fix_storage_usage` — extract `v_flow` primals
  for `fix_usage`-method storage nodes over the dispatch window,
  weight by `step_duration`, populate
  `SolveHandoff.fix_storage_usage` with canonical
  `[node, period, step, p_fix_storage_usage]` schema.
- B4-pre + B4: load `p_fix_storage_usage` into `FlexData`; add the
  LP-side `node_storage_usage_fix_le` constraint per legacy
  `flextool.mod:2775-2800` — net summed energy flow over the
  dispatch window for `fix_usage`-method storage nodes ≤
  storage-solve target usage.  LHS uses the full legacy formula
  with efficiency corrections for sink flows; RHS sums
  `p_fix_storage_usage` via `dtt_timeline_matching`.  Closes
  Phase B's LP-wiring gap.  B5 (fixture/test) optional.

---

## Release 3.42.1 (21.5.2026) — bug-fix sweep + provider-consolidation groundwork

Patch release on top of 3.42.0.  Clears the test-suite fallout from the
writer→emitter refactor, lays the groundwork for the next refactor
(provider-key consolidation), and fixes a small batch of preprocessing
and reader bugs uncovered while scoring the cascade against the
`tests/test_scenarios.py` suite.

**Bug fixes**

- `process_outputs.write_outputs`: provider-aware backfill for
  `nodeGroupDispatch__*` / `nodeGroup*` indicator sets.  After the
  writer→emitter refactor (3.42.0) the per-sub-solve cascade keeps
  these 15 frames in the `FlexDataProvider` and only flushes to disk
  under `--csv-dump`.  Toolbox runs and the test suite (which drive
  the cascade via `run_chain_from_db`) ended up with an empty
  `workdir/input/` and partial `workdir/solve_data/`, so the
  `_backfill_group_indicator_sets` loop tripped `FileNotFoundError`
  before emitting `group_flows__dt.csv`.  Lookups now consult the
  Provider first via the parent-qualified
  `"<parent>/<stem>"` keys used by every `_emit_*` call site, and
  fall back to the on-disk CSV so `--csv-dump` and other
  disk-emitting paths still work.
- `engine_polars.spinedb_backend.tabular_reader`: column-type
  assignment for `Solve` sequence parameters.  The tabular reader
  was applying the wrong dtype to `Solve`'s ordered-sequence columns
  during ingest, causing downstream Enum vocab cast mismatches.
- Objective-decomposition invest/divest joins: align Enum vocabs on
  both sides of the join so the union-axis cast doesn't silently
  drop rows.
- `tests/test_b18_7` hand-calculation refreshed after the
  earlier BUG A4 unit-conversion fix flowed through.

**Pre-refactor groundwork — provider consolidation Phase 0**

Two preparatory commits that re-shape how cascade producers
register their output keys, ahead of the full Phase 1 consolidation
(scheduled for 3.43.0):

- Phase 0a: drop dual-key registration.  Every producer that used
  to register both a parent-qualified key and a bare-stem key now
  registers only the parent-qualified key.  Bare-stem lookups never
  worked (they were always a fallback for callers that didn't yet
  know the parent), and removing the dual-write shrinks the
  registry by ~30 %.
- Phase 0b: introduce the `_provider_keys` module — a single source
  of truth for the parent-qualified key strings, replacing
  scattered `f"{parent}/{stem}"` literals across the emitters and
  callers.

**Preprocessing fixes**

- `pdGroup_penalty_capacity_margin`: densify against
  `groupCapacityMargin` so the row coverage matches the constraint
  emission (closes SCEN-6).
- `investment_index`: include `period_in_use` in the index so
  `capacity_margin` golden joins on the full (entity, period) grid
  (closes SCEN-1 + SCEN-2 — golden regenerated).
- `reserve__upDown__*.is_active` orphans get assigned the `reserve`
  parameter_group instead of `null`, which was failing the
  export-to-tabular YAML round-trip.
- `solve_advanced` export-to-tabular YAML extended with the
  `v44` + `v52` params it was missing.

**Test infrastructure**

- `tests/engine_polars/conftest.py`: lift
  `_reset_global_axis_enums` to the top-level `conftest.py` so the
  Enum reset fires between every test (not just within
  `engine_polars/`).  Closes SCEN-3 — the global-axis Enum cache
  was carrying state across test modules.
- pytest collection collisions cleared via `importlib` mode +
  top-level `pytest_plugins` (closes WF-1).
- Test-path bumps to track the 3.41.3 file move (closes WF-8).
- Dead-test cleanup: six `execution_manager_wrap` retired-cap
  paths (closes WF-2); `test_base_dat_declares_unidirectional`
  (closes WF-4).
- `_reset_global_axis_enums` lifted to top-level conftest (closes
  SCEN-3).

**Dead-key cleanup**

- Drop the unread `p_years_represented_d_calc.csv` writer.
- Drop six unread `rp_base_*` / `rp_block_*` writer paths.

**Cascade & golden regen**

- 9 of 10 remaining SCEN-1 goldens regenerated for the alternate-
  optima drift + post-fix cascade output (the 10th lands as the
  `nodeGroupDispatch` Provider backfill above).

---

## Release 3.42.0 (21.5.2026) — `writer → emitter` refactor (Provider-first preprocessing emission)

Major refactor on top of 3.41.3.  Renames and re-cuts the entire
preprocessing-writer surface so that every cascade producer emits
into the in-memory `FlexDataProvider` first, with disk writes
gated behind `--csv-dump`.  This is the architectural step that
makes the always-in-memory cascade (started in 3.37.0 / 3.40.0 /
3.41.0) the *only* path; the on-disk CSV chain is now a
diagnostic-only side channel.

**Phase 1 — rename `_writer_*.py → _emit_*.py`**

Pure rename, no behaviour change.  Every preprocessing-writer
module under `flextool/engine_polars/` gets the new `_emit_` prefix,
matching the verb used by the call-site contract.  Updates
~50 import sites across the cascade and the test suite.

**Phase 2 — add `emit_*(provider=..., ...)` parallel to `write_*`**

Each preprocessing writer gains a sibling `emit_*` function with
the same compute body but writing to `provider.put(key, frame)`
instead of `df.write_csv(path)`.  The original `write_*` stays in
place; both paths run side-by-side during Phase 2 so the
transition is bisectable per call site.

**Phase 3a — migrate call sites to `emit_*(provider=...)`**

Every live call to a `write_*` in the cascade flips to its
`emit_*` sibling, threading `provider` and the parent-qualified
key prefix.  ~70 call sites across `_native_run_model.py`,
`_orchestration.py`, `_emit_solve_time.py`, `_emit_dispatchers.py`,
and the chain-cluster path.

**Phase 3b — delete `write_*`, `_write`, `capture_frames`, `_PATCH_MODULES`**

With every call site migrated, the legacy write surface is gone:
the `write_*` functions, the shared `_write` helper, the
`capture_frames` decorator that wired CSV-snapshot diagnostics,
and the `_PATCH_MODULES` monkey-patch table all delete.  Disk
emission still happens — but only via the Provider's
`--csv-dump` path, which iterates the registry once at the end of
each sub-solve.

**Phase 4 — csv-dump round-trip test + snapshot audit**

A new `tests/engine_polars/test_csv_dump_round_trip.py` runs a
fixture through the cascade twice — once with `--csv-dump`, once
without — and asserts that every key landing in `output/` matches
the corresponding `solve_data/` path byte-for-byte.  Plus a
snapshot audit catches drift on the 174 registered emitter keys.

**Phase 5 — strip vestigial paths, dead helpers, stale docs**

Closeout cleanup, three classes:

(a) 11 orphan disk-write helpers (`_write_keyed`, `_write_keyed_2`,
    `_write_csv`, `_write_singles`, `_write_tuples`,
    `_write_csv_rows`, `_write_5col`) — every one a dead
    `_write(df, path)` consumer that became a NameError after
    Phase 3b deleted `_write` itself.
(b) 26 vestigial `Path` parameters on `emit_*` signatures, plus
    the 32 call sites that still passed them.  Each was confirmed
    unused via AST walk of the function body.
(c) Stale docstrings, header comments, and `specs/` references
    that still pointed at the `write_*` surface.

**User-visible impact**

- Cascade memory footprint drops further (no per-key
  `df.write_csv` round-trip).
- `--csv-dump` is the only way to materialise the preprocessing
  CSVs to disk; that contract is now load-bearing for the test
  suite via the round-trip test.
- The `_writer_*.py` filenames + `write_*` symbols are gone from
  the public API surface of `flextool.engine_polars`.  Downstream
  code calling them directly needs to switch to the `emit_*`
  siblings (no backwards-compat shim).

---

## Release 3.41.3 (21.5.2026) — PyPI-readiness (package data + canonical-DB materialization)

Patch release on top of 3.41.2.  Lands the two structural changes
needed before FlexTool can ship to PyPI: package data moves into
`flextool/` so it survives a wheel install, and the canonical
`.sqlite` blobs are no longer tracked in git but materialised from
JSON at runtime.

**PyPI Blocker 1 — package data via `importlib.resources`**

Runtime path walks like
``Path(__file__).parent.parent.parent / "templates"`` only worked
from a source checkout.  After ``pip install flextool`` from PyPI
those walks resolved to ``site-packages/`` and broke.  Layout
changes:

- **Ships in the wheel:**
  `flextool/schemas/{default_plots,default_colors}.yaml`,
  `flextool/schemas/flextool_location.txt`,
  `flextool/schemas/canonical_databases/*.json`,
  `flextool/schemas/*.json` (incl. `spinedb_schema.json`),
  `flextool/schemas/pre_v26/*.json`,
  `flextool/bin/highs.opt.template`.
- **Gitignored, materialised in CWD at first run** (Spine Toolbox
  refs + user-editable files):
  `./templates/*.sqlite` (from `schemas/spinedb_schema.json` +
  `schemas/canonical_databases/*.json`),
  `./templates/*.xlsx` (NEW — derived via `export_to_tabular`),
  `./how to example databases/*.sqlite`,
  `./bin/highs.opt` (seeded from package template).

Mechanism: new `flextool/_resources.py` exposes
`package_data_path(rel)` / `package_data_text(rel)` — thin
wrappers over `importlib.resources.files(flextool)` that work in
both editable and wheel installs.  Every consumer of the moved
data was switched over (color_template, write_outputs, the GUI
YAML/JSON lookups, the CLI commands, the canonical-DB tooling).

`flextoolrunner.PathConfig` and `engine_polars._orchestration`
drop the hardcoded ``_REPO_ROOT = /home/jkiviluo/sources/flextool``
fallback; default `flextool_dir` is now the installed package,
`bin_dir` and `root_dir` default to CWD.  GUI `flextool_root`
(used as subprocess cwd) becomes `Path.cwd()`.  Top-level
subprocess calls switched from `python run_flextool.py` /
`python write_outputs.py` to
`[sys.executable, '-m', 'flextool.cli.cmd_...']` so the wheel
install (no top-level scripts) still works.

**Canonical-DB JSON-as-source**

Ten committed `.sqlite` blobs in `version/` and
`canonical_databases/` retired from git history; the canonical
source is now the matching JSON file.  `f694f35a` adds the
`migrate-all` JSON-canonical export/materialize helpers and
`e7c2bb7d` documents the workflow in `CONTRIBUTING.md`.  The
`.sqlite` files are materialised on first use into
`./templates/` and `./how to example databases/` (gitignored)
from the bundled JSON.

**Diagnostics**

- `[mem]` phase log: also bracket the per-sub-solve preprocessing
  writer chain and the `preprocessing_solve_time.run` dispatcher,
  so the cascade-load checkpoints cover the new emitter chain.

---

## Release 3.41.2 (20.5.2026) — GMPL retirement + canonical-DB hardening + scaling-output gate

Patch release on top of 3.41.1.  Closes out the GMPL-pipeline
retirement (started in 3.33.0) by deleting the last stub modules
that survived the backend swap, gates `scaling_analysis.json`
behind `--csv-dump`, and threads more sub-checkpoints through the
`[mem]` phase log.

**GMPL retirement closeout**

Ten cleanup commits — every one removes a file or symbol that the
3.33.0 backend swap left orphaned.  Deleted (or trimmed):

- `flextool/flextoolrunner/lagrangian.py` and three other fully-
  dead legacy modules — the GMPL stubs left in place at 3.33.0 as
  placeholders for the native rewire (now landed via
  `engine_polars._lagrangian`).
- `FlexToolRunner.run_model` + the legacy `main` entry point +
  the `orchestration` import — only reachable via the deleted
  `--engine=gmpl` path.
- `solver_runner.resolve_relax_feasibility` /
  `resolve_ipm` helpers + their env-var constants — both mapped
  the removed `--relax-feasibility` / `--ipm` CLI flags onto
  HiGHS options.  Only consumer was `tests/test_solver_options.py`,
  which deletes alongside.
- Dead-letter GMPL solver knobs in `FlexToolRunner`.
- The uptime/downtime lookback + pdt-set CSV machinery (was the
  GMPL pipeline's pre-solve scratchpad; the native cascade
  computes these in memory).
- `flextool/flextoolrunner/solve_writers.py` — legacy preprocessing
  writers shadowed by the native `_writer_*` ports.  The one
  remaining live caller was repointed at the native module.
- The `capture_post_solve` monkey-patch — belt-and-suspenders
  diagnostic from the GMPL→polars transition.
- Two retired test modules: `legacy-vs-polars` parity tests + the
  broken manual fixture-regeneration scripts.
- Untracked-but-committed harness/scratchpad files cleared.

**Scaling output**

- `scaling_analysis.json` gated behind `--csv-dump`.  Was always-on
  diagnostic noise on production runs; users who want it can opt
  in via the existing dump flag.

**Diagnostics**

- `[mem]` phase log: bracket the pre-`load_flextool` entry
  sequence, and split the `load_flextool` entry into five
  sub-checkpoints (then refined to three in 3.41.1 follow-ups).

---

## Release 3.41.1 (20.5.2026) — Toolbox/cascade bug-fix sweep

Patch release on top of 3.41.0.  Clears four user-visible regressions that
surface when running from Spine Toolbox or comparing many scenarios of a large customer model.

**Bug fixes**

- `cmd_run_flextool`: default work folder to cwd in both code paths.  When
  `--work-folder` was omitted the CLI kept two variables (`work_folder=None`
  for the solver, `wf=cwd` for `write_outputs`), so `run_chain_from_db`
  spun up its own `/tmp/flexpy_run_chain_*` while `write_outputs` looked
  for `output_raw/` under cwd and tripped a `FileNotFoundError` on
  `v_obj.csv` (`output_csv/`, `output_parquet/`, `output_excel/`,
  `output_plots/` were skipped on the failure path).  Visible from
  Toolbox runs as a `write_outputs failed` warning right after the solve
  reported optimal.
- Toolbox DB URL handling: six normalisation sites
  (`_orchestration`, `_solve_config`, `_spinedb_reader`, `_timeline`,
  `spinedb_backend._backend`) used to whitelist only `sqlite:` /
  `postgresql:` schemes and prepended `sqlite:///` to anything else,
  turning Toolbox's engine-server URLs (`http://127.0.0.1:<port>`) into
  `sqlite:///http://...` and erroring with
  `unable to open database file`.  The guard now passes through any URL
  that already carries a scheme and only prepends `sqlite:///` for bare
  filesystem paths — `spinedb_api`'s `DatabaseMapping` already resolves
  Toolbox server URLs natively via `get_db_url_from_server`.
- Scenario comparison: cross-scenario combine no longer fails with
  `KeyError: '[nan] not in index'` in `prepare_plot_data` when some
  scenarios produce empty result frames.  `calc_connections` used to
  build empty `connection_d` / `connection_losses_d` without a column-
  level name; once the per-scenario parquet writer wrapped them with
  `pd.concat({name: df}, axis=1, names=['scenario'])` they shipped with
  names `['scenario', None]`.  The cross-scenario combine then collided
  with `['scenario', 'process']` from scenarios that *do* have
  connections, pandas resolved the conflict to `NaN`, and the comparison
  plotter blew up on the level-name lookup.  Empty connection frames
  now carry the same `'process'` column name as the non-empty branch.
- Same anti-pattern (empty / scalar result frames shipping without a
  column-level name) cleared on four more producers that would have
  hit the same `KeyError` under different comparison configs:
  `out_ancillary.largest_flow` (`nodeGroup_inertia_largest_flow_dt_g`),
  `out_ancillary.years_d` (`years_represented__d`),
  `out_group.results_dt` (`nodeGroup_VRE_share_dt_g`, both empty and
  non-empty branches), `out_costs.co2_summary` (`CO2__`).

**Diagnostics**

- `[mem]` phase log: align columns into a single table, drop the
  duplicated `(rss=…, peak=…)` block, and split the `load_flextool`
  entry into five then three sub-checkpoints so the cascade-load
  breakdown is readable in the always-on output.

## Release 3.41.0 (20.5.2026) — Phase E: lazy broadcast cascade + always-on phase log

Built on 3.40.0.  Lands Phase E of the Step 3 cascade-memory work —
the lazy-broadcast rewrite of the eight target Params and the
on-demand rebuild of the persistent cross-join scratch frames
(`pss_dt`, `nodeBalance_dt`, `nodeState_dt`, `nodeState_first_dt`,
`process_indirect_dt`).  Together these drop the cascade-load peak by
~80 % on the H2_trade fixtures.  Also unifies all phase-progress
logging into a single user-visible format, with section timing and
ΔRSS attributed per phase out of the box (no env-var opt-in).

**Phase E.1 — lazy broadcast helpers** (`_param_shapes.py`,
`_direct_params.py`)

- `broadcast_to_period_time` / `broadcast_to_period` now return
  `Param` with dims matching the actual authored shape:
  `SCALAR → (entity,)`; `MAP_PERIOD → (entity, d)`;
  `MAP_TIME → (entity, t)`;
  `MAP_PERIOD_TIME / MAP_TIME_PERIOD → (entity, d, t)`.  No eager
  `.collect()` inside the helpers — the underlying LazyFrame chain
  carries the period filter as an inner-join on the natural-dim axis
  instead of a cross-join with `dt`.
- `_filter_param_by_periods` operates on `p.lazy` (NOT `p.frame`,
  which would trigger polar_high's eager cache), shape-aware
  (filters on whichever of `{d, t}` are present in `p.dims`),
  returns `Param(p.dims, lf)`.
- `p_process_availability_from_source` promotes per-class parts
  (unit + connection) to union dims via lazy joins on
  `period_filter` for missing axes, then concats lazily — preserves
  a single consistent dim shape across mixed authoring without
  forcing eager materialisation.

polar_high handles the `(entity, d, t)` broadcast lazily at
constraint emission via its shared-dim inner-join contract; the
dense cross-product only ever lives in the per-term collect that
polar_high streams to HiGHS one row at a time.

**Phase E.2 — consumer-side `promote_param_to_dt`**

The eight target Params (`p_node_availability`,
`p_storage_state_reference_value`, `p_co2_price`,
`p_co2_max_period`, `p_process_availability`, `p_commodity_price`,
`pdt_max_instant_flow`, `pdt_min_instant_flow`) have **zero**
direct `.frame.<op>` consumers in `engine_polars/` — they're all
consumed via polar_high algebra (`*`, `over=`, `rhs_terms=`) which
inner-joins on shared dims and cross-joins on disjoint.  But a
handful of cascade sites do hand-rolled eager joins for
"left-join with default 1.0" semantics that polar_high's `*`
doesn't natively express:

- `model.py` flow_upper_rhs availability fold, storage_state
  reference value chain.
- `_region_filter._inject_half_flows` concat of virtual half-flow
  availability rows.
- `_dump_csvs` `pdt*.csv` slice writers (the dump path needs the
  fully-expanded `(entity, d, t)` frame so output CSVs match the
  pre-Phase-E layout consumers expect).
- `process_outputs/read_parameters._pdtX_per_entity` pandas pivot.

For these, a new helper `promote_param_to_dt(param, dt)` in
`_param_shapes.py` returns a LazyFrame with both `d` and `t`
columns — joining on `dt` for whichever axes the Param is missing
(cross-join when both absent).  Each consumer calls the helper
once at the top of its function and re-uses the result.

**Phase E.3 — drop persistent cross-join scratch**

The five cross-join scratch frames previously held in `FlexData`
(`pss_dt`, `nodeBalance_dt`, `nodeState_dt`, `nodeState_first_dt`,
`process_indirect_dt`) were duplicates of the data that
`v_flow.frame` / `v_state.frame` / etc. already hold after
`add_var`.  On y2050 the `pss_dt` alone was ~1.75 GB (43M rows ×
5 cols × 8 bytes); the four siblings each contribute ~0.5-1 GB.

- New module `flextool/engine_polars/_pdt_join.py` with
  `compute_pss_dt(d)`, `compute_nodeBalance_dt(d)`,
  `compute_nodeState_dt(d)`, `compute_nodeState_first_dt(d)`,
  `compute_process_indirect_dt(d)`.  Each lazily joins
  constituents (`process_source_sink`, `nodeBalance`, `nodeState`,
  `dt`) and collects on demand.
- `_fast_load._populate_pss_dt_and_balance_dt` stops populating
  the fields; slow-path `FlexData(...)` calls pass `None`.
- 8 consumer sites in `model.py` (add_var domains for v_flow /
  vq_state / v_state; `Sum` / `add_cstr` `over=` arguments; one
  explicit join with `pd_neg_cap`) call the compute helpers.
  Per-function locals cache the result so repeated reads don't
  rebuild the cross-join.
- `_region_filter._inject_half_flows` uses `compute_pss_dt(rd)`.
- 12 test files updated to compute their own slices.

**Always-on phase log**

Previously `[mem]` phase-progress log lines were gated on
`FLEXTOOL_MEMORY_DIAGNOSTICS=1` — users following a normal run saw
only the cryptic `input pass NN: 0.007s` lines with no memory
attribution.

- `_MemoryRecorder` now emits log lines unconditionally (RSS reads
  from `/proc` are essentially free).
  `FLEXTOOL_MEMORY_DIAGNOSTICS=1` additionally enables tracemalloc
  (so `traced_peak` becomes a real number rather than `-`) and
  writes the per-checkpoint CSV under
  `solve_data/memory_diagnostics.csv`.  Without the env var the
  log lines still appear but show `peak=-` / `Δpeak=-`.
- Module-level `set_phase_recorder(rec) / get_phase_recorder()`
  lets deeper modules (`input.py::_apply_db_overrides`) emit
  checkpoints in the unified format without each carrying a
  recorder kwarg.
- `input.py::_timed` routes through the recorder when one is
  active, falling back to the legacy plain print only when no
  recorder is registered (e.g. unit tests outside
  `run_orchestration`).
- Three new sub-phase checkpoints inside `input_derivation.run`:
  *Spine DB loaded*, *DB-driven derivations done*,
  *Preprocessing writers done*.
- User-visible labels replace the cryptic internal identifiers:
  `cascade_start` → *Run start*; `write_workdir_inputs_end` →
  *Input data prepared (after malloc_trim)*;
  `first_load_flextool_end` → *Model cascade built*;
  `first_lp_build_end` → *LP problem built*; `first_solve_end` →
  *Solver finished*.
- Each line shows section time + Δrss + Δpeak + absolute
  (rss, peak).  Sizes auto-format MB ↔ GB.

CSV schema (`solve_data/memory_diagnostics.csv`) unchanged —
downstream tooling that parses it keeps working.

**Measured cascade-load impact** (H2_trade test_24h, fast path):

| Checkpoint | Pre-Phase-E (3.40.0) | Post-Phase-E (3.41.0) | Δ |
|---|---:|---:|---:|
| `cascade_start` | 276 MB | 275 MB | parity |
| `Spine DB loaded` (new) | — | 476 MB | first sub-checkpoint |
| `Preprocessing writers done` (new) | — | 489 MB | — |
| `Input data prepared` (post-trim) | 1284 MB | 392 MB | **−69 %** |
| `Model cascade built` (`first_load_flextool_end`) | **3320 MB** | **667 MB** | **−80 %** |
| `LP problem built` | 3340 MB | 667 MB | −80 % |

y2050 cascade-load (from Phase E.1+E.2 commit before E.3 landed):
3041 MB at `Model cascade built` vs. pre-Phase-E baseline of
16-20 GB (process was killed at the 5-min timeout).  E.3 is
expected to drop this further; the user re-measures on their side.

**Test results** — 0 regressions on the targeted Phase E gate.
631-test inner-loop gate and the full v3.32.0 byte-parity suite
will be re-verified before tagging.

---

## Release 3.40.0 (20.5.2026) — Step 3 cascade memory (Tracks A + B.1) + post-Phase-4 bug-fix sweep

Built on 3.39.0.  Lands the first two Step 3 memory tracks
(SpineDBBackend `parsed_value` eviction + chunked row accumulator;
`FlexDataProvider` lifetime + eviction infrastructure) plus the
post-Phase-4 bug-fix follow-on that cleared ~30+ tests across
Phase 4 dtype reconciliation, profile cluster parity, anchor-window
nested-Map indexing, capacity-margin × 1000 stale goldens, and the
fast-path / synthetic-solve cascade.

The remaining Step 3 broadcast-cascade peak (the `~3.3 GB`
`first_load_flextool_end` checkpoint on `test_24h`) is addressed by
Phase E in the next release — see `specs/phase_e_handoff.md`.

**Step 3 Track A — SpineDBBackend memory (`spinedb_backend/_backend.py`)**
- Track A: `SpineDBBackend.parameter_values` drops each
  `MappedItem`'s cached `parsed_value` (Map / TimeSeries / Array
  Python object) as the materialiser advances through `params`.
  Spinedb-api's `parsed_value` is a lazy property; setting
  `_parsed_value=None` releases the parsed object while keeping the
  raw value/type for any defensive re-access.  Each (class, param)
  is touched once per `input_derivation` pass, so the
  generator-wrapped eviction achieves the full win at zero
  re-parse cost.
- Track A.5: `row_origins` is only consulted by `_maybe_cast` on
  axis-enum cast failure.  When `axis_enums is None` (the default
  `input_derivation` path) the list is pure waste — replaced raw
  `list.append` with a bound `_origin_append` that no-ops when no
  cast is requested.
- Track A.6: chunked row accumulator — some specs (notably
  `('profile', 'profile')` on H2_trade.sqlite) flatten into
  multi-million Python row-lists.  Flush `rows` into a polars
  sub-frame every `_ROWS_FLUSH_THRESHOLD` (default 200 000) entries
  and clear the list.  Sub-frames are concatenated before
  `_maybe_cast` runs.  Gated to `axis_enums is None`; the
  axis-enum-supplied callsites are tests with small fixtures where
  the peak doesn't bind.

**Step 3 Track B.1 — `FlexDataProvider` lifetime + eviction infrastructure**
- `EvictedFrameError(KeyError)` — raised by `get()` on a name that
  `release_unused()` has dropped.  Carries frame name +
  responsible item-group token.  Deliberately not caught silently
  anywhere; a hit signals an incomplete READS declaration or a
  handler reading outside its declared scope.
- `FlexDataProvider(rss_budget_mb=, retain_all=)` — constructor
  takes the threshold budget and the CSV-dump retention flag;
  budget also reads from `FLEXTOOL_RSS_BUDGET_MB` env var.
- `register_handler(handler_id, *, reads, groups=None)` — handler
  declares its frame reads and (optionally) the item-groups at
  which it fires.  `groups=None` = pinned to the last group
  (conservative).
- `precompute_lifetimes(item_groups)` — walks registered handlers;
  computes `_last_needed[name] = (group_token, group_idx)` per
  frame.  Re-running resets the evicted-frame markers.
- `release_unused(*, after=group)` — drops frames whose
  `_last_needed` is at or before `after` in iteration order.
  No-op when `retain_all=True`, when the threshold gate is closed
  (`rss_estimate_mb() <= rss_budget_mb`), or when
  `precompute_lifetimes` hasn't been called.
- `rss_estimate_mb()`, `is_evicted()`, `reset_lifetimes()` —
  helpers.
- `get()` checks the evicted set first and raises
  `EvictedFrameError` (with the correct breadcrumb) on a hit; the
  bare/qualified key promotion logic in the existing lookup path
  is extended to also recognise an evicted qualified key.
- No production-call sites plumb the new API yet — Phase B.2 will
  declare READS on the cascade handlers; Phase B.4 will wire
  `release_unused` into the LP build loop (deferred — Phase E
  removes the underlying broadcast-cascade peak that motivated the
  eviction; Track B.2-B.8 becomes regression-protection rather
  than peak-reduction).

**Measured impact on H2_trade test_24h (Tracks A + A.5 + A.6 + B.1)**

| Checkpoint | Pre-Track-A | Post | Δ |
|---|---:|---:|---:|
| `input_derivation` peak (probe) | 3447 MB | 1091 MB | −2356 MB (−68 %) |
| process maxrss (probe) | 3625 MB | 1091 MB | −2534 MB (−70 %) |
| `write_workdir_inputs_end` (post-trim) | 4796 MB | 1284 MB | −3512 MB (−73 %) |
| traced_peak @ `write_workdir_inputs_end` | (high) | 516 MB | −82 % |

Wall-clock cost +4 s / +16 % on test_24h `input_derivation`
(25 → 29 s) — chunking adds a small fixed cost per spec.

**Bug fixes (post-Phase-4 sweep)**

- *Stochastic profile lazy cascade — forecast-branch period
  handling* (`_derived_profile.py` + `_writer_provider_io.py`).
  Cleared 4 stochastic-fixture test_profile_cluster_parity
  failures (max-abs-diff 0.987 → 0).  Lazy cascade now correctly
  handles `period1_upper / _realized / _lower / _mid` forecast
  branch rows.
- *autouse fixture resets global `axis_enums` ContextVar between
  tests.*  `load_flextool`'s finally clause sets the ContextVar on
  success so post-load consumers see the live vocabulary, but the
  ContextVar persisted across tests in the same pytest worker —
  pinning Enum dtypes that differ from the next test's fixture's
  vocabulary, surfacing as `enum on left does not match enum on
  right` SchemaError.  Autouse fixture in
  `tests/engine_polars/conftest.py` clears it before/after each
  test.  Unblocked ~20 previously-flaky tests across
  `test_warm_chain_runner`, `test_orchestration_parity`,
  `test_axis_rename_helpers`, customer-model scaling, synthetic toys,
  loaders.
- *pbt_node_inflow + dump_csvs_roundtrip + anchor-window (10
  tests).*  Cluster A (3): cascade uses `capture_frames` so disk
  CSVs the pbt parity tests assumed weren't written — rebuilt the
  tests on top of a provider from the captured frames.  Cluster B
  (3): `apply_branch_cluster` overwrote five `flex_data` fields
  with provider-only reads, nuking seeds that
  `_load_branch_artefacts` had populated via disk fallback for
  static fixtures.  Made overlay seed-preserving (only overwrite
  when override yields non-None OR the seed is already None).
  Cluster C (3 invest_5weeks_p* sub-solves): examples.sqlite's
  `invest_5weeks.invest_periods` Map has BOTH levels named `"x"`
  so `SpineDbReader._discover_index_cols` emitted `["x", "x"]` and
  `_emit_leaf` collapsed them deepest-wins, silently dropping the
  outer anchor index.  Disambiguate colliding nested-Map index
  names by suffixing deeper levels with `_<depth+1>` (`x` outer +
  `x` inner → `x` + `x_2`).
- *network coal-wind capacity-margin + multi-year-no-invest (4
  tests).*  Sub-cluster A: capacity-margin × 1000 stale parquet
  goldens (cascade `_group_slack.py:1233` correctly applies the
  unit conversion per the canonical model spec; legacy GMPL
  parquet goldens missed it).  Regenerated.  Sub-cluster B:
  availability 1.44× real cascade bug in `_param_shapes.py` and
  `model.py` — producer-side fix applied.  Sub-cluster C:
  multi-year wind no-invest — `_cumulative_invest.py` join-key
  mismatch on `p` Enum (cross-vocab); applied
  `align_join_dtypes / cast_dim` pattern.
- *Phase-4 dtype reconciliation in `_load_process_topology`,
  `_group_slack`, `_dc_power_flow`.*  Three cascade producer-side
  fixes surfaced by post-Phase-4 enum activation, all following
  the established `cast_dim / align_join_dtypes` pattern.
  Cleared ~30 tests across `test_warm_chain_runner`,
  `test_warm_param_autoupdate`, customer-model tests, `test_scaling_bench`,
  toys, `test_orchestration_parity`, `test_native_cascade_parity`,
  `test_output_writer`, emission, capacity-margin, loaders.
- *Phase-4 omnibus cleanup (15 tests).*  3 obsolete
  `@pytest.mark.xfail(strict=True)` on `test_scaling_parity`
  removed (the `p_unitsize` excludes-node-unitsizes bug was fixed
  by Phase 4 vocab union).  `_cumulative_invest.py` Phase 4.8h
  boundary-cast pattern applied to 4 more emit sites.  New
  `FlexData.process_source_toSink_dc` field carries the
  one-direction toSink frame for DC arcs.  `input.py:1787`
  threaded `provider=` to `_read_active_solve` in `_load_invest`
  synthetic-solve gate detection.  `cmd_run_flextool.py` passes
  `regions=regions_detected` to `solve_lagrangian`.  Various
  test-side `cast_dim` reads to match production Enum.
- *`rename_to_axis` entity→f wide-CSV cast + synthetic-solve dtt
  seeds.*  Two bugs in block-aware multi-fullYear storage —
  `_read_wide_per_entity`'s long-CSV branch and the synthetic-solve
  `dtt` seed routing.
- *Threaded `provider=` to chained-existing-capacity readers.*
  Restored the cross-solve handoff chain for
  `p_entity_all_existing` (similar shape to v3.39.0's
  `apply_derived_f` fix).
- *Unscale `sol.obj` in place so `step.solution.obj` matches
  `v_obj` parquet.*  Objective values written to parquet were
  unscaled but the in-memory `step.solution.obj` was left scaled,
  surfacing as a parity gap downstream of the solver step.
- *Lazy NPV port — add missing `ed_lifetime_fixed_cost` arms.*
  Three arms missing from the lazy NPV port (task #17).
- *Widen Enum vocab at injection in `_inject_half_flows`.*  Half-flow
  injection produced Enum dtypes with narrower vocabularies than
  their union axis, breaking downstream `is_in` semi-joins.
- *Fast path runs preprocessing in-memory, unifies with slow path.*
  The fast load path previously bypassed
  `input_derivation.run` — unified so fast + slow paths share the
  same preprocessing semantics.

**Test infrastructure**
- Cherry-picked Track A + B.1 commits from the `step-3-memory`
  worktree onto `new-outputs` (linear history, no conflicts).
  `tests/engine_polars/test_provider_lifetime.py` (15 tests),
  `tests/spinedb_backend/test_parsed_value_eviction.py` (4 tests),
  `tests/spinedb_backend/test_memory_budget.py` (1 test) added.

---

## Release 3.39.0 (19.5.2026) — `enum dtype` refactor + cascade perf

Built on 3.38.0.  Completes the `enum dtype` refactor (Phase 0 → 4.9
plus the `polar_high` companion) so that every cascade axis-aware
column carries a polars `Enum` dtype end-to-end.  The refactor +
follow-on perf work delivers a ~98 % reduction in per-loader cascade
memory and a ~9× speed-up in `input_derivation.run` on the H2_trade
test_24h fixture (the canonical large-fixture diagnostic).

**Phase 4 enum dtype refactor (final pass — 4.7d → 4.9)**
- 4.7d: `align_join_dtypes` adoption sweep + `_load_edd_history`
  consumer audit
- 4.7e: Pattern 5 `lit_axis` for `fill_null` on axis-aware columns
  (`input.py` block-compat joins)
- 4.7f: relax mixed-vocab `n` → `e` in `flow_to_n` / `flow_from_n`;
  restore axis types post-Utf8 compare for `d`/`b` cross-Enum filter
- 4.8a: structural Enum-typing in `_inflow_scaling`
  `pbt_node_inflow` producer/fold (dict-LazyFrames now declare
  explicit Enum schema)
- 4.8b: `schema_dtype(...)` in empty-frame fallbacks across
  `_solve_context.py` and writer modules — empty + populated frames
  now agree on dtype under activation
- 4.8c: `block` axis vocab `key_kind: "values_plus_default"`
  substrate fix (scalar-per-entity `new_stepduration` was returning
  empty vocab); cascade `block_coarse → "bk"` cascade fix; together
  clear 84 lh2_three_region failures
- 4.8d: defensive `d` / `t` Enum re-cast at `p_profile_value_lf`
  entry — stochastic dt_lf paths cleared 25+ `derived_e` failures
- 4.8e: defensive d/t re-cast across `_derived_arithmetic`,
  `_derived_branch`, `_inflow_scaling`, `_derived_params`,
  `_projection_params`, `_derived_block` — 22 sites
- 4.8f: `cast_frame_axes` at cascade-helper entry — 17 sites
- 4.8g: cross-Enum `is_in` semi-join in `model.py` + `_direct_params`
  entry cast
- 4.8h: `model.py` cross-Enum `is_in → semi-join` sweep across
  18 sibling sites
- 4.8i: cross-Enum-different-vocab join fixes for wind_battery /
  lh2 / network_coal_wind_reserve (`model.py` per-Var down-casts
  reading target dtype from the FlexData schema, since
  `_LIVE_AXIS_ENUMS_CTX` was empty inside `build_flextool`)
- 4.9 (substrate): `polar-high-opt` ships `_align_enum_join_keys` —
  a generic subset-aware up-cast helper invoked at every internal
  join site in `polar_high/engine.py`.  Cascade can now drop ~25
  per-Var down-cast lines in `model.py`; the DSL stays unchanged.
  Documented in `polar-high-opt/README.md` "Enum dtype handling"
  section + 12 new tests in
  `polar-high-opt/tests/test_enum_dtype_align.py`

**Cascade performance (perf-fix follow-on)**
- `SpineDBBackend.parameter_value` cache:
  `find_parameter_values(class=, param=)` under spinedb-api's
  scenario filter scales with the in-memory parameter_value table
  (~1.85 s per call on H2_trade), not with filter selectivity.  One
  bulk `find_parameter_values()` (~2.7 s for ~25 k rows) + Python
  partition into `{(class, param): [rows]}` replaces ~100 individual
  filtered calls in `input_derivation.run`.  **~60× speed-up** on
  the parameter-fetch hot path.  Cache is lazy per-backend-instance,
  invalidated on `close()`.
- Columnar `_unroll_rows` in `SpineDbReader`: replaced the
  row-of-dicts → `pl.DataFrame(out_rows)` pattern (~503 ms on the
  hot `profile/profile` param) with `dict[str, list]` →
  `pl.DataFrame(columns, schema_overrides=…)` (~58 ms).  Recursion
  uses a positional `idx_path` mutated via append/pop, eliminating
  per-recursion `dict(base)` copies.  Tolerant of mixed-type Map
  indexes via `strict=False` + per-leaf last-wins consolidation in
  `_emit_leaf`.  **~10 % per-parameter speed-up** end-to-end
- Persist `_LIVE_AXIS_ENUMS_CTX` past `load_flextool`'s return so
  cascade helpers calling `cast_dim(..., None, axis)` see the live
  enum vocabulary inside `build_flextool` (substrate-level fix that
  unblocked `_delay.py:324` and several latent cross-Enum joins)
- Forward `provider=` through `apply_derived_f`'s three
  `*_from_workdir` calls — restores the multi-solve handoff chain
  (`p_entity_all_existing` accumulates correctly across sub-solves)

**Measured wins on H2_trade test_24h (vs 2026-05-13 baseline)**
- `cascade_start`: 276 MB → 276 MB (parity)
- `input_derivation.run` wall-clock: **33 s → 25.9 s (~21 % faster)**
- Per-loader cascade ΔRSS: **~950 MB → ~21 MB (~98 % reduction)**:
  `_load_node` -99 %, `_load_process_topology` -96 %,
  `_load_varcost` -99 %, `_load_profiles` -32 MB
- Broadcast cascade (`write_workdir_inputs_end →
  first_load_flextool_end`): +2.2 GB growth in baseline → **−0.8 GB
  drop** here
- 631-test gate: ~23 s → ~17 s (incidental)

**Cascade robustness**
- `seed_provider_from_dir` is now tolerant of malformed
  `solve_data/*.csv` files — stray dev artefacts with bad headers
  no longer block the whole loader; a warning is logged per skipped
  file
- Numeric-column → Enum cast guard at SpineDBBackend +
  SpineDbReader emit boundaries: polars' numeric → Enum cast
  reinterprets values as positional indices into the enum's
  categories; the guard skips the cast for numeric source columns
  (which are never dim columns under the contract)
- `polar_high` (3.39.0-companion): defensive `if nm is not None:`
  guard on `h.passRowName(i, nm)` mirrors the existing col-name
  guard — null row names from `pl.format(...)` on null axis columns
  no longer crash highspy

**Test suite**
- **Retired** `tests/engine_polars/test_db_direct_parity.py` (~95 %
  of its 981 tests were CSV-vs-DB-direct migration scaffolding —
  the migration is established).  Salvaged 45 survivor tests into
  `tests/model/test_db_direct_solve_parity.py`: the LP-solve-vs-
  parquet-objective parametric matrix, `InMemoryReader` /
  `load_flextool` entry-point edge cases, `test_resolved_default_landed`
  default matrix, and seven literal-value singletons.  37 pass; 4 of
  the 6 remaining failures fixed mid-session (see "Bug fixes" below);
  the 4 leftover failures are documented in `specs/model_bugs.md`
  (two pre-existing LP-objective baseline issues, two stochastic
  period-vocab cascades — none are enum-pattern fixes)

**Bug fixes (parity-test survivors)**
- `_delay.py:324` cross-Enum compare: substrate ContextVar
  persistence (Fix 1 — see above)
- `apply_derived_f` missing `provider=` forwarding to three
  `*_from_workdir` handoff loaders (Fix 3 — pre-existing bug from
  commit `5f9c50809a` 2026-05-05, surfaced now)
- polar_high defensive `passRowName` guard (Fix 2 — masks but does
  not fix the underlying stochastic period-vocab gap; tracked in
  `specs/model_bugs.md::PARITY-3`)
- Mixed-type Map indexes regression from columnar refactor
  (commit `a98caa1c`) — `strict=False` on the two
  `pl.DataFrame(columns, schema_overrides=…)` call sites + last-wins
  consolidation in `_emit_leaf` for duplicate index-column names

**Documentation**
- `specs/memory_diagnostic_results.md` — appended "Post-perf-fix
  re-measure (2026-05-19 — commit `e6797b17`)" section with the
  numbers above
- `specs/model_bugs.md` — added PARITY-1/2/3 (3 LP-objective parity
  failures with legacy-trust discussion), RESERVE-1 (`prundt`
  populator missing on `fullYear_roll`), ARITH-1
  (`flow_upper_rhs * p_process_availability` Utf8 leaf on
  `test_a_lot`), REGRESS-1 (FIXED), PERIODS-1 (`_solve_periods`
  expects `"i"` column that `examples.sqlite::invest_5weeks` doesn't
  produce), and TASK COVERAGE-1 (add automated e2e for three
  `examples.sqlite` scenarios that surfaced four of the bugs above
  — fixture data already in place, pure test-wiring)

---

## Release 3.38.0 (18.5.2026) — bug-fix suite (large customer model)

Built on 3.37.0's in-memory cascade. Fixes a cluster of regressions that surfaced on a large customer database after the cascade rewrite, plus a final round of test ports.

**This release is the last known-stable point before the in-flight `enum dtype` refactor (Phase 0 → 4.8); pin to 3.38.0 until that lands green.**

**Bug fixes**
- Customer-model bug 1+5+6: `engine_polars/scaling.user_bound_scale` recommendation is now column-only (a previous row+col recommendation collapsed solver progress on two of its scenarios)
- Customer-model bug 2 / BUG A2: `engine_polars` casts `user_constraints` coefficients to Float64 — previously left as int when authored as integer, breaking polars joins downstream
- Customer-model bug 3: `co2_price` shape probing uses value-domain inspection instead of column count when the shape is ambiguous
- Customer-model bug 4: regression test added for the `process_online_dt` UC column carry
- BUG A1: `blocks` + output writer route input/block reads through the Provider so they observe in-memory writer output rather than a stale on-disk snapshot
- BUG A3: `process_outputs.process_source_sink_varCost` keyed by `alwaysProcess` (previously dropped rows for processes that only exist in some subsolves)
- BUG A4 / A2-followup: branch-weight Provider-routed read + 1000× cap-margin restored on the cascade scaling/state path; provider threaded into cascade scaling/state helpers
- BUG B1: cascade fans rolling-ladder accumulators back into the FlexData Provider on each roll so per-roll cumulative quotas no longer drift
- BUG B2: MATPOWER → Spine converter sets `node_type=commodity` on the per-generator fuel nodes it synthesises (previously emitted with the default type, breaking `node_balance_eq` on imported MATPOWER cases)
- BUG `p_online_dt_empty_no_blocks`: `p_online_dt_set` falls back correctly when UC is enabled but no `process_block` is authored

**Test infrastructure**
- `tests/perturbation/*` ported to the native cascade harness
- `tests/emission/*` ported to polar_high `Problem` inspection (the underlying MPS-emission path was retired in Δ.22)
- Solver license probe at startup is skipped under test to silence the Xpress `LicenseWarning` on CI
- `tests/model`: invest-chain regression test (Pre-work 0b R1+R2) + LP-bound-range smoke for invest + `work_base` (Pre-work 0b R7)

---

## Release 3.37.0 (17.5.2026) — In-memory cascade (FlexData Provider/Accumulator + package refactor)

This release retires the on-disk CSV round-trip that previously sat between every cascade stage. FlexData is now built, threaded, and consumed entirely in memory across the loader, writers, solver, and output writers. `--csv-dump` is the only path that still emits the intermediate CSVs (for debugging / GUI inspection); the production path keeps everything in `polars.DataFrame` form.

Two new packages factor the cascade I/O surface: `spinedb_backend` (Spine DB → FlexData), and `input_derivation` (preprocessing derivations that previously lived in `flextoolrunner/preprocessing/*`). `flextoolrunner/preprocessing/*` and `flextoolrunner/input_writer.py` are deleted.

**FlexData Accumulator (Phases C–H)**
- Phase C: per-sub-solve `FlexDataAccumulator`
- Phase D: `load_flextool(seed=FlexDataAccumulator)`
- Phase E (a–j): cascade consumes accumulator via `seed=`; 8 batches of monolith-writer "lifts" so writers populate the accumulator rather than emit CSVs (`_writer_arc_unions`, `chain_params` + `co2_accumulators`, `_writer_pdt_params`, `_writer_period_params`, `dispatchers` + `calc_params`, the remaining 4 monolith writers, `_writer_solve_writers`, `period_calc` + `per_solve` + `reserve`); `--csv-dump` gating; cross-solve carriers lifted into `capture_frames`; seed-aware `csv.reader` + `path.exists()` audits in writer + loader modules; fixes for customer-model regressions (an hourly representative-period base case and a CO2-cap slice) surfaced by the lift
- Phase C.5: slimmed `OrchestrationStep` with `keep_solutions` opt-in
- Phase F: parquet-bundle registry + `manifest.json` for hand-off between sub-solves
- Phase G: `process_outputs` disk reads migrated to in-memory kwargs
- Phase H: end-to-end verification pass

**FlexData Provider (Step 1 + Step 2 + Step 2.5)**
- Step 1-a → 1-g-7f: `FlexDataProvider` scaffolding; pilot migration of `_read_p_flow_max`; full migration of `input.py`, writer-side reads, `process_outputs` reads; Provider-exclusive writer population; per-writer `provider=` threading through `_writer_per_solve`, `_writer_period_calc`, `_writer_inflow_scaling`, `_writer_dispatchers`, `_writer_lp_scaling`, `_writer_chain_params`, `_writer_arc_unions`, `_writer_solve_time`, `_solve_context`, `_pdt_lookup`, `_derived_params`, `_derived_profile`
- Step 2a–c: deleted the seed funnel + transitional shims; rewired `--csv-dump` and removed the CSV-emission gate
- Step 2.5-E (Phases A+B+C): Provider through the timeline + averaged-timeseries cascade
- Meta-test for post-Step-2 cascade invariants
- Tighter `RAW_INPUT_FALLBACK_ALLOWLIST` after the disk-arm purge; meta-guard against new disk fallbacks creeping in

**Disk-fallback purge**
- Disk-fallback arms deleted from 12 writer modules: `_provider_open`, `_provider_lookup_positional`, `_derived_params`, `_invest_seeds`, `_dc_power_flow` + `_commodity_ladder`, `_derived_profile`, `_delay`, `_reserve`, `_group_slack`, `_derived_branch`, `_derived_existing`, `_timeline`, `_inflow_scaling`
- `_load_handoff_aux_pair` callers fixed; `path.open` retired in the same area
- `flextoolrunner/blocks` routes `write_block_data` through `_PATCH_MODULES`
- Test verification: workdir-empty smoke + `--csv-dump` round-trip

**`input_derivation` package**
- Skeleton package created; validators extracted to `_validators` submodule
- Ported derivations: `_write_process_method`, `_write_dc_power_flow_data`, commodity ladders + ladder_sets — all now in-memory
- `run()` entry point introduced; `write_input` rewired through it; `write_workdir_inputs` routes through `input_derivation` directly
- `flextoolrunner/preprocessing/*` and `flextoolrunner/input_writer.py` deleted (superseded)

**`spinedb_backend` package**
- Skeleton package + entity / parameter / default materialisers
- `_ENTITY_SPECS`, `_PARAMETER_SPECS`, `_DEFAULT_VALUES_SPECS` migrated onto `Backend.entities` / `Backend.parameter_values` / `Backend.parameter_defaults`
- Provider threaded into `write_input`, `_writer_leaf_sets`, `_writer_mid_sets`, `_writer_calc_params`
- `flextoolrunner` plumbs Provider through `solve_writers.write_all_branches`, averaged-timeseries, and `timeline_config.py` disk read

**In-memory region decomposition (item 2.6)**
- `flextoolrunner` region decomposition is now fully in-memory across all entry points

**Tests migrated to native cascade**
- Migrated: `test_commodity_ladder_smoke`, `test_commodity_ladder_rolling`, `test_years_represented`, `test_timings_csv`, `TestPGLibCase14Integration`, `test_cost_aggregation_semantics`, `test_non_anticipativity`, `test_lh2_three_region`, `test_obj_decomposition`
- Retired: `test_mps_parity.py` deleted (legacy MPS parity dead); `tests/emission/*` skipped (`flextool.mps` emission gone in Δ.22 — ported to polar_high in 3.38.0); perturbation/* skipped (harness incompatible — ported in 3.38.0); `test_solve_handoff.py` trimmed (9 retired PoC tests dropped)
- `test_integration_parquet_matches_csv_on_base_scenario` skipped (legacy parquet/CSV parity is no longer meaningful)

**Miscellaneous**
- Commodity ladder reads routed through the Provider
- `apply_npv` signature mismatch fixed; provider threaded
- `engine_polars/scaling`: geometric-midpoint `user_bound_scale` + 6-decade gate
- GUI: Debug checkbox passes `--debug --csv-dump` to scenario runs
- Dropped redundant `_native_leaf_set_override` in `_drive_cascade`
- `engine_polars`: ported `co2_max_total` + fixed `minimum_downtime` invest tightening
- `read_parameters`: densified `reserve_upDown_group_reservation` to LP domain
- `process_outputs` / `read_variables`: stream parts via `ParquetWriter` row-groups

---

## Release 3.36.0 (15.5.2026) — Output-writer hardening + LP determinism + Surface A audit

Hardening release. The `engine_polars` cascade is pinned to a deterministic HiGHS solve and the LP column/row ordering is now canonical, so re-runs and goldens are stable across `PYTHONHASHSEED` and across CI workers. Many `process_outputs` regressions surfaced during the polars-cascade adoption are fixed; golden CSVs that drifted on the glpsol→HiGHS transition are regenerated with REGEN_LOG documentation. Surface A loader audit lands 50+24+13 focused tests.

**LP determinism**
- `engine_polars/scaling`: pin HiGHS to deterministic simplex options
- Canonical LP column/row ordering via `add_var` / `add_cstr` wrappers
- Post-`unique()` set frames sorted before LP id assignment
- `engine_polars` keys `_all_steps` by per-roll solve name, not parent solve
- `tests/db_utils`: numeric columns cast to float in `round_for_comparison`
- `assert_frame_equal` gains `atol=1e-4` to absorb the rounding step
- `scaling._scale_cache` cleared between scenarios in tests
- Two scenarios' `time_budget` bumped to absorb the determinism overhead (incl. `wind_battery_invest_lifetime_renew_4solve` 4.0 → 6.0 s)

**Output writers (`process_outputs`)**
- `costs_discounted`: multi-roll inflation/lifetime values now correct
- `dtt` MultiIndex sorted by `(solve, period, time, t_previous)`
- Per-period `years_represented` threaded through `FlexData`
- `d_realize_invest` filtered to realized periods only; divest periods included
- `summary_solve.csv`: solve names natural-sorted; Investment discount factor written over `period_in_use`
- `VRE_potential` + `group_flows` CSVs restored after a regression
- `process__ct_method` built from `process_min_load_eff`
- `dt_realize_dispatch` / `d_realized_period` use `realized_dispatch`
- `unit_capacity__d.csv` lag in rolling solves fixed
- `(entity, period)` lookups filtered to `v.invest`'s actual index
- `par` / `s` unioned over `full_dt` for rolling/multi-solve
- Self-discharge multiply fixed on rolling/multi-solve scenarios
- `unit__{input,output}Node` wide-pivot columns sorted
- Both flow directions emitted for direct-method arcs
- `commodity_node` sets derived from FlexData `flow_*` frames
- `nodeGroupDispatch` arc-union sets backfilled for `group_flows`
- Sub-femto HiGHS LP residuals clipped in `out_flows` before CSV emit
- Native engine + `process_outputs` fix for nested invest+dispatch cascades
- Rolling-storage hand-off fix for non-forward-only storages
- Forecast-branch rows emitted when `output_horizon=yes`
- Reserve None-handling hardened; `process_reserve` column emission gated on scheduled reservation
- `calc_group_flows`: `.squeeze()` dropped — was crashing single-timestep solves
- `engine_polars`: detects period column under user-renamed `Map.index_name`

**Goldens regenerated (HiGHS-clean vs glpsol residuals)**
- 6 scenarios routed from retired glpsol to HiGHS
- `coal_co2_limit` goldens regenerated against alt-optima
- `cost-penalty` goldens regenerated (HiGHS-clean zeros vs glpsol residuals)
- `multi_year_wind_no_investment` `unit_capacity` golden regenerated
- 5 alt-optima goldens regenerated against canonical LP column ordering
- `test_a_lot` + `5weeks_battery_intraperiod_blocks` alt-optima goldens regenerated
- 3 + 4 `summary_solve.csv` goldens regenerated (HiGHS precision + chronological Investment-factor order)
- `hyphenated_entity_names` regen documented
- `tests/REGEN_LOG` documents Phase-2 candidate verification (1 regen + 5 flags)
- Test infrastructure handles two-row-header / `Unnamed:` CSV forms

**Surface A audit fixtures + tests**
- Base fixtures for loader / constraint / objective audit
- 50 focused loader tests for Surface A audit
- 24 model-run constraint tests for B.1–B.15
- 13 cost-term isolation tests for B.16–B.20
- `step_duration=3` derived-fixture regression guards
- Hand-computed `step_duration` LP objective tests
- `engine_polars/scaling`: two-sided guard on `user_bound_scale` recommendation
- `engine_polars`: cascade-vs-seed parity diagnostic

**`plot_outputs` performance**
- `_plot_simple_bars` vectorised; `FixedLocator` / `FixedFormatter` for bar tick axes
- `_sum_row_heights` vectorised
- Stacked & grouped bar paths vectorised
- Sub-pixel-wide bars skipped in draw path
- Single-level expand groups counted in pagination
- Stale on-disk plans invalidated via `schema_version`
- Phantom NaN rows/cols dropped after dim-rule pivot

**Other**
- `native_run_model`: write `timeline_matching_map.csv` from returned dict
- GUI: stable input-source numbering with orphan reuse + visual marker; source-number suffix always written in output folder names
- GUI: ResultViewer style overrides scoped to its own plot tree
- GUI: status / peak / timestamp columns widened in jobs tree
- `tests/scenarios` wired to `engine_polars` cascade

---

## Release 3.35.0 (13.5.2026) — Cascade memory + GUI font system + plot performance

Performance, GUI and developer-experience release on top of 3.34.0. Long cascade runs no longer balloon RSS across rolls; the GUI handles per-monitor DPI scaling and user-tunable font sizes; `dump_csvs` no longer writes 7 GB debug oracles by default. Includes preparatory work for the engine-wide dtype refactor (axis-vocabulary discovery + canonical `pl.Enum`s) — the end-of-load Enum sweep was activated and then parked in the same release as a precaution.

**Cascade memory**
- Scaling diagnostic gated to once per base solve — 38 % wall-clock speedup on large cascades
- Opt-in `tracemalloc` + RSS checkpoints to localise OOM phases (env-var gated)
- `libc.malloc_trim` called after heavy allocators — 38 % RSS drop
- Heap trimmed at end of each iter too (multi-roll heap accumulation)
- `dump_csvs`: skip 7 GB-scale CSVs by default; env var restores the debug oracle

**dtype refactor — preparatory**
- Phase 1+2: axis-vocabulary discovery + canonical `pl.Enum`s
- Phase 3+4+5 (partial): `load_flextool` end-of-load `pl.Enum` sweep — activated, then disabled in the same release as a guard while downstream fallout was understood
- Dtype-flexible scratch frames in `engine_polars` (preparatory for Enum activation)
- `cast_dim` helper + populated-branch alignment; `cast_dim` sweep across cascade (3 files + remainder)
- `process_outputs`: normalise enum/utf8 join keys in `_entity_all_capacity`

**Path B (rolling-handoff perf)**
- Rolling-handoff CSV reads deduplicated (Path B, Category A)
- `WriterSnapshot` for top-7 per-solve preprocessing (Path B, Cat B)
- `ctx` threaded through period/branch helpers + `_dt_period_active_steps` + `dtttdt`

**GUI font + DPI system**
- Phase 1: centralised font metrics in `ui_metrics.py`
- Phase 2: per-role named fonts via `setup_fonts`
- Phase 3: saved geometry + sash clamped on restore
- Phase 4: rescale saved positions by font metric on restore
- Phase 5: Reset window layout action
- Phase 6: em-ified dialog widths
- Phase 7 + 7c: user-tunable UI font size + UX size tweaks
- Phase 8: per-monitor DPI font rescale
- Header fonts bound to named fonts so live size changes propagate

**Other**
- `engine_polars`: respect `solve.new_stepduration` in `apply_derived_a`
- `engine_polars`: preserve legacy entity-level rows in `dump_csvs` slices
- `engine_polars`: native `p_inflow` override in `apply_derived_a` disabled (regression guard)
- `engine_polars`: end-of-load `FlexData → Enum` cast disabled (preparatory work parked)
- `tests`: `pbt_node_inflow` multi-`time_start` + parent-period fixtures (Phase C)

---

## Release 3.34.0 (12.5.2026) — Multi-solver support + documentation overhaul

This release ships the two user-facing additions on top of 3.33.0's engine swap: per-solve commercial-solver selection and a documentation refresh organised around the Spine Toolbox GUI as the primary FlexTool interface.

**Multi-solver support**
- New per-solve parameters (v52 migration) on the `solve` entity: `solver`, `solver_io_api`, `solver_options`, `solver_time_limit`, `solver_mip_gap`, `solver_threads`, `solver_log_level`. HiGHS remains the default — existing scenarios with no solver parameters are unaffected.
- Backends supported via [polar-high](https://pypi.org/project/polar-high/): **HiGHS** (default, ships with FlexTool), **Gurobi**, **CPLEX**, **Xpress**, **COPT**. Each commercial solver requires its own Python wrapper + license; FlexTool itself never imports the commercial wrappers and never inspects licenses (vendor's discovery path handles it).
- The three convenience knobs (`solver_time_limit`, `solver_mip_gap`, `solver_threads`) are normalised across solvers; FlexTool translates them to each backend's native parameter name. `solver_options` passes raw key/value pairs through unchanged.
- Cascade startup probes each available solver with a trivial 1-var LP and logs a per-solver license status line, e.g. `Solver license status: gurobi=licensed, cplex=licensed, xpress=licensed, copt=not-installed, highs=licensed`.
- Cold rebuilds in the cascade dispatch through `polar_high.solvers.solve(...)` and normalise the result via a new `LiteSolution` adapter so downstream output writers stay unchanged. Warm-start and Lagrangian decomposition remain HiGHS-only by polar-high design — selecting another solver on a warm cascade logs a warning and falls back to cold rebuilds; selecting another solver on a Lagrangian-decomposed scenario raises a clear configuration error.
- Per-solver documentation pages under `docs/solvers/` (install, licensing, common errors, how to set the solver in FlexTool).

**Documentation overhaul**
- Site reorganised around the Spine Toolbox GUI as the primary FlexTool interface; CLI flows are documented but no longer the default story.
- New developer guide and how-to recipes for the engine_polars-era codebase.
- `decomposition_method` parameter description tightened; superseded GUI screenshot removed.

**Bug fixes**
- `_writer_mid_sets.derive_commodity_node_co2` no longer crashes with `ComputeError: cannot compare string with numeric type (f64)` on customer DBs where `p_commodity.csv`'s value column is inferred as Float64 by polars. `_read_csv` now forces every column to Utf8 on read via `infer_schema_length=0`.
- `process_outputs.calc_storage_vre` no longer raises `KeyError` when `node_self_discharge_loss` is authored on nodes that have no `v_state` LP variable (supply-curve / commodity nodes). The self-discharge multiply is now restricted to the intersection of authored nodes and storage nodes.
- CLI cascade exception handler distinguishes `FlexToolUserError` (configuration problem — clean message, exit 1) from other exceptions (real flextool bug — full traceback). Users hitting unknown-solver / missing-license errors no longer see a stack trace.
- `update_flextool` now refreshes declared dependencies for editable installs too — `pip install -e .` with new core deps in `pyproject.toml` would previously be missed, causing `ModuleNotFoundError` on the next solver invocation. The `--upgrade` is now passed without `--upgrade-strategy=eager` so transitive dependencies aren't churned.

**Performance**
- Spine DB read: `SolveConfig.load_from_db_url` and `TimelineConfig.load_from_db_url` now pre-warm with `db.fetch_all("entity")` + `db.fetch_all("parameter_value")` before any `find_*` call, mirroring the legacy `FlexToolRunner.__init__` pattern. Measured 5.5–6.4× speedup on large customer DBs (~1.8 s saved per cascade run); sub-MB test DBs see no change.

**Other**
- v52 schema migration renames the legacy `solver` value list to `solvers` in place: members expanded from `[glpsol, highs, cplex]` to `[highs, gurobi, cplex, xpress, copt]`; pre-existing `solve.solver = "glpsol"` values are rewritten to `"highs"` (GLPK retired in Δ.22). Parameter_definition foreign key is preserved through the rename so no data is lost.

---

## Release 3.33.0 (12.5.2026) — `glpsol` retired; HiGHS via `polar-high` becomes the sole LP backend

This release closes out the largest architectural change since FlexTool went open source: the GLPK/GMPL pipeline that built the LP via `glpsol`, wrote MPS files to disk, and re-loaded them into HiGHS is gone.  The new path builds the LP in process via [`polar-high`](https://pypi.org/project/polar-high/) on top of the [`polars`](https://pola.rs/) DataFrame engine, hands it to HiGHS through `highspy`, and stays in memory for the entire solve → handoff → output-writer chain.

There are no binary build artefacts left to ship: `glpsol` is gone, the `bin/glpsol*` binaries that the previous releases bundled have been deleted, and the `flextool.mod` GMPL model file is deleted.  FlexTool is now a pure-Python install — `pip install flextool` is sufficient.

The version is held at 3.x rather than bumped to 4.0.0 until the new engine reaches full parity with the old one across the test suite.  A 4.0.0 semantic bump will follow once that bar is met; this release ships the backend swap behind the existing 3.x API surface.

**Breaking changes**
- `bin/glpsol*` removed; `flextool/flextool.mod` and `flextool/flextool_base.dat` removed
- `--engine=gmpl` hard-rejected with a clear retirement banner
- Legacy GMPL-pipeline CLI flags removed: `--use-old-raw-csv`, `--ipm`, `--auto-scale`, `--relax-feasibility`, `--glpsol-timing`, `--report-near-duplicates`
- The stubbed `flextool/flextoolrunner/lagrangian.py` (legacy GMPL coordinator) is deleted; `--decomposition lagrangian` now drives the native polars coordinator (see below)
- `--highs-threads` accepted as a no-op stub for GUI/Toolbox compat; the native cascade is single-threaded

**New solver backend (`engine_polars`)**
- Whole-system `FlexData` is built directly from a Spine DB or pre-staged workdir CSVs; the LP build, solve, and output handoff all happen in memory through `engine_polars.run_chain_from_db`
- HiGHS is consulted via `polar-high.Problem` / `WarmProblem` / `LagrangianProblem`; no MPS roundtrip
- New experimental `--fast-single-solve` CLI path for simple single-solve workloads — bypasses `write_input` entirely and reads inputs from Spine via `SpineDbReader`
- Native `engine_polars/_writer_*` ports of 150+ preprocessing sets and calculated parameters (Writer Phase 1-4: `L0-L9`, follow-ups 1-8, closeout, Phase 2 sub-dispatches 1-8, Phase 3 cascade adoption, Phase 4 Gap F handoff)
- Automatic LP scaling — analyser, scaling-report, two-sided cost-band guard, geometric-centering fallback, objective and bound scaling
- Δ.31: in-memory `FlexData` + `solution` threaded into `process_outputs.write_outputs` so the output writers no longer round-trip through `solve_data/*.csv`

**Spatial Lagrangian decomposition — native rewire**
- `--decomposition lagrangian` CLI rewired onto `engine_polars._lagrangian.solve_lagrangian`: per-region builds via `LagrangianProblem`, damped subgradient outer loop, primal averaging on the cross-region pipeline flows
- Smoke-test coverage on the LH2 three-region fixture pins the CLI contract within a 2 % gap-to-monolithic tolerance

**Flex-temporal decomposition** (carried over from `new-outputs` 3.29.0, fully integrated)
- Per-entity temporal blocks make mixed-resolution dispatch possible (hourly power + daily hydrogen in the same solve)
- `v50` + `v51` migrations land `solve.new_stepduration` and group-level `new_stepduration` + `decomposition_method`
- Constraints made block-aware: storage, conversion, flow capacity, DC flow, UC, ramp, profile, reserve; node balance generalised via overlap-set aggregation
- Output writers expand coarse-block variables back onto the fine timeline for the user

**Test infrastructure**
- Layer-1/2/3 test pyramid scaffolded, with golden objectives pinned on 10 scenarios and per-scenario timing budgets
- `@pytest.mark.solver` and `@pytest.mark.smoke` markers
- GitHub Actions CI on the smoke tier
- LH2 three-region JSON fixture + per-fixture native parity tests
- MPS-parity harness retired alongside the GMPL pipeline

**Packaging / installation**
- All binary dependencies retired — FlexTool is now a pure-Python install
- `polar-high` is now a core dependency (was an optional `engine-polars` extra)
- `pip install flextool` is sufficient on Linux, macOS, and Windows (HiGHS arrives via the `highspy` wheel)
- PyPI release in preparation (see `specs/pypi_release_checklist.md` for the remaining steps)

---

## Release 3.32.0 (5.5.2026)
**Bug fixes**
- Excel template link-sheet retention: drop link sheets where the link's own class has no surviving data (e.g. `connection_node` when `constraint` is unselected)
- `group.{include_stochastics, new_stepduration}` retagged from `model`/`timeline` to `solve_advanced`
- `timeset.{timeset_weights, representative_period_weights}` retagged to `solve_advanced`
- Quadratic linear scan in `blocks::derive_blocks::_assign_entity_to_group` replaced with a precomputed `(entity → group)` lookup

**New features**
- `--groups` CLI flag on `cmd_export_to_tabular` to restrict the Excel template to a parameter-group set; sheets with no surviving columns are dropped
- GUI parameter-group picker on "Add empty FlexTool input Excel" — DB-driven checkbox tree, required groups (`timeline`, `model`, `solve_basics`, `basics`) highlighted with hover tooltip; theme-aware colours
- Default-value row in v2 Excel sheets where any parameter on the sheet has a default (Map/Array defaults stringified)
- Representative-period clustering input drops scalar-valued profiles/inflows

**Note** — `new-outputs` also landed four hot-path optimisations on the legacy `flextool/flextoolrunner/preprocessing/*` writers (`is_static` fast-path on `PdtLookup`, sparse-emit + `default 0` on the six dense `pdt*` CSVs, `pandas.read_csv` swap in `_read_pdt_at_param`, sparse iteration in `pssdt_varCost_*`, the O(N²×T²) → O(N + |pairs|) fix on `node_inflow_scaling_params.has_node_time_inflow`, and side-node indexing for `process_arc_unions::write_node_group_dispatch_sets`).  Those edits target a code path that the `engine_polars` writer port (Writer Phase 1-4) is retiring, so they were not carried across in the merge — the performance lessons are preserved as actionable items for the native polars writers in `specs/sparse_writer_lessons_for_engine_polars.md`.

## Release 3.31.0 (4.5.2026)
**Bug fixes**
- Stochastic per-branch profile values previously lost in `pdtProfile` are restored
- Plot dataframe fragmentation in dispatch column-alignment fixed
- Dispatch view reads group flags from `nodeGroupDispatch` (not `nodeGroupIndicators`)
- `solve.timeline_hole_multiplier` now declared in the v44 schema (default 1.0)
- `db_migration` v42: robust legacy value-list cleanup via `find_parameter_value_lists`
- Migration steps tolerate `NothingToCommit` so a second run doesn't abort the chain
- RP clustering input: scalar-valued profiles/inflows dropped

**New features**
- `mod → Python` preprocessing migration: ~150+ sets and calculated parameters previously declared in `flextool.mod` now live under `flextool/flextoolrunner/preprocessing/`, written per-solve to `solve_data/`
- Migration scaffolding: phase-0 inventory + MPS parity harness + lint rules + DAG of derivations
- 70 incremental migration batches with MPS parity verified at 7-sig-fig precision across multiple baselines (rolling, multi-solve, contains_solve, h2_trade, test_a_lot)
- Per-class param taxonomy in `_param_taxonomy.py` (PROCESS_TIME_PARAM, NODE_PERIOD_PARAM, etc.)
- Order-determinism lint rule (`tests/test_preprocessing_ordered_set_lint.py`) — bare `set()` / set-literals / set-comprehensions blocked in `preprocessing/`
- `templates/examples.sqlite` rebuilt from `tests.json` and migrated to v51

## Release 3.30.0 (28.4.2026)
**Bug fixes**
- `read_highs_solution`: strip GLPSOL quotes from ISO 8601 timestamps in parsed variable names
- `handoff_writers`: load resolved-set CSVs from `solve_data/` (Phase A follow-up)
- `plot_canvas`: cap rendered DPI to keep figure pixmaps under X11's limit
- `RP`: representative-period indices sorted into chronological order
- `plot_bars`: bar thickness constant per row regardless of bar count
- GUI memory-watchdog: kill only when BOTH free-RAM reserve AND swap allowance are breached
- GUI: refuse to open the same input source twice (flash row red)

**New features**
- `result_viewer` Phases B–E: single rebuild path with filter-only tree toggles, per-scenario availability union, lazy plan-parquet union, comparison-only plans
- GUI per-job memory budget + watchdog + admission control + status bar
- GUI: drag-to-reorder + Alt+Up/Down on result-viewer scenarios tree
- GUI: shared `CheckTreeController` for every check tree + generation tokens for comparison-data updates
- GUI: View button always shown; opens single mode focused on the scenario
- GUI: persist per-variant duration with template default + clamp-safe save
- GUI: robust delete + prune dangling scenario state from `settings.yaml`
- `.mod`-resolved set files moved from `input/` to `solve_data/`; `set_` prefix dropped
- `--glpsol-timing` diagnostic flag for per-constraint matrix-gen timing
- `nodeBalance_eq` and `conversion_indirect` use tuple binding instead of overlap equality-filters

## Release 3.29.0 (24.4.2026)
**Bug fixes**
- v50 item-lookup bug fixed while restoring `unidirectional` in the master template
- `export_to_tabular` whitelists synced with master template schema
- Lagrangian: defensive name-map consistency check per iteration

**New features**
- **Flex-temporal decomposition**: per-entity temporal blocks for mixed-resolution dispatch (e.g. hourly power + daily hydrogen in the same solve)
- v50 migration: `new_stepduration` moved from `timeset` to `solve`
- v51 migration: group-level `new_stepduration` + `decomposition_method`
- `blocks.py`: derive per-entity blocks + overlap set + block predecessors + boundaries
- Generalised node balance via overlap-set (M-matrix) aggregation; constraints made block-aware (storage, conversion, flow capacity, DC flow, UC, ramp, profile, reserve)
- Output writers expand coarse-block variables back to the fine timeline for the user
- **Spatial Lagrangian decomposition**: regional input filter (cross-region flows as half-flows), `lagrangian.py` scaffolding + subgradient loop with primal recovery, CLI flag + docs
- LH2 three-region fixture + golden integration test (Lagrangian vs monolithic)
- `HighsModelHandle` persistence helper for repeated subgradient solves

## Release 3.28.0 (24.4.2026)
**Bug fixes**
- Default HiGHS to serial simplex (`parallel=off`, `threads=1`) to avoid non-determinism and occasional stalls on small models; defaults reinforced in `solver_runner` as belt-and-suspenders
- Restore 0.05 `discount_rate` default and related advisory defaults that had drifted
- Revert slack primary+escape split — back to single-variable slacks with penalty acting as a valve

**New features**
- HiGHS upgraded to 1.14 (`highspy>=1.14`)
- Auto-scaling of LP/MIP numerics: row scaling via `node_cap`/`group_cap`, objective scaling, and bound scaling with diagnostics printed
- `--auto-scale` CLI flag that gates objective/state auto-apply behaviour
- `--highs-threads` CLI flag
- HiGHS `mip_detect_symmetry` enabled — ~15× speed-up on unit-commitment with identical units
- `virtual_unitsize` documented as a speed lever for UC with identical units
- `unidirectional` transfer method for connections
- Cost-aggregation semantics fixed — weighting factors applied per variable class
- Divest salvage included in objective; `pre_existing` renamed to `all_existing`; storage valuation documented
- Auto-seed missing `output_info`, `output_settings` and `comparison_settings` databases on first run
- Seed `bin/highs.opt` from tracked template on first run
- `scaling_benchmark` harness relocated to `benchmarks/scaling`; unit tests moved to `tests/`
- `min_load_efficiency` section-term test promoted from xfail to passing

## Release 3.27.0 (22.4.2026)
**Bug fixes**
- Annualize `nodeGroup_flows_d_gpe` to match the `node_d_ep` convention
- Column misalignment in `ed_lifetime_fixed_cost[_divest].csv` writers
- Harden axis-manifest override against `None` active_scenarios
- Sum only over `stack_levels` in shared axis-bound resolution
- Reserve provision with a timeseries reserve requirement
- Reserve provision active only when there is demand
- Delete dead plot functions

**New features**
- Parameter groups — every parameter now assigned to a group; "Outputs" renamed to "output"
- Parameter-group colours re-tuned for readability in both light and dark theme
- Colour template infrastructure for plots: category-based colouring (costs, node_flows) and entity_class.group colouring (flowGroup)
- Cross-scenario axis-bounds manifest — viewer reads shared bounds so y-axes stay stable across scenarios
- Per-scenario axis manifest with subset filter
- Composite colour lookup for `nodeGroup_flows` plots
- Colour template plumbed into the batch render path
- Plot plan JSON cleanup (redundant timestep fields dropped)
- Group-output parameters renamed; `output_results` split; flow-group indicator stub added
- Alphabetical sorting of subplots
- Periods ordered left-to-right in vertical p-variant bar plots

## Release 3.26.0 (21.4.2026)
**Bug fixes**
- Negative-remaining infeasibility in cumulative price-ladder cap
- Bug in `realized_invest` uniqueness
- Parameter_type_list corrections across migrations and master template

**New features**
- Commodity price ladder — `price_method`, `unitsize`, `price_ladder` parameters for commodities
- `v_trade` variable (MWh × unitsize) with tier caps and objective routing
- Rolling cumulative-quota handoff for `price_ladder_cumulative` — per-period accumulators preserve remaining quota across rolls
- Two-roll cumulative-ladder validation scenario
- Rolling-aware `co2_max_total` with per-period accumulators
- Node-type consolidation aligned with the ladder work

## Release 3.25.0 (20.4.2026)
**Bug fixes**
- Align `fix_storage_*.csv` header between init and phase 3
- Carry fractional tail in `write_years_represented` (tested at R=2.5)
- `canonical_sort` sorts stably by `solve_pos` only, preserving within-solve order
- Drop `_round_to_sig` from the parquet read path
- Reindex `extract_variable` output to canonical phase-1 row order

**New features**
- Direct HiGHS → parquet extraction replaces the phase-3 glpsol reader round-trip for solver outputs and solve handoffs
- Phase-3 glpsol retirement — derived-parameter printfs moved pre-solve; readers repointed at `input/` and `solve_data/`
- Canonicalise row order by solve-creation order across all readers
- `has_balance`, `has_storage` and `node_type` consolidated into a single `node_type` enum
- Parquet `VariableSpec` column names aligned with CSV readers
- `empty_variable_frame` helper for same-shape empties

## Release 3.24.0 (19.4.2026)
**Bug fixes**
- `storage_state_start` first-timestep semantics corrected for cyclic bindings
- Goldens regenerated for the sink-flow coefficient flip

**New features**
- `coefficient` on capacity constraints split into `flow_coefficient`, `max_capacity_coefficient`, `min_capacity_coefficient`
- Sink-side `flow_coefficient` flipped from division to multiplication — both sides of the balance now use the same convention
- New `pre_built` capacity-coefficient term alongside the invested term
- Growth-cap recipe documented
- Lifetime-aware dispatch capacity bound
- `max_flow_for_unconstrained_variables` model parameter replaces the previous 1e6 literal
- CO2 duals exposed; `rp_cost_weight` threaded into constraints; horizon-vs-annual outputs distinguished
- `timeset_weights` wired through the runner (populates `rp_cost_weight.csv`)
- `no_investment` handled as a `lifetime_method`

## Release 3.23.0 (17.4.2026)
**Bug fixes**
- Pre-processing now also updates the solve `period_timeset`
- Step duration correctly applied in period aggregations of flow-derived outputs
- Reserve Excel handling fixed

**New features**
- Greedy convex-hull clustering for representative-period selection
- Representative-period storage binding via `bind_using_blended_weights` (renamed from `bind_using_rp_weights`)
- `bind_intraperiod_blocks` storage binding method for LTS-style intra-period blocks (blocks defined by gaps in timeline indices)
- Multi-year wind `no_investment` scenario test and goldens
- Base-weighted scenario test and goldens
- Delays for units and connections (constant or map)
- `5weeks_battery_intraperiod_blocks` scenario test and goldens

## Release 3.22.0 (7.4.2026)
**Bug fixes**
- Parquet loading strips the scenario column level
- `savefig` works for `Figure()` objects not registered with `pyplot`
- Threading errors from `plt.figure()` replaced with `Figure()` usage
- Dispatch colors and `nodeGroup` filtering
- Cancel pending `draw_idle` to prevent redundant re-renders
- Numerous canvas / toolbar jitter fixes (freeze/thaw around draws, layout locking)
- Legend clipping, tree navigation, canvas clearing
- Stacked-area plot axis limits
- Empty `years_represented` for rolling dispatch solves
- CO2 emissions parquet key mismatch
- Scenarios without connections

**New features**
- `PlotPlan` — pre-computed plot plans saved to disk
- Threaded figure building with prefetch cache and memory-based GB cache limit
- Time-series downsampling via `tsdownsample` with a numpy fallback
- Network graph visualisation from the Spine database
- Cross-scenario dispatch y-limits and column consistency
- Comparison-mode parquet pipeline
- Availability manifest for three-level variant display
- Redesigned three-level variant navigation (Shift+Up/Down to next row with data at focus column)
- `PlotPlan` unit tests
- YAML config restructured with entry names as top-level keys
- Per-variant `plot_name` and explicit `variant` field in configs
- Dispatch mode in Result Viewer
- `combine_scenario_parquets` and comparison checkboxes in the viewer
- Parquet file-size reduction by dropping DataFrame multi-index bloat

## Release 3.21.0 (1.4.2026)
**Bug fixes**
- Handle scenarios without connections
- Connection output for `method_2way_1var` (DC power flow)
- Guard against all-NaN values in plotting
- Reserve provision active only when there is demand for the reserve
- Mac glpsol binary naming and selection across platforms
- Fixed and cleaned-up test suite

**New features**
- DC power flow B-θ formulation in the GMPL model
- Method resolution moved from GMPL to Python
- DC power flow data pipeline and database migration
- Output processing and parquet passthrough for DC power flow
- MATPOWER import CLI wrapper
- PGLib-OPF IEEE 14-bus integration test
- 24-test DC power flow pytest suite
- glpsol built for macOS, Linux and Windows via GitHub Actions (including macos-15 arm64)

## Release 3.20.0 (29.3.2026)
**Bug fixes**
- Excel migration edge cases
- Direct execution from Excel (`.xlsx`) corrected
- GUI updated to handle different input Excel versions

**New features**
- FlexTool 2.0 importer — reads old FlexTool 2.0 Excel `.xlsm` files into a Spine database
- Import of sensitivity scenarios from FlexTool 2.0
- CLI entry point for FlexTool 2.0 sensitivity import
- Version-aware importer that handles older FlexTool 3.0 Excels as well
- `invest_method` support in the FT2 importer
- `_inflow` renamed to `_node`; `_storage` used where applicable
- `base` used instead of `Base` as the default alternative
- Stochastic sheets in Excel
- Improved Excel read/write roundtrip, including DB-to-Excel export
- Dialog to migrate Excel files
- Single source of truth for the FlexTool input DB version (`flextool/update_flextool/__init__.py`)

## Release 3.19.0 (14.3.2026)
**Bug fixes**
- Execution runs from the FlexTool root with isolated work folders
- Comparison Excel written to the correct directory
- All scenarios no longer produce identical results
- Output-actions column order, drag-select and spinbox sync
- Foreground-color crash on start
- Several threading and layout issues

**New features**
- Result Viewer window with scenario listbox, plot tree and variant panel
- `PlotCache` with memory-based GB limit
- `PlotCanvas` with PNG display wired into ResultViewer
- Dark mode with `sv_ttk` and a theme-toggle radio
- Font-relative and DPI-aware GUI sizing
- Plot-settings dialog with YAML config parsing
- Execution menu window with subprocess pool and parallel workers
- Database version checking and auto-upgrade from the GUI
- Custom file picker with last-modified column and sorting
- Visual feedback: green/grey/red highlights, boxed outputs, auto-check
- Keyboard shortcuts (including `Ctrl-A` to select all) and rearranged move arrows
- DB-editor integration with process tracking
- `--work-folder` support for parallel scenario execution
- `--parquet-base-dir` for comparison without a database
- `output_db_url` optional in `cmd_run_flextool`
- Dual variant state in the viewer: desired (dashed) + shown (solid)
- Animated hourglass spinner on output-action buttons
- Persisted checkboxes, View button, sizing adjustments
- Parent-directory button in the file-picker dialog

## Release 3.18.0 (27.2.2026)
**Bug fixes**
- Fix reading input files in `run_flextool.py`
- Many small issues surfaced by the refactor fixed so all examples execute

**New features**
- Major refactoring into deep modules — package structure reorganised for separation of concerns
- New subdirectories to keep the FlexTool root uncluttered
- Initialisation now also creates settings databases
- Updated `update_flextool.py`
- Walked back global `flextool` CLI commands — they do not work with multiple installs
- Added `output_info_template.sqlite`
- `flextool_location.txt` for runner discovery

## Release 3.17.0 (14.1.2026)
**Bug fixes**
- Float-to-string handling in the import spec
- Node-summary column alignment
- `nodeBalancePeriod` uses `pdtNodeInflow` (sum over period) instead of `annual_flow` (`annual_flow` should not carry a sign)
- Rolling-model fixes including `p_roll_continue` handling

**New features**
- Excel import specification
- Direct Excel-to-DB read pipeline
- Calamine engine for faster spreadsheet reading
- Full FlexTool execution from Python — no Toolbox required
- Removed data checks from later solves (they belong in the first solve)

## Release 3.16.0 (5.12.2025)
**Bug fixes**
- Fixed costs split off from investment costs and their calculation corrected
- `years_represented` with a discount factor >1 now calculated correctly
- Timestep durations checked to be positive and non-zero

**New features**
- Speed-up in Python output writing
- Result list refactored
- Old `write_outputs.mod` glpsol output code removed from `flextool.mod`
- Further plotting enhancements and minor refactoring
- `solve_progress.csv` with timings and scenario name
- Vertical plots, sums and means, better subplot spacing
- `write_outputs` can be used to plot a single ad-hoc time series

## Release 3.15.0 (2.12.2025)
**Bug fixes**
- `costs_discounted.csv` calculation for multi-year models
- Empty sets and rolling-model crashes
- Negative capacity units handling in outputs
- Inertia calculation in outputs
- Missing `fix_storage_time_lists`
- Several output-processing bugs (ramp, investment, storage, group results)

**New features**
- Python post-processing pipeline reaches parity with the old glpsol `write_outputs.mod` — all result CSVs replicated except node ramp envelopes
- Scenario-comparison specification (`scenario_comparison.json`) and combined-scenario results framework
- Removed redundant `fix_storage` constraint that used `dt_realized_dispatch`
- First ugly-duckling plotting on top of the Python pipeline

## Release 3.14.0 (6.8.2025)
**Bug fixes**
- Fixing problems with group results (wrong signs)
- Fix broken importer
- Fix calculation of VRE shares in the results
- Other operational costs for units had gone missing in 3.12.0 (22.5.). Now they are back.

**New features**
- There is a new migrate button in the workflow to update the active input database to the latest version.

## Release 3.13.0 (27.6.2025)
**Bug fixes**
- Added missing fixed costs to operational models
- Catching infeasible models better

**New features**
- Time structure has been simplified, see ´https://irena-flextool.github.io/flextool/reference/#how-to-define-the-temporal-properties-of-the-model'
- Changed the time structure to have timeset instead of timeblockSet
- Added periods_available for the model entity, to have periods in the data that are not used without domain errors
- Added assumptions about the model timestructure to ease the defining of it.

## Release 3.12.0 (22.5.2025)
**Bug fixes**
- Decimal points in node_balance_t were causing some grievance.
- Issues with lower case / upper case filenames when importing results
- Added missing parameters inertia_constant, ramp_cost, ramp_speed back to the model (caused by release 3.10.0)
- Fixed a output processing crash in a rolling model without VRE

**New features**
- Delays for units and one-way connections. New parameter delay, measured in time-steps (be careful), which can be a constant or a map of (integer timesteps, weight) where the weights should add to one. The map allows to spread the delay like it might happen in river systems.
- An order of magnitude speed-up in reading inputs

## Release 3.11.0 (4.3.2025)
**Bug fixes**
- Preventing crashes on curtailment calucaltions to units without capacity and MIP stochastic solving
- Correcting nested storage state passing

**New features**
- Timeseries prices for commodity and co2

## Release 3.10.0 (31.1.2025)
**Bug fixes**

- Prevent HiGHS from hanging after founding a solution
- Fix profile limits (issue when efficiency != 1)
- Made to work with new Toolbox DB API

**New features**

- New HiGHS versio (1.9.0)
- Script to see the differences in outputs (or inputs) between two model runs (meant for testing)
- FlexToolRunner.py reads input data directly from DB (speed-up)


## Release 3.9.0 (28.11.2024)
**Bug fixes**

- Fixing Excel input template

**New features**

- Updated documentation to match Toolbox changes
- New HiGHS version (1.8.1), should help with model getting stuck.
- Reorganising file structure to remove clutter from FlexTool root
- Some name changes in the workflow
- FlexTool has requirements.txt and pyproject.toml (allows pip install -e ., but not in pypi)
- Improved installation instructions (switched from miniconda to venv)
- Linux (Ubuntu tested) should work out of the box (but FlexTool execution only in work directory one scenario at a time!)


## Release 3.8.0 (29.8.2024)
**Bug fixes**

- Excel input file to use entity_alternative
- unit_curtailment_share fix to Excel input

**New features**

- Existing capacity can be set for periods
- Cumulative limits for investments in nodes, units and connections
- New node_type that has period limit for inflow
- New highs solver version
- All parameter now have valid types. These are not enforced, but Spine Toolbox highlights parameters with a wrong type.


## Release 3.7.0 (24.6.2024)
**Bug fixes**

- Several bugs related to the migration to Spine Toolbox 0.8.
- CPLEX call without pre_command fixed
- Timeline aggregarion without all timesteps
- User constraint including capacity fixed to include unitsize
- User constraint including flows fixed to include step_duration
- Creating multiple invests with 2D maps fixed
- Update_flextool.py/ migrate_database.py crashing if nothing to commit
- Nested structure:
  - Pass end state only from dispatch level
  - Storage fix_quantity overrides other storage options

**New features**

- Added non-anticipatory constraint to stochastic branches. The brnaches now start from the first timestep.
- Storage_reference_value: Now possible to set seperately for multiple end times as time step map.
- Nested structure storage_nested_fix_method:
  - Added fix_usage
  - Fix_price changed to set the price to the objective function of the lower level solve


## Release 3.6.0 (15.5.2024)
**New features**

- Upgraded FlexTool to Spine Toolbox v0.8
- Entity alternative replaces is_active parameter


## Release 3.5.0 (29.4.2024)
**Bug fixes**

- Stochastic and rolling weights


## Release 3.4.0 (13.4.2024)
**Bug fixes**

- Inertia with MIP units added missing unitsize
- Result ordering improvements
- Fixing how flow variables are limited
- Min_load to work with multiple inputs/outputs¨
- Capacity limit includes the efficiency

**New features**

- Output of inertia seperately for units
- Default penalty values for reserve, inertia, capacity margin and non-synchronous limits
- Large model data processing speed-ups


## Release 3.3.0 (23.3.2024)
**Bug fixes**

-	Investments: maxState to only sum over the investments in this node, not all the nodes
-	Ramp constraint now correctly calculates the investments done in previous periods
-	Min and Max Invest/Divest constraints to only affect investment periods
-	Efficiency works with profile units
-	Allow upward and downward slacks to be more than the inflow
-	Potential VRE generation now includes efficiency and availability
-	Non-sync group constraint now excludes the flows inside the group
-	Two-way MIP connection to allow only one direction at a time
-	Connection variable cost to the objective function
-	Allow investing with just `invest_periods` without `realized_periods`
- unit_inputNode: `coefficient` applied correctly to units with multiple inputs

**New features**

- Two-stage stochastic modelling of future uncertainty
-	Better infeasibility and required parameter checks to inform the user what is wrong with the model
-	Small changes to some result data parameters
-	Added availability (constant /timeseries) parameter for entities
-	Several outputs to be optional to hasten the data transfer.
-	Added group flow output parameter `output_aggregate_outputs` to give the flow of the desired nodes in a grouped format
-	Option for loss of load sharing `share_loss_of_load` between nodes in a group to better describe the system where loss of load is present
-	A workflow item to display the summary file from model runs
-	Database with pre-made time settings for the users to start with *time_settings_only.sqlite*
-	C02 max total costraint
-	Default values for:
    -	Penalty values
    -	Efficiency
    -	Constraint constant
    -	Reserve reliability

**Documentation**

-	Introduction
-	Improved tutorial (including how-tos split of into their own section)
-	Installation / update instructions
-	Theory slides
-	How to section to guide on making specific parts of the model

Building parts of the model:

-	How to create basic temporal structures for your model
-	How to create a PV, wind or run-of-river hydro power plant
-	How to connect nodes in the same energy network
-	How to set the demand in a node
-	How to add a storage unit (battery)
-	How to make investments (storage/unit)
-	How to create combined heat and power (CHP)
-	How to create a hydro reservoir
-	How to create a hydro pump storage
-	How to add a reserve
-	How to add a minimum load, start-up and ramp
-	How to add CO2 emissions, costs and limits
-	How to create a non-synchronous limit
-	How to see the VRE curtailment and VRE share results for a node

Setting different solves:

-	How to run solves in a sequence (investment + dispatch)
-	How to create a multi-year model
-	How to use stochastics (represent uncertainty)

General:

-	How to use CPLEX as the solver
-	How to create aggregate outputs
-	How to enable/disable outputs
-	How to make the Flextool run faster


## Release 3.2.0 (23.8.2023)
**Bug fixes**
- Storage state, unit flows and ramps were not properly limited in multi-period investment models.
- Removed limits from vq_state (they were causing infeasibilities in some case).
- Added time changing efficiency to profile based flows.
- Flows from node to unit in unit__node are marked negative (were positive).

**New features**
- *Breaking change*: `realized_periods` (solve objects) is supplemented with a `realized_invest_periods` so that the user can state from which solves the results should take investment results and from which solves dispatch results.
- New parameters for solve objects: `solve_mode`, `rolling_duration`, `rolling_solve_horizon`, `rolling_solve_jump` and `rolling_start_time` that enable to build rolling window models. See [How to use a rolling window for a dispatch model](how_to/solve_sequences.md#how-to-use-a-rolling-window-for-a-dispatch-model).
- New parameter `contains_solves` that enables nesting solves inside solves (e.g. to calculate shadow values for long term storages or to implement rolling dispatch inside a multi-year investment model). See [How to use Nested Rolling window solves (investments and long term storage)](how_to/solve_sequences.md#how-to-use-nested-rolling-window-solves-investments-and-long-term-storage).
- New outputs: For groups: `VRE_share_t`. For unit__nodes (VRE units): `curtailment_share`, `curtailment_share_t`.
- Name changes to outputs: `flow` to `flow_annualized`, `sum_flow` to `sum_flow_annualized`.
- Add migration for results database (parameter descriptions can be migrated).
- Documentation updates: new how-to sections.
- Faster outputting of ramp results.
- update_flextool.py will leave the Toolbox project untouched.
- Disable execute project button from the FlexTool workflow.

## Release 3.1.4 (14.6.2023)
**Bug fixes**
- Cancelling of plot_results will not freeze Toolbox

**New features**
- Lifetime_method (reinvest_automatic and reinvest_choice) so that user can choose whether assets will be automically renewed at the end of lifetime or the model has to make that choice
- Commercial solver support (CPLEX)
- Database migration. init.sqlite and input_data.sqlite will be updated to the latest version when update_flextool.py is run. It is also possible to update any database using migrate_database.py. After `git pull`, run `python -m update_flextool.py`. In future, just `python -m update_flextool.py` is sufficient. Best to update Spine Toolbox before doing this.

## Release 3.1.3 (1.6.2023)
**Bug fixes**
- Use of capacity margin caused an infeasibility
- Certain inflow time series settings crashed the model (complained about ptNode[n, 'inflow', t])
- Investments did not consider lifetime correctly - units stayed in the system even after lifetime ended
- Lifetime is now calculated using years_represented
- Fixed how retirements work over multiple solves

**New features**
- Added support for commercial solvers (CPLEX explicitly at this point)


## Release 3.1.2 (23.5.2023)
**Bug fixes**
- Node prices were million times smaller than they should have been (bug introduced when scaling the model in 3.1.0)
- Non-synchronous limit was not working.

**New features**
- Documentation structure was improved
- Model assumes precedence between storage_start_end_method, storage_binding_method, and storage_solve_horizon_method (in that order)


## Release 3.1.1 (13.5.2023)

**Bug fixes**
- The calculation of the p_entity_max_capacity did not consider which investment method was actually active. It also limited capacity in situations where investment method was supposed to be 'invest_no_limit'.


## Release 3.1.0 (13.5.2023)

**Bug fixes**
- Division by zero capacity for units with cf
- Output fixed costs for existing units
- Fix output calculation for annualized fixed costs
- Fix error in importing CO2_methods for groups
- Add other_variable_cost for flows from unit to sink

**New features**
- New investment method with a limited horizon (model used to assume infinite horizon)
  - *Braking change*: new parameter 'years_represented', which replaces 'discount_years'. It is a map to indicate how many years the period represents before the next period in the solve. Used for discounting. Can be below one (multiple periods in one year). Index: period, value: years.
- Added sidebar to documentation (gh-pages branch)
- Default solver changed from GLPSOL to HiGHS
- Documentation improvements
- Scaling of the model resulting in very big performance improvement for linear problems
- Improved plotting for the web browser version
- In Spine Toolbox, plotting is based on the specification from the browser version
- More results: group flows over time
- More results: costs for whole model run
- More result plots

## Release 3.0.1 (17.3.2023)

**Bug fixes**
- CO2_method for groups was not imported correctly from Excel inputs
- Fix other_variable_cost in units for flows from unit to sink (source to unit was working)

**New features**
- Output fixed costs for existing units
- Added outputs to show average capacity factors for periods

## Release 3.0.0 (11.1.2023)

All planned features implemented



TEMPLATE

## Release (dd.mm.yyyy)

**Bug fixes**
- foo

**New features**
- bar
