# Solve sequences, rolling and nested solves

## How to run solves in a sequence (investment + dispatch)
**(examples.sqlite scenario: 5weeks_invest_fullYear_dispatch_coal_wind)**

In this example, investment decisions are made using a five week sample of a year and then the dispatch is solved with the full year timeline using these investments. 

To do this you need two solves:

- Investment solve 
- Dispatch solve

Both solves should solve the *same* periods using *different* `timeset` to represent these periods. This example has only one period p2020 describing a year. The investment solve uses a representative sample `timeset` *5weeks* to do the investment decisions. These are then passed to the dispatch solve that uses complete timeline *fullYear*.

Investment solve requires the parameters:

- `invest_periods`: Array of periods where investments can be made
- `realized_invest_periods`: Array of periods that are output for investment decisions
- `period_timeset`: Uses the *5weeks* as the timeset 

Note that the `realized_invest_periods` is used instead of `realized_periods`, because we want the investment solve to only output investments.
Additionally some of the units, connections or storages will need investment parameters (`invest_cost`, `lifetime_technical`...) see [How to make investments (storage/unit)](investment.md#how-to-make-investments-storageunit)

The dispatch solve requires the parameters:

- `realized_periods`: Array of output periods
- `period_timeset`: Uses the *fullYear* as the timeset

The sequence of solves is defined by the `model` parameter `solves`. Here it is an array where the first item is the investment solve *invest_1year_5weeks* (in the alternative *5weeks_only_invest*) and the second is the dispatch solve *y2020_fullYear_dispatch*. This is enough for the model to know to pass the investment decisions of the period to the period of the same name in the second solve.

Note that the scenario has three `model`: *solves* parameters, one in each of the alternatives *fullYear*, *5weeks* and *5weeks_only_invest*. Only the parameter from *5weeks_only_invest* is used, as the lower alternatives in the scenario tree override the values from the higher alternatives and only one model can be run.

![Invest_and_dispatch](../img/concept/invest_and_dispatch.png)

**Check the investment solve's capacity margin.** A group's capacity margin (`capacity_margin_method`) applies only
in a solve with investment periods, so here only the investment solve has it; the dispatch solve does not check it
again, and nor does a rolling solve (its rolls build no investment, even with `invest_periods`). When the investment solve leaves a shortfall (the plan does not hold the margin, because the penalty is
cheaper than the capacity or the capacity cannot be built), the run log says so right after that solve, naming the group and the period:

```
Warning: capacity margin not met in solve '<solve>'; penalty paid ('<group>, <period>') [W-0530]
```

With several groups or periods the line counts them and names the first ones. The debug log gives, for each group
and period, the shortfall [MW], the time step that binds and the penalty [M CUR]. A period that is a look-ahead
period of one investment solve and an investment period of the next gets a line from each solve that leaves a
shortfall in it: the solve name says which plan the line is about.

The results then show:

- `slack__capacity_margin__d`: the shortfall [MW] of the period, also when a later dispatch solve realizes the
  period, and its penalty in the costs (`capacity margin penalty` in `costs_discounted__d`).
- `capacity_margin__d`: the capacity margin of each solve with investment periods (not of a rolling solve), under
  that solve's name, for each group and investment period (look-ahead and forecast branch periods included) at its
  binding step (the time step with the largest deficit): the margin, the demand, the requirement, what firm and VRE units, storage, other
  units, connections and consumption count, the shortfall, its penalty and the shadow price of the margin.
- `capacity_margin_entity__d`: what each unit, connection and node counts at that step, to see which capacity is
  missing or does not count.

See [Slack and penalty values](../results.md#slack-and-penalty-values).

### Time that an earlier solve has already realized

**Let each solve of a sequence start at the first hour that it realizes.** Time after the realized part (look-ahead) does no harm:
p2020 and p2025 in the first solve, p2025 and p2030 in the second. Storages that are bound over the periods then go on from the level that the
earlier solve realized.

A solve can also hold time that an earlier solve has realized, for example when every solve holds all the periods and each
realizes one of them. The two solves can be in the `solves` of the model or contained in the same solve. The later one plans that time
again, but this plan is not realized: the results, their costs, the quantities bought on a price ladder and the emissions come from the
solve that realized the time. What the run does then depends on the model:

- **With a limit per period in the repeated time, the run stops with an error.** This is a finite `co2_max_annual` or
  `price_ladder_annual`, a `max_cumulative_flow` or `min_cumulative_flow` of a flow group, or a user constraint with
  `constraint_period_method` *period_total*. (A `co2_max_annual` or a flow limit of 0 does no harm: 0 counted twice is 0.) The limit would count the time twice, once as realized and once as planned, and the later
  solve could plan more than the limit allows. Example: nothing is emitted in p1 under a `co2_max_annual` of 4380 t, and the next solve
  plans 8760 t in p1 to fill a storage for p2. The message names the solves, the periods and the limit.
- **With a storage that is bound over the periods, the run warns** (W-0563). The later solve can buy fuel in the time it only
  plans, fill the storage with it and use the storage in the time that it does realize. Example: solve 1 holds and realizes p1,
  solve 2 holds p1 and p2 and realizes p2, and fuel is cheap in p1 and expensive in p2. Solve 2 fills the storage in its own p1 and
  empties it in p2. The results then show less purchase than use: the difference is at most what the storages hold where the repeated
  time ends, and the storage level jumps there between the two solves.
- **Otherwise it does no harm.** Limits over the whole run (`co2_max_cumulative`, `price_ladder_cumulative`) count the repeated
  time right, and storages that are bound within a period (*bind_within_period*) or a block take nothing out of it.

To change such a sequence, take the periods that an earlier solve has realized out of `period_timeset` and the other period
parameters of the later solve. This holds for an investment solve after a dispatch solve too: what has been built and retired is carried
to it, so it does not need the finished periods. An investment solve that holds all periods *before* the dispatch solves is fine, and so
is a period that a later solve realizes again: the last solve wins.

Look-ahead can repeat realized time too: an investment solve realizes p1 to p3, and a later dispatch solve realizes p2 and looks ahead to p3.
With a limit per period in p3 the run stops. Let the dispatch solve realize p3 as well. Or take p3 out of the `realized_periods` of the
investment solve, so that it realizes only the investments there. All its investment periods, p3 too, then have to be in its
`realized_invest_periods`: without that array `realized_periods` stands for it. If another solve realizes the investments of p3, leave
p3 out of the array. The results have the dispatch of p3 (energy, costs, CO2) then only if a later solve realizes it.

**List the solves in the order of time.** When a solve for p3 comes before one for p1 and p2, a storage that is bound over the periods
cannot carry its level from p2 to p3. The run warns (W-0564) where the period arrays of the solves or `periods_available` of the model tell
that p3 comes later.

### AC lines that the investment solve decides

This is about AC lines modelled with the DC power flow, in an investment solve before a dispatch solve. The dispatch solve can have more
detail: integer start-ups, or N-1 security (`transfer_method` *dc_power_flow_n_1*) that the investment solve leaves out with
`reduce_network_detail_method` *n_1*.

- **A line that got capacity has the same flows in both solves**, for the same data. Of a line of 100 MW with *linear* investments, 30 MW are an
  ordinary line of 30 MW in the dispatch, with the full susceptance of its `reactance`.
- **A *linear* line that got none differs.** In the investment solve it holds the voltage angles of its two nodes equal. In the
  dispatch it is not part of the network, which is right. The same holds for a line that the investment solve retires
  completely or does not extend. With `capacity_integrality_method` *integer* both solves leave the line out, so they agree here too
  ([capacity in whole units](../reference/connections.md#capacity-in-whole-units)).
- **A very small capacity is still a line.** With 0.01 MW a line has its full susceptance and holds the angles almost equal in the dispatch too.
  Note W-0413 names the lines that earlier solves left with less than 1 % of a unit.
- **A new line can make the network less secure.** A cheap plant at A serves 45 MW at B over a new line of 30 MW and a second path of 100 MW, 30 and
  15 MW. When the second path fails, the new line must carry all of it, so with N-1 security the plant can produce 30 MW. Without the new line
  it could produce 45 MW where N-1 security accepts the loss of the only path. Check such a plan in a dispatch solve with N-1 security, or
  let the investment solve have N-1 security too, with lines in whole units ([New lines](../reference/groups.md#n-1-security)). The how-to
  [How to plan new lines](n_1_security.md#how-to-plan-new-lines) has an example of both.

### Solves that share a period

Several solves of a sequence can realize parts of the same period. The later solve keeps the time that both realize (warning
W-0500), and the period is as long as the time that they realize together. With unequal `timeset_weights` the solves use
one set of weights for the period:

- A time step has the weight that it has in the first of these solves that holds it, whichever solve realizes it. The `timeset_weights` of
  a later solve have no effect on such a time step. Example: solve A holds and realizes t1-t8 with weight 1 for t1-t4 and 3 for t5-t8, so
  that they count 0.5 and 1.5. Solve B realizes t5-t8 again: they count 1.5 in B too, and A's t1-t4 (2 h) and B's
  t5-t8 (6 h) add up to the 8 h of the period.
- If all the time steps that a later solve takes over weigh 0 in the earlier one, the earlier solve does not stand for them: they
  count as time steps that the later solve adds.
- Time steps that a later solve adds to the period stand for their own hours, divided between them by the weights of that solve.
- Steps of different length (`new_stepduration`) are compared by time: a longer step has the mean weight of the time it covers.
- A planning solve, which realizes nothing of the period, always keeps its own weights, and without weights it counts its time steps alike. This
  holds whether one solve or several realize the period, and whether or not the planning solve hands its plan down.
    - It stands for the time that it holds and the time that the solves below it (those that it contains, at any depth) realize. Its
      limits for the period, such as `co2_max_annual`, are what the earlier solves left for that time.
    - When it holds only a sample of the time steps, give its timeset `timeset_weights` that say how much of the year each step stands for: two
      time steps that stand for 2 and 6 hours get the weights 2 and 6.
    - FlexTool cannot know that a sample stands for time that no solve below it realizes. After an earlier part of the period, its limits are then
      not exact: let the planning solve contain the solves that realize the time it stands for, or hold all of that time.
    - With `co2_max_nested_method` *cap_from_upper_level*, a planning solve whose weights differ from those of the solves below it can leave the
      rolls too little CO2 inside the period, although the limit holds. Give both the same weights.
- The exception is a stage of a market design that fixes decisions for the later stages (`fixes`): it takes the weights of the solves that
  realize the period, also when it has weights of its own, because its decisions are fixed hour by hour.
- A planning solve with `representative_period_weights`, or above solves with them, counts only its own time steps.
- If one of the solves has `representative_period_weights` and another has unequal `timeset_weights` for the same time steps,
  the run stops with an error, because these time steps have no common weight.

The yearly results of a period (energy, costs and CO2 a year, and *Time in use in years* in `summary_solve.csv`) count the time of the
solves that dispatch it, whatever time a planning solve holds. If several solves dispatch parts of the period, this is the time that they realize
together. If one solve does, it is all the time that this solve has of the period. So the yearly results are too small when that solve realizes
only a part of its own time, for example with a `rolling_duration` of 6 of its 8 hours: 65,700 MWh a year instead of 87,600. Give such a solve a
timeset with only the time that it realizes. A period that no solve dispatches has the length that it has in the solve that realizes its
investments.

## How to make an LP investment and a detailed dispatch check

Representative periods (`representative_period_weights`, the `*_blended_weights` storage binding methods,
`representative_period_storage_window`, `use_for_representative_periods`), the detail reduction of a solve
(`reduce_unit_detail_method`, `reduce_system_detail_method`) need the database
extension *complex solves* (`complex_solves`), which the example databases have (see
[Database extensions](../terminal_workflow.md#database-extensions)); the representative-periods tool installs it into
a database that lacks it.

Unit commitment (`startup_method` *integer*), min loads, ramps and reserves make an investment solve slow, and an
investment solve over many periods or a long sample may not finish at all. A common way out is to make the
investment solve an LP with less detail and then check the plan with a dispatch solve that has all the detail.

**Set up the two solves** as in [How to run solves in a sequence](#how-to-run-solves-in-a-sequence-investment-dispatch):
an investment solve that realizes the investments only (`realized_invest_periods`) and a dispatch solve that
realizes the operations (`realized_periods`). Then set on the investment solve:

- `reduce_unit_detail_method`: *online* (or *online_ramps* to also leave out ramp limits and ramp costs).

    The investment solve has no units online: no start-ups and start-up costs, no min load, no minimum up and down
    times. `min_load_efficiency` units run at their full-load efficiency, and `exclusive_mip` connections behave as
    *regular*. Use *integers* instead to keep the units online but make them continuous (linear unit
    commitment), which keeps start-up costs and min loads.

    If this solve keeps the reserves, a large_failure requirement that depends on the units online (`large_failure_method`
    *full_subunit_when_online* or *exact_subunit*) covers a full subunit whether the plant runs or not, and a plant that the solve itself builds as a whole (see [What fails](../reference/reserves.md#what-fails-in-a-large_failure-requirement)).

    This parameter does not touch connections that are built in [whole units](../reference/connections.md#capacity-in-whole-units)
    (`capacity_integrality_method` *integer*): the solve still builds whole lines, and is then an integer problem. That is the
    set-up for a transmission plan: whole lines without start-ups first, then the dispatch with those lines, start-ups and N-1 security.
    An example is *chain_whole* in [N-1 security and new lines](n_1_security.md#invest-first-then-check-with-a-detailed-dispatch). To make
    the solve an LP, set `reduce_network_detail_method` *whole_units* too: it then builds lines of any size.

- `reduce_system_detail_method`: *reserves* (or *reserves_inertia_non_synchronous* to also leave out the inertia and non-synchronous limits).

Leave them at *none* on the dispatch solve. The dispatch solve then commits the invested units with integer units
online, ramps and holds the reserves.

**An example to start from.** In *examples.sqlite*, the scenario `5weeks_invest_fullYear_dispatch_coal_wind` has
the investment solve `invest_1year_5weeks` (alternative *5weeks_only_invest*) and the dispatch solve
`y2020_fullYear_dispatch`. Give `coal_plant` `startup_method` *integer* (as the alternative *coal_min_load_MIP* does), and set the two
parameters on `invest_1year_5weeks`.

**What to check.** Read the investment solve's info line in the run log: it lists what was left out, for which
units and groups, and what that means for the detail that was kept (for example "the reserves of ... now come from
built capacity"). Then look at the dispatch solve's slack and penalty results (`slack__*` tables, the reserve
shortfall). A shortfall there means the plan does not hold with the detail the investment solve left out:
reserves in particular drive investment in flexible capacity, so an investment solve without them invests less
in it. Then add the detail back step by step (for example *integers* instead of *online*, or keep the reserves)
until the dispatch check passes.

**In the results** the investment solve realizes no operations, so the dispatch solve's tables are complete. If a
solve that realizes operations leaves a feature out, its cells of that feature are empty, not 0 (see
[Leaving out detail in a solve](../reference/entities_and_time.md#leaving-out-detail-in-a-solve)).

### Several milestones: representative-period investment, then a full-year dispatch of each

A multi-year plan often makes the investments on representative periods (a few sample weeks per milestone year)
and then checks each milestone with an hourly dispatch of the whole year (8760 h). FlexTool passes the investment
decisions of a period to the period of the same name in the solves that follow, so the dispatch solves see the
capacity built up to their milestone. There are two ways to set this up.

**Sequential: one dispatch solve per milestone.** List the solves in the `model` parameter `solves`, the
investment solve first: for example [*invest_rp*, *dispatch_2030*, *dispatch_2040*, *dispatch_2050*].

- The investment solve has every milestone in `invest_periods` and `realized_invest_periods`, the representative timeset of each milestone in `period_timeset`, and `years_represented` for each milestone. Leave `realized_periods` out.
- Each dispatch solve has one milestone in `period_timeset` (with the full-year timeset) and in `realized_periods`, and the same `years_represented` for it as the investment solve.

    A dispatch solve that realizes a later milestone gets the capacity invested in all the milestones up to it.
    One dispatch solve may also hold all the milestones, but its LP is then that many full years at once.

**Nested: the investment solve contains the dispatch solve.** Put only the investment solve in `model`
`solves` and give it `contains_solves`: *dispatch_solve*. The dispatch solve lists every milestone in
`period_timeset` (each with the full-year timeset) and in `realized_periods`, and it can be a rolling solve
(`solve_mode` *rolling_window*) so that each LP stays small. A storage solve can sit between the two for long-term
storage. With several investment solves (myopic investment, set with 2D maps of `invest_periods` and
`realized_invest_periods`), the same dispatch solve runs after each of them for the periods that investment solve
realized. See [How to use Nested Rolling window solves](#how-to-use-nested-rolling-window-solves-investments-and-long-term-storage).

**Long-term storage from the representative-period investment solve.** The investment solve can also hand the
level of its long-term storages straight to the rolling dispatch, without a storage solve between them: give it
`plans_to_lower_solve_periods` (the milestones it hands plans for) and give the storages a `*_blended_weights`
`storage_binding_method` and `storage_nested_method` *fix_quantity* or *follow_quantity*. The investment solve then builds a level plan of
each such storage on the full timeline of the period: the level its chain of base periods starts the period from,
and the level at every hour, rebuilt from the base period's chain level and the hours of its representative
periods. Each roll of the dispatch ends its horizon at the planned level of that hour (*fix_quantity*), or at least
there with each MWh below it priced by `storage_nested_shortfall_penalty` and never below the plan at the end of the
model (*follow_quantity*: the dispatch keeps what the representative periods cannot see, such as a cloudier week, and
pays for the energy it leaves out), and a roll that begins a period of a storage that closes on itself each period (*bind_within_period*) starts from the plan's start of the period (so does a period that begins later in a roll whose horizon ends inside it). A planned level above the capacity the dispatch has in that period is
clipped to it (warning W-0645). A stochastic investment solve hands the plan of the `realized: yes` branch of each
period; without one it stops with a configuration error. *fix_usage* and *fix_price* storages, and storages without a
`*_blended_weights` method, cannot follow a plan from representative periods: the investment solve stops before it
runs, naming them; use a storage solve between the two for those.

**Leave detail out of the investment solve.** Set `reduce_unit_detail_method` and `reduce_system_detail_method`
on the investment solve and keep the full detail in the dispatch solves, as in
[How to make an LP investment and a detailed dispatch check](#how-to-make-an-lp-investment-and-a-detailed-dispatch-check)
(the options are in [Leaving out detail in a solve](../reference/entities_and_time.md#leaving-out-detail-in-a-solve)).

**Choose the representative periods with care.** Hours the sample leaves out can be short of capacity in the
full-year dispatch. The sections below help:
[force-include adequacy-critical weeks](#how-to-force-include-adequacy-critical-weeks-in-representative-period-selection),
[cluster on net load](#how-to-cluster-representative-periods-on-net-load) and
[add an energy margin](#how-to-add-an-energy-margin-for-investment-adequacy). The investment solve does not see
the dispatch results: if a dispatch solve shows unserved energy or reserve shortfall, change the sample or the
margins and run again.

**Examples.** In *examples.sqlite*, `5weeks_invest_fullYear_dispatch_coal_wind` is the sequential set-up with one
milestone, and `multi_fullYear_battery_nested_multi_invest` is a nested set-up with four milestones, four investment
solves (each on the sample timeset of two milestones, the last of only *p2035*), a storage solve at 6 h steps and a rolling dispatch. To
run in seconds, these examples use short stand-ins: their *fullYear* timeset is 72 hours and *5weeks* is five
blocks of 4 hours. In a real model, the dispatch timeset covers the 8760 hours of the year and the sample holds
whole weeks.

## How to use a rolling window for a dispatch model

A rolling window can be used for example when a dispatch model gets too big to be solved on one go. It splits the problem into multiple consecutive smaller problems.

The rolling window solve splits the time dimension into overlapping parts and solves each one of them separately but in a sequence (and can therefore pass state information from the previous solve to the next one). For example, instead of a solving the full year in one go, you can split the year into six four-month long solves where each solve outputs only the first two months. The solves would therefore include the months:

- **Roll: Solve months -> Output months**
- 1: [1,2,3,4] -> [1,2]
- 2: [3,4,5,6] -> [3,4]
- 3: [5,6,7,8] -> [5,6]
- 4: [7,8,9,10] -> [7,8]
- 5: [9,10,11,12] ->[9,10]
- 6: [11,12] -> [11,12]

![Rolling](../img/concept/rolling.png)

The rolling solve could be setup also manually as described in [How to create a multi-year model](investment.md#how-to-create-a-multi-year-model) - just using shorter periods. 

However, this would be tedious if there are many solves. In a rolling window model, the user can set the `rolling_solve_jump` and `rolling_solve_horizon` parameters, which are expressed in hours. 

- `rolling_solve_horizon`: sets the length of the whole solve, in hours. In previous example 4 months (2880 hours). Horizon allows the model to see bit further in the future to improve the decision making for the period that will be output.

- `rolling_solve_jump`: sets the interval for the length of each 'jump' the model takes forward in reach roll. It is then both the interval of roll starting points and the length of the output for each roll. The `rolling_solve_jump` must be smaller than the `rolling_solve_horizon`. In the previous example the `rolling_solve_jump` would be 2 months (1440 hours).

In addition, the user can set the duration for how long the model will roll:

- `rolling_duration`: Optional (hours), the length of combined rolls. In the example, it could be set to 8640 hours which would divide evenly, or 8760 hours which means that the last roll will be shorter than the others. It is nicer to use `rolling_solve_jump` that is divisable with the `rolling_duration` to keep rolls even. If `rolling_duration` is not set, it defaults to rolling through the whole timeline (0 is an input error).

When using rolling window solve, you are solving the model with less information. Therefore, the results will be less optimal since the model will not have the full information at once. It is therefore important to know how this could affect the results and what things to consider when implementing a rolling window model. It will have an impact on time dependant parts of the model: for example, storages or cumulative flow constraints. If the model can see only a few months to the future, it can't see how much energy needs to be stored after that. 

Investments should not be used with this free rolling solve (`solve_mode`: *rolling_window*) as investments should only be done at the start of the periods. *Both the long-term storage and the investments can be taken into account with nested rolling solves that have a separate how-to*.

Short term storages also are operated less optimally in a rolling window model. There is a positive side to this as well, since perfect foresight linear optimization models are 'too optimal'. They don't reflect the forecast errors present in real life. So, a rolling window model might operate a bit more *realistically* than a *single_solve* model. A *single_solve* model can consider things happening far in the future when setting the storage level at present, even though in reality that information is not available. So, the total cost of a *rolling_window* model should always be higher than the total cost from a complete *single_solve* model that has perfect information.

To set a dispatch rolling window model you need to set the entity `solve` parameters:

- `solve_mode`: *rolling_window*
- `rolling_solve_jump`: Hours, the desired length of the solve interval
- `rolling_solve_horizon`: Hours, the desired length of each roll solve
- `rolling_duration`: (Optional) Hours, the length of the combined outputs. If not set, the whole timeline is used.

Considerations on the rolling times:

- The `rolling_solve_jump` and `rolling_solve_horizon` must be large enough to make the model faster. If too small intervals are used, the creation of solves and moving data from solve to another might take too much time.
- If you are not using 1-hour timesteps, preferably use multiples of the timestep you are using as the `rolling_solve_jump` and `rolling_solve_horizon`. The steps included in each solve are calculated by summing the step durations until they are larger or equal to the hours given. So, if multiples are not used, the rolls might not be exactly the same size.
- The model can roll over timeset and period jumps, which might cause some issues if storage constraints are used. Using timeset length or its multiples is therefore recommended. For example, the `rolling_solve_jump` could be a half of a timeset and the `rolling_solve_horizon` whole timeset or `rolling_solve_jump` a timeset and `rolling_solve_horizon` three timesets. Of course, when running e.g. a full year dispatch, there is only one timeset of 8760 hours, which makes the choices more simple.

Considerations on storage parameters:

- `storage_solve_horizon_method` *use_reference_value* or *use_reference_price* are the preferred means to bind storage values. They can be used together with the `storage_start_end_method`: *fix_start*, which would then set the initial storage state. These methods bind either the storage value or the storage price at the end of *horizon* (not the end of *jump*). This allows the storage to use the part of the horizon that is not output to improve the behaviour of the storage in the part that is output (as defined by `rolling_solve_horizon` and `rolling_solve_jump`). 
- `bind_within_period` closes its period over the rolls, the way `bind_within_solve` closes the solve (below). A period that begins in a roll cycles within its part in that roll. A roll that starts inside a period that an earlier roll began continues it from the storage level realised by the previous roll and ends its part at least at that level; the roll or rolls that hold the last step of the period end it at the level it started from. A rolling solve uses `bind_within_timeblock` as `bind_within_period` (each period of a rolling solve is one continuous timeblock: a rolling solve over a timeline with gaps, such as sampled weeks, is a configuration error). A `rolling_solve_jump` of whole periods (or their multiples) keeps every roll on whole periods, which is still recommended: the start of a period is chosen by the roll that begins it, which sees only its own horizon, so a later roll may need the node's penalty slack to return to it.
- `bind_intraperiod_blocks` loops the blocks of a period only in the rolls that hold the whole period. In a period that a roll holds only in part, the blocks chain forward and the storage level is carried from roll to roll, as for `bind_forward_only`, but the period still closes: the roll or rolls that hold its last step end it at the level it started from, and the other rolls end their part at least at the level they started from. The blocks of a roll also end at the end of its realized part. Use a `rolling_solve_jump` of a whole number of periods to keep every realized period looping (otherwise a warning is given).
- A rolling solve on representative periods stops with a configuration error: the base-period chain of the representative-period variants (`bind_within_solve_blended_weights`, `bind_within_period_blended_weights`, `bind_forward_only_blended_weights`) spans the whole period and cannot be cut into rolls. Solve the representative periods in a single solve (e.g. the investment solve) and roll a separate solve over a timeset without `representative_period_weights`; there the variants act as their plain methods.
- `storage_start_end_method` can be used to set the first timestep of the first roll and/or the last timestep of the entire model (in conjunction with `storage_state_start` and `storage_state_end`); the end value applies in every roll whose horizon contains the model's last timestep (usually the last roll only). Every later roll starts from the storage state realised by the previous roll. It is meant for simple models: `storage_state_reference_value` with `storage_solve_horizon_method` *use_reference_value* is usually the better choice.
- `bind_within_solve` closes the cycle over the whole rolling solve, not over each roll. The first roll cycles on itself (its end is its start; `fix_start` pins that level). Every later roll continues from the storage level realised by the previous roll and ends its horizon at least at the level it started from, so the look-ahead does not empty the storage. The roll or rolls whose horizon reaches the last step of the solve end at the level the first roll started from: the solve returns the energy it took. `bind_within_solve_blended_weights` does the same in a rolling solve without representative periods. `storage_solve_horizon_method` *use_reference_value* is not used for these nodes (their end is tied to their start).
- `bind_forward_only` with a free start (`fix_nothing`) gets the matching end over the rolls: the first roll ends its horizon at least at the level it starts from, and the rolls reaching the end of the model end at least at the level the model started the node from (also in a later rolling solve of a sequence, and in a later instance of a nested rolling solve), so the run cannot start full and end empty.

    A long-duration store whose level drifts during the year may not reach the closing level within the last roll's horizon; it then uses the node's penalty slack. Such stores need a storage solve above the dispatch (see the nested solves below).

## How to simulate day-ahead, intraday and real-time markets

A **market design** (extension *complex solves*) runs several stages on one clock. Each stage is a rolling solve that
decides at its own times with its own horizon, and fixes some decisions for the later stages; the last stage, the
realization, dispatches the system with everything the earlier stages fixed. A typical design is a day-ahead stage
that commits the thermal units, an intraday stage that schedules the hydro power, and a real-time stage. The
parameters are in [Entities and time](../reference/entities_and_time.md) (market stage parameters).

**The clock.** All times are hours from the first time step of the design solve, counted over its periods. An offset of
12 hours means 12:00 only if the timeline starts at midnight; FlexTool does not read time stamps. At each clock time
the stages that decide then run in the order of `market_stages`; every roll starts from the realized state (storage
levels, units online, ramps, minimum up and down times as the realization left them).

**A worked example** (8 one-hour time steps; the same model runs in the tests, `tests/engine/test_market_outputs.py`).
`coal` 100 MW at 10 CUR/MWh (one integer unit, `min_load` 0.5), `gas` 100 MW at 30 CUR/MWh, a hydro plant `hydro`
100 MW with a 50 MWh reservoir that is full at the start, node `elec` with `penalty_up` 10 000 CUR/MWh. Demand: 30, 20,
120, 260, 20, 20, 120, 120 MW. Groups: `thermal` = {coal} (`group__unit`), `hydro` = {hydro}.

| solve | parameter | value |
|---|---|---|
| `market` | `solve_mode` / `market_stages` | `market_design` / [`da`, `id`, `rt`] |
| `da` | `rolling_solve_jump` / `rolling_solve_horizon` | 8 / 8 |
| `da` | `fixes` | `online` → `thermal` |
| `id` | `rolling_solve_jump` / `rolling_solve_horizon` / `lead_time` / `fixing_duration` | 4 / 6 / 1 / 4 |
| `id` | `fixes` | `flow` → `hydro` |
| `id`, `rt` | `reduce_unit_detail_method` | `integers` |
| `rt` | `rolling_solve_jump` / `rolling_solve_horizon` | 1 / 1 |

Each solve also needs its `period_timeset` and `realized_periods`, as any solve; only `market` is in `model.solves`.

- *Day-ahead* (`da`) decides once at hour 0 for the 8 hours: coal runs where the demand reaches its minimum load,
  online 0, 0, 1, 1, 0, 0, 1, 1. These units online hold in every later roll.
- *Intraday* (`id`) decides at hours 0 and 4; each decision fixes the hydro flow from one hour later for 4 hours. At
  hour 0 the reservoir is full and the whole 50 MWh goes to hour 4, where the system is short (260 − 100 − 100 MW):
  hydro 0, 0, 50, 0 for time steps 2 to 5. At hour 4 the reservoir is empty: hydro 0 for steps 6 to 8.
- *Real time* (`rt`) dispatches each hour. At hour 0 nothing fixes the hydro yet, and the myopic real-time roll serves
  the 30 MW with free hydro: 20 MWh are left. At hour 3 the intraday fix of 50 MW is more than the reservoir holds: it
  is lowered to 20 MW (note W-0599 in the run log) and 40 MW are short.

The day-ahead stage keeps the units online integer. Its prices are those with the coal unit on or off as it decided
([Prices of a solve with integers](../results.md#prices-of-a-solve-with-integers)). The later stages hold the commitment fixed, so they leave
out the integers (`reduce_unit_detail_method` *integers*), which makes them faster.

**Results.** The realization's results are the run's results. The stages add the tables of
[Market stages](../results.md#market-stages):

- `market_online__dt`: `da`'s coal online, 0, 0, 1, 1, 0, 0, 1, 1; `market_flow__dt`: `id`'s hydro flow;
- `market_prices__dt` (CUR/MWh): `da` 30, 30, 30, 10 000, 30, 30, 30, 30; `id` 30, 30, 10 000, 30 | 30, 30, 30 (steps 2–8: gas sets the price, the shortage at
  step 4); `rt` 0, 30, 30, 10 000, 30, 30, 30, 30 (free hydro at step 1);
- `market_imbalance_flow__dt`: hydro −30 MW at step 4 (20 MW realized − 50 MW fixed), 0 elsewhere.

The price of a later stage is the cost of re-dispatching the system with what the earlier stages fixed, not an
imbalance price: FlexTool has no deviation costs or imbalance settlement.

Things to check when setting up a design:

- The decision intervals must nest (a slower stage's jump is a whole multiple of a faster one's), a stage's horizon
  must cover its lead time plus its fixing duration, and the realization fixes everything and has no lead time.
- Keep the units whose output depends on the weather (wind, solar) out of the `fixes` groups, or a later stage with a
  newer forecast lowers their fixes (W-0599).
- A fix a later stage cannot hold even after lowering costs the penalty of the node (or of the reserve) it feeds; the
  cost tables show it as *flow fix slack penalty* / *reserve fix slack penalty* and the run log lists it (W-0700,
  W-0701).
- A stage may be stochastic (`stochastic_branches` with `dispatch_realization_method` *within_solve*); see
  [Stochastics](stochastics.md).

## How to use Nested Rolling window solves (investments and long-term storage)

The basic rolling solve can have problems in dealing with long term storage and with investments. If the model only sees a few weeks to the future, it really can't see how much energy should be stored in long term storages. Problems with investments can also be serious: If the first roll is really windy, the model would overinvest in wind power that is not profitable in the later rolls. Similarly, if the model is allowed to retire capacity, it might retire something that is actually needed in the later rolls. 

Nested solve sequences can first solve the investments and long-term storage levels and pass them to the dispatch solve. Both storage solve and dispatch solve can be rolling solves. The dispatch solves can then send the end storage values to the investment and long-term storage solves as start values to reduce the error of these solves.

When to use nested solves?

- Dispatch model is taking too long to solve, but simple rolling window solve would not represent the long-term storages correctly. (Nesting without the investment solve)
- Investment model takes too long to solve, even with manual rolling [How to create a multi-year model](investment.md#how-to-create-a-multi-year-model). With nesting you can have smaller rolls for dispatch solve than the investment solve. (Nesting without the storage solve)
- Investment model takes too long and you have long term storages to consider. (Three level nesting, graph below)

![Nested graph](../img/concept/nested_graph.png)

However, the obvious issue is that investment and storage solves cannot be solved using the old complete solve as it wouldn't make the solve time any shorter. Therefore, we need to decrease the information for investment and storage solves as well. There are a few options for this:

1. Use lower resolution (longer timesteps). This can work quite well for a long-term storage.
2. Use representative periods from the full timeline when performing investments. There is a large body of literature and methods on how to pick the representative weeks.
3. Split the investment timeline (myopic investments) by manually creating a solve sequence for the investment solves like in: [How to create a multi-year model](investment.md#how-to-create-a-multi-year-model) section. This can be combined with the first or second option. 

Each of these have their pros and cons:

- Using the lower resolution can speed-up the model considerably, but it also means that everything that happens faster than the new timestep duration will be lost as the timestep varying parameters are averaged or summed for the new timestep. For example, consider a model with investment options to solar and storage. If the step duration is changed to 24 hours, the model won't invest in enough storage to mitigate the diurnal variation in PV. When these investments are then passed to the dispatch solve, the invested portfolio will have trouble meeting the demand.
- Using the sample can be effective if the sample is chosen well, but all the needs that are not in these samples are not included. The speed is heavily dependent on the number and size of those samples.
- Splitting the investment timeline for multi-year models can be seen as a relatively realistic approach, since investment decisions would have a lot of uncertainty in the longer time frame anyway.

The investment decisions with less information are always less optimal than with complete solves. Therefore, when they are passed to the dispatch solve, it will in some cases cause penalties in the results when the invested portfolio is not sufficient to meet the demand at all times.

The long term storage solve can be implemented using a lower resolution solve. The storage state behaviour from the storage solve is used as a target for the dispatch solve. There are four options for doing this: 

- *fix_quantity* creates a constraint that forces the end storage state to be the same as in the storage solve at this timestep: at the end of the dispatch horizon and at the end of every period the dispatch solve holds (a single dispatch over several years is fixed at the end of each year).
- *follow_quantity* asks for at least the storage solve's level at the end of each dispatch horizon: each MWh below it costs `storage_nested_shortfall_penalty` (empty: half the `penalty_up` of the storage's node), and the level is never below the plan at the end of the model (and, for a storage bound over periods, at the end of each period). The dispatch can keep more energy than the storage solve planned, for example for a week the storage solve's coarser view does not see.
- *fix_usage* does the same but not taking into account the inflow or slacks. Forces the summed usage of the storage during the dispatch solve to be the same as during the same time span in the storage solve. This avoids infeasibilities when modelling inflow stochastics in comparison to the *fix_quantity*. In a rolling dispatch the usage is counted from the start of the period: each roll may use what the storage solve planned up to the end of its horizon less what the earlier rolls already used, so the realised rolls together use no more than the storage solve planned (a storage-solve step that the horizon cuts counts pro rata). A roll whose horizon reaches into the next period is capped in each period it holds: up to the end of the earlier period, and up to its horizon end in the last one. A dispatch solve that is not rolling and holds several periods is capped in each of them by the storage solve's usage in that period.

Where a dispatch horizon ends inside a step of the storage solve, *fix_quantity* takes the storage solve's level interpolated at that moment (its level changes linearly within its step) and *fix_price* the price of that step.
- *fix_price* takes the storage's state price (`price_t` of its node, the value of one more MWh of stored energy) from the storage solve at the end timestep of the dispatch solve and uses it in the objective function to give a value to the stored energy at the end of the horizon. It carries no level, so the dispatch starts from the level realised before it, not from the storage solve's level. A storage solve with integers has such prices too, when HiGHS solves it ([Prices of a solve with integers](../results.md#prices-of-a-solve-with-integers)); a storage solve without prices hands on none (warning W-0669).

The `rolling_solve_jump` and `rolling_solve_horizon` in the storage solve have to be longer than in the dispatch solve. You can set which storages are included as "long term storages" whose value will be transferred to the dispatch solve.

To create a nested solve sequence, you need two or three `solve` entities. Either the investment solve or the storage solve can be left out. When using nested solve sequence, the sequence is not set with the `model`: `solves` parameter. Only the topmost solve is put there. Instead, the nested levels are set by the `solve` parameter `contains_solves`: *solve_name*. The investment solve is always on the top followed by the storage solve and dispatch solve:

- *investment_solve* `solve` parameter `contains_solves`: *storage_solve_name* 
- *storage_solve* `solve` parameter `contains_solves`: *dispatch_solve_name*

Which solve can contain which (`solve_mode`):

- **A *rolling_window* solve in a *rolling_window* solve**, over as many levels as you need. Each roll of the containing solve realizes a part of the time: its `rolling_solve_jump`, or less where `rolling_duration` or the end of the timeline cuts the roll. The contained solve rolls over that part, and its horizons end there at the latest. Its rolls continue from each other also from one part to the next: storage levels, units online, ramps, and minimum up and down times.
- **Either kind in a *single_solve***. The contained solve covers the whole periods that the containing solve realizes or hands down.
- **Not a *single_solve* in a *rolling_window* solve that has several rolls**: it would run again in each roll, each time over whole periods, and replace its own results. FlexTool stops with an error that names the two solves. Give the contained solve `solve_mode` *rolling_window*, or make the containing solve a *single_solve*.
- **One dispatch solve in several storage solves** that follow each other in `model`: `solves`: let each storage solve have periods of its own. They can also overlap by whole periods, in the order of time (p1 and p2, then p2 and p3): a *rolling_window* dispatch then runs over the shared period only below the later storage solve, continuing from the period before it. Below the earlier one it is left out, as its results would be replaced, and the log says so (*Not solved: …*). An earlier storage solve that is a *single_solve* still plans all its periods; of a *rolling_window* one, the rolls that contain only such dispatch are left out too. A dispatch that has a realization solve (`dispatch_realization_method`) is never left out. Every period that an earlier storage solve has after the shared one has to be in a later storage solve too. With a different dispatch solve in each storage solve, the earlier dispatch also runs over the shared period when it has a period after it that no later solve dispatches; with `storage_nested_method` *fix_usage* its rolls in the shared period can then be without a solution: use *fix_quantity*, or one storage solve over all the periods. Storage solves can also each have a part of the time of a period, without an overlap, when the storage solves and the dispatch solve are all *rolling_window* solves. In other cases the dispatch of one time would not continue from the results before it, and FlexTool stops with an error.

A rolling solve can contain one solve only. The timeset of the containing solve must cover the time of the contained solve; its time steps can be longer. Time that a rolling containing solve does not have is not dispatched, and the results lack it. The same holds for a period that no containing solve realizes or hands down. The log and the row of the run in Executed scenarios then say so ([W-0560](../reference/warnings.md#w-0560)).

To create a storage solve:

- `solve` parameter `plans_to_lower_solve_periods`: Array of periods for which the storage solve hands its plans (the planned storage levels) to the dispatch solve it contains. Should be the same as `realized_periods` for the dispatch solve. A contained solve with none of these periods runs without a plan, if the storage solve holds its periods (note W-0565); if it does not, the run stops with an error. (Called `fix_storage_periods` before FlexTool 4.8.0.)
- `storage` parameter `storage_nested_method`: *fix_quantity*, *follow_quantity*, *fix_price* or *fix_usage* (called `storage_nested_fix_method` before FlexTool 4.8.0)
- `group` parameter `co2_max_nested_method`: *cap_from_upper_level* (optional) for a group with `co2_max_annual` or `co2_max_cumulative`: the storage solve then also hands its planned CO2 emissions for the periods of `plans_to_lower_solve_periods`, and each roll of the dispatch solve may emit what the storage solve planned up to the roll's horizon end, plus the storage solve's unused allowance spread by hours, minus what earlier rolls of the dispatch solve emitted. Without it (*evenly_over_time*) each roll gets the limit evenly by hours, which can leave the dispatch short of budget in the season when most emissions fall. A storage solve on representative periods, or a rolling one, cannot hand a CO2 plan.

To create an investment_solve:

- `solve` parameter `invest_periods`: Array of periods where the model can invest.
- `solve` parameter `realized_invest_periods`: Array of periods where the model will realize investment decisions to the lower solves and results.
- `solve` parameter `realized_periods`: Should not be used in this solve! You don't want the dispatch results from this solve, but from the dispatch solve.

In addition, the rolling dispatch solve should be created as in [How to use a rolling window for a dispatch model](#how-to-use-a-rolling-window-for-a-dispatch-model). To set a dispatch rolling window model you need to set the entity `solve` parameters:

- `solve_mode`: *rolling_window*
- `rolling_solve_jump`: Hours, the desired length of the solve interval
- `rolling_solve_horizon`: Hours, the desired length of each roll solve
- `rolling_duration`: (Optional) Hours, the length of the combined outputs. If not set, the whole timeline is used. Set it on the storage solve when that rolls: the dispatch solve then stops with it, and its own `rolling_duration` is not used.
- `realized_periods`: Array of periods that are realized

The other model parameters apply to *all* of the solves. Therefore, the considerations of the storage value binding that were discussed in the [How to use a rolling window for a dispatch model](#how-to-use-a-rolling-window-for-a-dispatch-model) should be taken into account here as well.

- Storage levels can be fixed with `storage_solve_horizon_method`: *use_reference_value* or *use_reference_price*, these will fix the end of each horizon not each jump.
- `storage_start_end_method` fixes the start of each solve level (the first step of the first roll) and/or the end of the entire model. The end value applies to the last timestep of the model in every solve whose horizon contains it: the investment, storage and dispatch solves when each of them reaches the end of the model, but not a solve (or roll) that ends earlier. It is meant for simple models: in nested solves `storage_state_reference_value` with `storage_solve_horizon_method` *use_reference_value* is usually the better choice. The start applies where a level appears for the first time, except for a node whose end the upper solve fixes (`storage_nested_method`) when the lower level chains it forward: it starts from the level the upper solve planned for that moment (`fix_start` still applies when the level starts with the model, as it is the same value). A storage the upper solve fixes with *fix_quantity*, *follow_quantity* or *fix_usage* also starts from the upper solve's planned level where that plan restarts, even when it carries a level from an earlier solve: at the start of each period for *bind_within_period* (also *bind_within_period_blended_weights* and, in a rolling solve, *bind_within_timeblock*) and at the start of the upper solve for *bind_within_solve* (also *bind_within_solve_blended_weights*) in a rolling solve; a period that begins inside a roll after its first period, in a roll whose horizon ends inside that period, starts from the plan too. With one storage solve per period, the dispatch of a later period thus starts from its own storage solve's plan, not from the level the previous period's dispatch ended at, and closes its year on that plan (note W-0651 names a storage whose level steps there). A *bind_forward_only* storage keeps the carried level: its upper solve continued from the same level. *fix_price* hands a price, not a level, so the lower solve keeps the carried start. Every later solve or roll of a level (also the first dispatch roll under a later storage roll, and the next investment or storage solve of a split investment timeline) starts from the latest storage state realised before it at that level or below (usually by the dispatch solve). The upper solves only fix the end of a lower solve's horizon (`storage_nested_method`). At the model's last timestep in a lower-level solve, an upper-level *fix_quantity* or *fix_usage* overrides `storage_state_end`; a *fix_price* only values that end, so `storage_state_end` still applies.
- In an investment solve on representative periods (a `*_blended_weights` `storage_binding_method`), `storage_state_start`, `storage_state_end` and `storage_state_reference_value` set the stored level where the storage's base-period chain starts and ends (the chronological level), not a state inside the first or last representative block. A *bind_forward_only_blended_weights* chain starts within the storage capacity, and when the solve decides its start (a free start, or `fix_start` on storage the solve can invest in) it ends at least at that start: the investment solve cannot buy storage for the energy it starts with and replace production by it. *bind_within_solve_blended_weights* closes the chain on itself; with `fix_start` the cycle is held at the start share. A forward chain without representative periods gets the same matching end in a solve that holds both the start of the model and its last step.
- In a solve on representative periods, plain *bind_within_solve*, *bind_within_period* and *bind_intraperiod_blocks* move the storage level from one representative period to the next without their weights, with a warning. That is reasonable when the representative periods have equal weights or the timing of the storage's inflows does not matter (e.g. pumped hydro, a large heat storage); the *_blended_weights* methods weight the transfer. Plain *bind_forward_only* (also the default) stops the run with a configuration error there: choose a *_blended_weights* method or *bind_within_timeblock*.
- In most cases the `storage_binding_method` should be left as *bind_forward_only*
- In a rolling dispatch solve `bind_within_timeblock` is used as `bind_within_period` (it binds within the roll per period). Use timeblocks for investment and storage solves (sampled weeks or representative periods); in nested sequences let the rolling dispatch below them carry the level. 
- Do not use `bind_within_period` if you are not using full periods or its multiples as the `rolling_solve_jump` in the dispatch model, otherwise you might cause an infeasible problem. 
- `bind_within_solve` in a rolling dispatch solve continues from roll to roll and closes over the solve (see the rolling notes above). Where the storage solve fixes the end of a roll's horizon with *fix_quantity* or *fix_usage*, that target replaces the roll's end condition, and the first roll starts from `fix_start` or, without it, from the storage solve's level at that moment. A *fix_price* values the end of each roll and keeps the closure at the end of the solve.

The recommended storage parameters with nested solves are:

- `storage_start_end_method`: *fix_start*
- `storage_solve_horizon_method`: *use_reference_value*, with `storage_nested_method`: *fix_quantity*
- `storage_state_start` and `storage_state_reference_value`: use the same value

This way the start and end states of the system are the same. Each end of the horizon (not the output) has that value as well, which keeps the model from emptying the storages at the end of the roll. In the dispatch solve, the fixed storage value from the storage solve overrides the horizon end value if a conflict exist. 

How to create the three lower information solve types for investment and storage solves discussed above?

To create a lower resolution (longer timesteps) solve:

- Make a new `timeset`, but use the same `timeline` and `timeset_duration` for it as with the high resolution solve
- In the `solve` use this new `timeset` in the `period_timeset`
- Set `solve` parameter `new_stepduration`: Hours

The model will create a new timeline for this solve with the `new_stepduration`. Each time series gets one value per new time step, by a rule that depends on the parameter (see [`new_stepduration` in the reference](../reference/entities_and_time.md)): `inflow` and `energy_margin_adder` are summed over the time steps that form each new time step (a constant counts once per time step it combines); prices, costs, limits, availability, `min_load`, penalties, reservations, `self_discharge_loss`, weights and profiles are averaged over them, weighted by their durations; `efficiency` and `efficiency_at_min_load` take the mean of 1/efficiency (exact fuel use at a constant flow); `storage_state_reference_value` takes the value at the new step's end. Stochastic (branch) time series are combined the same way, branch by branch. `peak_inflow` stays per time step of the timeline: `scale_to_annual_and_peak_flow` scales each time step of the timeline as without `new_stepduration` and a new time step gets their sum, so the peak is matched by the timeline's time step, not by the average of a new time step. The `new_stepduration` must be a whole multiple of the timeline's time steps; on a timeline with time steps of different lengths every new time step must end where a time step of the timeline ends. FlexTool stops with an error otherwise. Steps are aggregated from the start of each block of the `timeset_duration`; if a block is not a multiple of the `new_stepduration` its last timestep will be shorter than the rest. A gap between two blocks stays a gap, so storage, ramps and on-line status treat the blocks as they do without `new_stepduration`. When several timesets of the solve share a timeline (e.g. one timeset per period), each period keeps its own timesteps; if a block of one timeset starts or ends inside a timestep of another timeset's block, that timestep is cut there (a warning names both timesets). A timeset used by a solve with `new_stepduration` cannot also be used by a solve without it, or by a solve with a different `new_stepduration`: give such solves their own timesets.

In *examples.sqlite* the storage solve *storage_fullYear_6h* has `new_stepduration` 6 and uses the timeset *fullYear_6h*, which has the same timeline and `timeset_duration` (72 hours, a short stand-in for 8760) as *fullYear*:

![New step duration](../img/concept/new_stepduration.png)

Some nodes can also be balanced at a coarser step than the rest of the solve: put them in a `group` with its own `new_stepduration` (e.g. hydrogen and its storage at 24 h while electricity stays hourly). Each node of the group is balanced once per coarse step, summing its flows over the step, and a storage node of the group keeps one state per coarse step. A unit or connection with a node outside the group keeps the solve's time step: an electrolyser between an hourly electricity node and a daily hydrogen node uses electricity in every hour it produces hydrogen. A unit or connection whose nodes are all coarse (e.g. a hydrogen liquefier or a hydrogen pipeline between daily nodes) has one flow per coarse step, which makes the model smaller. Its limits (capacity, availability, profiles, efficiency) apply to their average over the step, and ramp limits apply between coarse steps. The result is the same as with hourly flows when at most one limit of each flow varies within the step and its cost and efficiency do not; otherwise it can differ a little. A unit with online variables between coarse nodes decides its units online, start-ups and shut-downs once per coarse step, and its minimum up and down times count whole coarse steps; with ramp limits, its start-up and shut-down capacity reduction uses the coarse step (the average output over the whole step of a unit that starts at its start, ramping up from minimum load). A unit or connection between coarse nodes that provides reserves holds one reserve per coarse step: its reserve limits apply to the average over the step (with the average availability or profile), its reserve ramp room is the smallest of the step's time steps, and the reserve requirement is still checked at every time step of the solve, so it must be met by the step's one reserve in each of them. Nodes of a coarse group can be in reserve groups. An `exclusive_mip` connection between coarse nodes chooses its direction once per coarse step, and DC power-flow lines between coarse nodes have one flow per coarse step (with one voltage angle per coarse step at the nodes of a DC network whose lines are all coarse; a DC network with an hourly line keeps every angle hourly). Rows that combine several units and connections — capacity margin, inertia and non-synchronous limits of a group, flow group instant limits, user constraints and DC power flow — are averaged over the coarse step when all their units and connections use it: they then see the step mean of demand, inflows, profiles and limits (a capacity margin on daily steps covers the mean net demand of the day, not its peak hour). A row that mixes coarse and hourly units or connections is still checked at every time step, with the coarse flows constant through their step. Only units and connections with a delay keep the solve's time step (and, in a Benders decomposition, flows that cross regions or live in the master; in a stochastic solve, those whose coarse step is tied between the forecasts over only part of it). An info line names the units and connections that keep the solve's step and the reason, and a database upgraded from an earlier FlexTool version prints a notice naming the coarse ones whose results can differ from hourly flows. Results are written at every time step: flows, units online and reserves hold the same value through the coarse step, and start-ups and shut-downs are written at the first time step of their coarse step. Listing a unit or connection in such a group has no effect on time resolution. The group step must be a multiple of the solve's time step.

Note that if the last timestep of the dispatch horizon is not in the storage solve timeline, it will use the last available timestep to fix the storage. This can happen at the end of the timeline when the dispatch solve with a lower step size can fit an extra step after the last time step of the storage solve.
Other reason might be that both dispatch and storage solves are aggregated with the `new_stepduration`. In that case, it is usually best to use values for the `new_stepduration` that are dividable.  

To create a sample solve with representative periods:

*examples.sqlite* contains a sample `timeset` *5weeks* (set in the alternative *init*) that stands for five sample weeks of the year. It is done with the `timeset` parameter `timeset_duration` where instead of choosing the whole timeline by setting the first timestep and the duration of whole timeline, you choose multiple starting points with smaller durations (counted in time steps). To run in seconds, the example's five blocks are 4 time steps (4 hours) long and start at *t0001*, *t0009*, *t0013*, *t0025* and *t0037*; in a real model each block would be a week (168 hours). The example for the *5weeks* is below.

![New step duration](../img/concept/5weeks.png)

To create an investment solve sequence, you have two options:

- Create manually a series of solves and set the `invest_periods` and `realized_invest_periods` individually for the solves. [How to create a multi-year model](investment.md#how-to-create-a-multi-year-model) has an example of this with the difference that here you use `realized_invest_periods` instead of `realized_periods` and that each of the higher level solves requires the `contains_solves` parameter. The investment solves can look ahead (`invest_periods` with more periods than `realized_invest_periods`, as in the examples below). A solve contained in a hand-written solve that realizes one period runs as `<contained solve>_<period>`, as with the 2D maps below, and the hand-written solves give the same results as the 2D maps.

If you have many splits, this option can get tedious and prone to mistakes.

The other option is to use only one investment `solve` entity:

- The `invest_periods` and `realized_invest_periods` should then be set with a 2D map where the first column tells the solve (you don't have to create separate `solve` entities for these) and the second column tells the period. To get a 2D map, choose the parameter type as *Map* and then right click the table and choose *Insert column after/before*. The value column does not matter. The model will generate these solves, with the periods given. Note that the solve names should match in both 2D-maps. Each generated solve is named `<solve>_<name in the first column>` and is the same solve as the one you would write by hand: it has every other parameter of the solve (of `stochastic_branches` only the rows of the periods it realizes, or, when it realizes none with forecasts, those of its first period with forecasts, see [Investing year by year under uncertainty](stochastics.md#investing-year-by-year-under-uncertainty-fan-realize-next-year); also `new_stepduration`, `dispatch_realization_method` and the solver settings), the timesets of its own periods, of a 1D period list only its own periods, and the `years_represented` of its own periods (like every solve, it discounts its costs from the start of the run). The generated solves run where the solve is in `model.solves`. A generated name must not be the name of another solve, and each period can be realized by one generated solve only (FlexTool stops with an error otherwise). When a solve (generated or written by hand) realizes one period of a solve it contains, that contained solve runs as `<contained solve>_<period>`, whatever the name in the first column.  

You can use the same lower level solve with each the investment solves as the lower level solves will exclude the periods that are not included in either of the upper level realized periods: `realized_invest_periods` or `plans_to_lower_solve_periods`. So, the lower level solve should have all the periods that it is used for in any the solves. A contained `single_solve` that shares more than one period with each of two containing solves keeps its name under both, so both runs would write one set of results: FlexTool stops with an error then. It also stops when two containing solves share a period with it, since it would run as `<solve>_<period>` in both. This also holds one level further down: a solve renamed to `<solve>_<period>` keeps all periods of its base solve, so a `single_solve` contained in it is not renamed per period; make that third-level solve a `rolling_window` solve (its rolls get their own names, as the dispatch solves of the examples below).

![2D_map](../img/concept/2d_map.png)


Note that the results of a nested rolling solve run are not fully optimal, because the information in the model is decreased. This is the price you pay for the speed. Therefore, the results should not be taken as they are, instead it is important to know how to interpret the results: What phenomena are missing? How will they affect the results? Where should extra investments go to satisfy the demand (the `group` parameter `capacity_margin_method`, with `capacity_margin_absolute` or `capacity_margin_relative`, can force extra investments)?

In the examples.sqlite there are four example scenarios related to this:

- *multi_fullYear_battery*: The four period single solve *invest_4Year_5weeks* (alternative *invest_allYears2_5weeks*), with coal, wind, battery storage with unlimited investment possibilities. It runs on the *5weeks* sample (`period_timeset`), not on the *fullYear* timeset, and realizes both the investments and the operations of the four periods. This is here as a reference for the nested solves.
- *multi_fullYear_battery_nested_24h_invest_one_solve*: This has the nested structure and the investment solve is done with 24h timesteps and storage solve 6h timesteps.
- *multi_fullYear_battery_nested_sample_invest_one_solve*: This has the investment solve as 5weeks sample but all the four periods are included in the same investment solve. Nested structure with 6h storage solve timesteps.
- *multi_fullYear_battery_nested_multi_invest*: This has split the investment to four solves, each with a two-period horizon on the 5weeks sample, except the last, which has only *p2035*. Nested structure with 6h storage solve timesteps.

The 24h timestep is clearly too long as it invests too little for storage and coal. A large upward penalty ensues.

The sample one solve invest also invests too little, as the largest demand-supply ratio weeks are not in the five week sample. However, the investments are spread more accurately.

The split sample investment run produces in this case similar results as the one solve sample run. This is not always the case! Here the only difference between the periods was linearly increased demand.

### How to force-include adequacy-critical weeks in representative-period selection

When a nested solve builds its investment stage on representative periods (see [How to use Nested Rolling window solves](#how-to-use-nested-rolling-window-solves-investments-and-long-term-storage)), those periods are picked by greedy convex-hull clustering, which optimises a whole-year approximation of the *shape* of the profiles and inflows. A sustained low-VRE / high-demand stress week can have an unremarkable within-period shape and so never get selected — the investment stage then never sees that week as a hard balance constraint and under-builds. Force-include fixes the *representation*: it injects the worst base period under an explicit net-load signal so the stress week becomes a hard row in the invest LP. This is complementary to the energy-margin lever below — force-include corrects *which* weeks the invest stage sees, whereas the energy margin applies a deliberate margin on top of whatever weeks are chosen.

The selection runs from the command line:

```bash
python -m flextool.representative_periods.preprocess <db_url> <scenario> <n_rp> <period_length> [options]
```

The selection writes the representative timeset into an alternative (`--alternative-name`, default from `n_rp` and `period_length`) and points the `period_timeset` of the scenario's investment solves (those with `invest_periods`) at it, so a full-year dispatch solve after the investment keeps its own timeset; `--solves s1,s2` names the solves instead (a scenario without an investment solve gets every solve repointed).  A rerun into the same alternative replaces what the earlier run wrote there.

The alternative has an effect only in a scenario that has it. These options put it there, in the same write as the selection:

- `--add-to-scenario` — put it on top of the scenario, so that its periods are the ones that are used, also when the scenario has it already.
- `--new-scenario NAME` — make a scenario `NAME` with the same alternatives and the new one on top; the scenario itself stays as it is.

When the scenario has the alternative already, and one of your own above it sets the same (`period_timeset` of these solves, or the values of the timeset), nothing is written and the message names it. Without these options the scenario stays as it is, and the command warns when it has the alternative but another one hides its periods. It also names the other scenarios that have the alternative, as they get the new periods too: give each scenario its own `--alternative-name` to keep them apart.

The force-include options (all off by default):

- `--force-highest-net-load` — force-include the base period with the greatest *sustained* net load (Flag B, energy-adequacy — the main fix; rewards a whole low-VRE / high-demand week rather than one spiky hour).
- `--force-peak-load` — force-include the base period with the highest *instantaneous* net load (Flag A, capacity-adequacy; noisier for energy-constrained systems).
- `--force-window N` — sub-window length in timesteps for the sustained score (default: the whole period).
- `--vg-weight W` — convex blend in [0,1] between the VG-shortfall term and the inflow-demand term of the net-load signal; the inflow term gets `1 - W` (default 0.5).
- `--region-groups G1,G2,…` — opt-in node-group demand-weighting of the VG term (see below).

The VG-shortfall term of the net-load signal has two weighting modes. By default it is the unweighted, system-coincident mean shortfall over all profile series — best for a simple system or when no node-group information is available. With `--region-groups G1,G2,…` each region's VG shortfall is instead weighted by that region's demand `D_r`, so a coincident trough in the high-demand regions dominates the selection. The mapping is derived structurally — profile→node via `unit__node__profile`, node→region via `group__node` membership, and `D_r` = the constant demand (a negative constant `inflow`, as a positive amount) summed over the region's member nodes — with no name conventions. Each named region group must therefore contain BOTH the VG (profile) nodes and the demand nodes of that region.

For example, on the H2_trade model:

```bash
python -m flextool.representative_periods.preprocess <db_url> y2050_rp 5 168 --force-highest-net-load --region-groups decomp_AUS,decomp_JAP,decomp_KOR
```

forces the low-VRE week starting 2050-10-15 (base period 41), which the unseeded hull ({3, 8, 22, 32, 39}) misses entirely, and the timeset is written as `hull_5rp_168h+f1`. Without `--region-groups` on this multi-region trade model the top-scoring week happens to already be a hull pick, so the timeset name is unchanged — a documented limitation of the unweighted signal on such systems; use `--region-groups` there.

Forced periods **seed** the greedy hull: they are guaranteed into the set as its initial vertices, and the clustering then fills the remaining slots to *complement* them (never re-selecting a period a forced extreme already represents). The total stays pinned at `n_rp` — a forced period consumes one of the `n_rp` slots, it never grows the set beyond `n_rp`. The `+f{n}` suffix counts the forced periods that displaced a clustered pick (i.e. that the unseeded hull would not have selected). With no `--force-*` flag the run is byte-identical to the pure-hull selection and keeps the plain `hull_{n_rp}rp_{period_length}h` timeset name, so force-include never overwrites the pure-hull timeset.

### How to cluster representative periods on net load

By default the greedy hull clusters on the *shape* of every normalized profile and inflow series. `--netload-clustering` instead clusters on a real-MW **net-load** signal — demand minus available VRE — so the selected periods are the ones the *net* demand actually stresses rather than the ones with the most distinctive individual profile shapes:

```bash
python -m flextool.representative_periods.preprocess <db_url> <scenario> <n_rp> <period_length> --netload-clustering [--vre-penetration P]
```

- `--netload-clustering` — cluster on `demand − Σ VRE·availability`. VRE is any generation unit whose `unit__node__profile` arc uses `profile_method = upper_limit` (the default). The iteration-0 VRE fleet is sized by a **demand-match** default (each aggregation unit's investable VRE is grown until its energy plus existing VRE energy covers the unit's demand energy). The timeset is written as `netload_{n_rp}rp_{period_length}h`.
- `--vre-penetration P` — scale the demand-match energy-share target (`1.0` = full-energy match; default `1.0`). Ignored without `--netload-clustering`.

**Per-group vs per-node granularity.** Set the `group.use_for_representative_periods` (`yes_no`) flag to `yes` on one or more region groups to sum each flagged group's member-node net load into a single regional signal; when no group carries the flag, each node is clustered as its own net-load signal. The `inflow` of a built-in storage counts in the groups of its node, in the node's unit: a storage in its own unit is converted with its `unit_conversion` (2 t of hydrogen taken in a step at 33.3 MWh/t is a demand of 66.6 MWh). The losses of the storage are not counted. The forced periods of the section above count it in the same way.

**Iterating on solved capacities.** The single-shot mode above sizes VRE with the demand-match default. To instead feed a solve's *realised* investments back into the selection, use the iteration driver, which reselects and re-solves until the representative set stabilises:

```bash
python -m flextool.representative_periods.netload_iterate <db_url> <scenario> --n-rp 5 --period-length 168 --iterations 3 [--keep-best]
```

Each iteration runs an invest-only solve and feeds its invested capacities into the next net-load selection; the loop stops early once the selected set stops changing. `--keep-best` additionally dispatches each mature iteration over the full year and keeps the representative set with the lowest full-year cost. Run `... netload_iterate --help` for the full flag list (`--invest-solves`, `--dispatch-solves`, `--vre-penetration`, `--work-dir`, `--output-location`, `--alternative-name`, `--warm-start`). The iteration puts its alternative on top of the scenario, as `--add-to-scenario` above, and does not start when one of your own above it sets the periods of the investment solves.

While it runs, the scenario also has the alternative `<alternative>_solves`, which chooses the solves of the moment. The iteration removes it at its end. When the iteration is killed, the alternative stays, and a run of the scenario solves only these solves: start the iteration again, which first removes it, or remove it yourself. If the iteration stops because it cannot tell such an alternative from one of yours, remove it or give yours another name.

Do not write to the database while the iteration runs: it waits at most 10 minutes for another program. Ctrl+C stops the iteration, also during such a wait: it then removes `<alternative>_solves`, for which it waits a few seconds when the database is in use, and says so when it could not. When the iteration ends early after its first solve (Ctrl+C, a failed solve, a database that stays in use), it saves what the iterations gave in `netload_reports/<result folder>/iterations_not_finished.csv` under the output location. The next iteration renames that file to `iterations_not_finished_previous.csv`, and one that finishes removes both.

### How to add an energy margin for investment adequacy

The energy margin parameters need the database extension *complex investments and retirements* (`complex_investments`), which the example databases have (see [Database extensions](../terminal_workflow.md#database-extensions)).

In a nested solve the investment stage is optimised over representative periods and the full-year dispatch is solved separately. The representative periods can be systematically optimistic about variable-renewable (VRE) availability: their average VRE availability tends to exceed the true annual average. The investment stage then under-builds, and the full-year dispatch has to cover the shortfall with large forced unserved-energy (upward-slack) penalties.

The energy-margin lever lets you de-rate a node's energy balance in the investment stage so that it builds enough capacity to meet the true demand under the true (lower) annual VRE availability. It is set per node with a method and one of two value parameters:

- `energy_margin_method` - *none* (default, off), *inflow_multiplier*, or *inflow_adder*.
- `energy_margin_multiplier` - the factor (default 1.0). When `energy_margin_method = inflow_multiplier`, the node's demand (inflow) is multiplied by this factor **in the investment solve only** — the dispatch solves always see the true demand. A value of 1.1 makes the investment stage build for about 10% more demand, so the real capacity is enough to meet the real demand under the true annual VRE. A value of 1.0 has no effect.
- `energy_margin_adder` - the extra demand in MWh per time step of the timeline (default 0.0). When `energy_margin_method = inflow_adder`, this many MWh of extra demand (negative inflow) is added to every time step at the node **in the investment solve only**; the dispatch solves always see the true demand. When the investment solve has `new_stepduration`, a solve step gets the sum over the time steps it combines, like `inflow`. A value of 0.0 has no effect.

For example, to build about 10% more into a demand node, set `energy_margin_method = inflow_multiplier` and `energy_margin_multiplier = 1.1` on that node.

The energy margin enters only the node balance. The reserve requirement, the non-synchronous limit and the capacity margin of a group follow the real demand; use `capacity_margin_method` (with `capacity_margin_absolute` or `capacity_margin_relative`) for a capacity surplus. Combined with a capacity margin, the energy margin does not lower or raise the capacity requirement: storage and imports count with the power they deliver at a step, also when it serves the energy margin's added demand, and firm output that serves it leaves the capacity margin unchanged.

Use `inflow_adder` as the additive alternative to the multiplier. Because the multiplier scales the node's *existing* demand, it is a no-op on a node whose native inflow is zero — a common shape for a bare adequacy / slack node that carries no demand series of its own. `inflow_adder` instead adds a fixed block of demand at the node: it deepens the node's demand where it already has inflow and, crucially, **creates** the demand where the node had none, adding the same MWh to every investment-stage time step (a constant adder; on a timeline of 24 h time steps a margin of 10 MW needs a value of 240), or placing per-period values if authored as a period map. Set `energy_margin_method = inflow_adder` and `energy_margin_adder = <MWh>` on the node to raise investment-stage adequacy headroom without touching dispatch demand.

The margin is extra demand for the investment decision only, not load: it does not raise reserve requirements (a reserve group's `increase_reserve_ratio` follows the un-margined demand).

The energy margin is a per-node lever for regions whose adequacy gap is driven by VRE optimism and can be closed by building more of an investable response (more VRE, storage, or imports). It cannot help a region whose VRE collapses to near zero during the stress period when the only investable response is more VRE that serves the same demand — those regions need firm capacity or imports instead.

It is complementary to the `capacity_margin_method` (see the [group reference](../reference/groups.md#the-capacity-margin)): `capacity_margin_method` targets peak-capacity adequacy (firm and VRE capacity above the demand at every time step), whereas the energy margin targets sustained-energy adequacy across the year.

### Peak memory in long rolling and nested chains

The cascade keeps several solves' worth of state alive in RAM at once — the LP and its solution while outputs and the hand-off to the next roll are written, the next roll's input data, and the parked Provider state from earlier sub-solves. On continental-scale rolling or nested chains this can push peak RSS into the 10-30 GB range. Two CLI knobs help when peak RSS is the bottleneck rather than wall time:

- `--save-memory` (or `FLEXTOOL_SAVE_MEMORY=1`) — after each LP is built, drops polar-high's polars/numpy LP source, writes the LP to a temp MPS file, and solves it in a separate HiGHS subprocess (via `cmd_solve_mps`) so the solver's working set lives outside the FlexTool address space. Frees ~5–10 GB on large models at a cost of ~30-60 s of file I/O per sub-solve. Also disables warm-LP reuse, so every sub-solve cold-rebuilds. Use when the machine OOMs, not as a default.
- `--presolve off` — HiGHS' presolve is the largest single contributor to peak RSS on highly-structured LPs (continental power grids, dense capacity-expansion). Turning it off slows the solve but can free several GB. Pair with `--save-memory` for the largest savings.

Both flags are documented in [Terminal / CLI](../terminal_workflow.md). The FlexTool GUI's side menu has a **Save memory** checkbox that passes `--save-memory` through to each scenario run.

## How to use representative-period clustering with scalar profiles

The representative-period preprocessor in `flextool/representative_periods/preprocess.py` builds its clustering matrix from time-varying `profile` and `node.inflow` series. Constant-valued (scalar) profiles and inflows are dropped from the clustering input: a constant series has zero variance and contributes no information to the period-similarity distance. The preprocessor prints a one-line note such as `Skipping 3 scalar profile(s) and 1 scalar inflow(s) — clustering only considers time-varying series.` so you can see exactly how many series were filtered out. There is nothing to configure: scalar profiles and inflows are still used by the model as constants, they just do not take part in choosing the representative periods.
