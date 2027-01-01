# Performance and solvers

## How to use CPLEX as the solver

CPLEX is an option for users with a CPLEX licence. Using CPLEX requires that you have installed the software, have a licence for it and have added it to PATH or to the environment where you are using the FlexTool, so that the tool can find the solver (see [CPLEX](../solvers/cplex.md)).

Set the **solve** parameter `solver` to *cplex*. FlexTool builds the LP in memory through polars + polar-high, writes it to an MPS file and runs the CPLEX [Interactive Optimizer](https://www.ibm.com/docs/en/icos/12.8.0.0?topic=cplex-interactive-optimizer) on it in a separate process. The files are in the `solve_data/subprocess/` folder of the work folder, named after the solve: the model (`.mps`), the commands given to CPLEX (`.script`), the CPLEX log (`.log`) and the solution (`.sol`).

Additional parameters:

- `solver_precommand` is not used. FlexTool 3 put it in front of the cplex call (for example to reserve a floating licence); FlexTool 4 never runs commands stored in a database, for safety, and warns when one is set (the parameter is kept only so that older databases still read). Use the solver's own licence server setup, or set a solver wrapper on your computer (never in a database) for a program that must run in front of CPLEX; see [Solver precommand](../solvers/index.md#solver-precommand-is-not-run) and [Running a solver through a wrapper](../solvers/index.md#running-a-solver-through-a-wrapper).
- `solver_arguments` is a map of CPLEX parameter names to values (for example `mip tolerances mipgap` → `0.001`, the names of the interactive optimizer's `set` command), set on top of the option file; a file or folder parameter takes only a plain file name there (see [What the database may set](../solvers/index.md#what-the-database-may-set)). See [Authoring `solver_arguments`](../solvers/index.md#authoring-solver_arguments-in-spine).

## How to make the Flextool run faster

The list below contains potential ways to decrease the run-time of FlexTool models.

External changes (results will remain the same):

- Keep both the input database and Flextool on the same drive. If the database is on a different drive, it can slow the process. Avoid network drives.
- Try to ensure that there is sufficient memory available by closing other programs that use lot of memory. Linear optimization problems can require lot of memory.
- Use as fast computer as available. Both faster processors and more processors can decrease computation time.

Model changes (results will remain the same):

- Disable outputs that you don't need. This will speed up the result processing. See: [How to enable/disable outputs](outputs.md#how-to-enabledisable-outputs)
- Switch off the scenario plots (png) when the result viewer is enough; it shows every plot from the results. To see where a run's time goes, phase by phase, use `flextool-time-runs`. See: [Check that exercises run fast enough](../terminal_workflow.md#check-that-exercises-run-fast-enough)
- When using HiGHS solver: presolve is on by default and parallel mode is off. To try parallel mode, set `parallel = on` in your solve's `solver_arguments` map or give HiGHS more threads (`--highs-threads` in the terminal; more than 1 turns parallel mode on). Keep HiGHS parallel off when executing multiple scenarios in parallel. See [HiGHS](../solvers/highs.md).
- Especially with MIP problems, consider using a commercial solver like CPLEX (license required). See: [How to use CPLEX as the solver](#how-to-use-cplex-as-the-solver). Only HiGHS gives [prices for a solve with integers](../results.md#prices-of-a-solve-with-integers).
- With [N-1 security](../reference/groups.md#n-1-security), keep the solve's `n_1_solve_method` at *automatic* (default). A large solve is then solved a few times with only the outages that matter, in a fraction of the time and memory of one solve with all of them. In a rolling solve most rolls need one solve only. With integer variables most of these solves are cheap ones, and the integer problem itself is often solved once: a day of the IEEE 118-node network with integer start-ups takes under three minutes at a gap of 0.2 %.

Model changes (results will be affected):

- Get rid of integer variables. Mixed integer programming can increase the solving time manyfold compared to the linear version especially if commercial solver is not available. This is about speed only: with HiGHS a solve with integers has prices too. MIP parameters are:
  - `transfer_method`: *exclusive_mip*, change to *regular*
  - `startup_method`: *integer*, change to *linear*
  - `large_failure_method` of a unit: *exact_subunit*, change to *full_subunit_when_online* (with *integer* start-ups) or *full_subunit_always* ([what fails](../reference/reserves.md#what-fails-in-a-large_failure-requirement)). *exact_subunit* is for a few time steps or very small systems.
  - `capacity_integrality_method` of a connection: *integer*, change to *linear* ([capacity in whole units](../reference/connections.md#capacity-in-whole-units)). For new AC lines of a DC power flow *integer* is the right model, so rather make the problem smaller ([many candidate lines](#many-candidate-lines)). Example: the IEEE 118-node network with three days of hours at a gap of 0.1 % takes HiGHS half a minute with 10 candidates and five minutes with 30, against two seconds with *linear*. With [N-1 security](../reference/groups.md#n-1-security) one day with 10 candidates takes one to two and a half minutes, instead of seconds without it.

- **Set `virtual_unitsize` to the actual sub-unit size of the modeled plant when `startup_method` is *integer*.**  If you do not set it, FlexTool uses the full `existing` capacity as the commitment granularity — every on/off decision moves the entire plant at once.  For a large plant (say 1000 MW), that granularity is usually too coarse for the MIP to close to a useful tolerance in reasonable time: a realistic 3-day 3-representative-period UC problem with ~1 GW whole-unit commitment may run up against solver time limits at several percent MIP gap, while the same plant modelled with `virtual_unitsize` matching its real sub-units (e.g. five × 200 MW boilers → `existing = 5`, `virtual_unitsize = 200`) closes to < 0.2 % in about a minute.  **`virtual_unitsize` is not a free tuning knob** — picking an arbitrarily small value (say 50 MW for a plant with no 50 MW sub-units) would let the solver commit fractions that don't physically exist, mis-representing minimum load and startup behavior.  Choose the value that reflects the actual physical unit granularity of the modeled entity (e.g. individual boilers / turbines / strings).  The clustered unit-commitment approach (Palmintier & Webster 2012) is just this: represent each real sub-unit as one unit in the integer count.  When the modeled entity is inherently a single indivisible plant, leave `virtual_unitsize` unset (or use `existing = 1` with `virtual_unitsize` = the plant size) — and you may have to accept that the MIP is slow, use `startup_method = linear`, or aggregate differently.

Model changes (potentially large changes to the results --> need to understand how the particular analysis will be affected):

- Use representative periods for investment decisions. See: [How to create a multi-year model](investment.md#how-to-create-a-multi-year-model)
- Split the timeline into parts. The solving time increases exponentially with the model size. Multiple smaller solves can be faster. Splitting is best done with Rolling window solve and Nested rolling solve. See:
[How to use a rolling window for a dispatch model](solve_sequences.md#how-to-use-a-rolling-window-for-a-dispatch-model),
[How to use Nested Rolling window solves (investments and long-term storage)](solve_sequences.md#how-to-use-nested-rolling-window-solves-investments-and-long-term-storage)
- Aggregate data. Technological: Combine power plants that are using the same technology. Spatial: Combine nodes. Temporal: Use longer timesteps.

### Many candidate lines

An investment solve that chooses among new AC lines in whole units (`capacity_integrality_method` *integer*) has a yes or no for each line and period, so its time grows fast with their number. What helps:

- **Few candidates.** Leave out lines that cannot matter. For a first look, solve once with `reduce_network_detail_method` *whole_units* (and `reduce_unit_detail_method` *integers* where there are *integer* start-ups): it is a linear problem, its cost is a lower bound, and it shows which lines the solve builds parts of. That a line stays at 0 there is a hint, not a proof.
- **Few periods and time steps** in the solve that invests: representative periods, with a dispatch solve after it for the whole year.
- **A `solver_mip_gap` no smaller than needed.** It is relative to the whole cost: 0.1 % of a large system can be more than one line costs, and then the choice of that line is open.
- **Limits that say what is possible.** A limit (such as `invest_max_total`) on each *linear* line and `is_DC` connection beside the candidates, and a `virtual_unitsize` of a whole circuit. The solve is faster when it knows how much each line can carry at most.
- **Only lines as outages** in the investment solve. `n_1_outage_method` *lines*, or an outage list, holds for every solve of the scenario. To check the plants in the dispatch solve after it, leave the reserves out of the investment solve instead (`reduce_system_detail_method` *reserves*). On the IEEE 118-node network with 10 candidates and a day of time steps, five units as outages made the solve one and a half to two times slower. In a solve with every row (*all_constraints*) they cost more, because each of their rows has every node that holds reserve.
- **No *integer* start-ups beside the candidates.** With N-1 security, 10 candidates and 19 plants with *integer* `startup_method`, a day of the IEEE 118-node network was still 3 % from the proven bound after an hour. Set `reduce_unit_detail_method` *integers* on the investment solve: start-ups are then in part, and the lines stay whole. A dispatch solve after it has those lines and the *integer* start-ups ([example](n_1_security.md#invest-first-then-check-with-a-detailed-dispatch)). For the same day the investment solve took two minutes (gap 0.1 %) and the dispatch solve 16 minutes (gap 0.2 %); with 14 % more demand they took three and five minutes. The plan is not proven to be the best one with whole start-ups.
- **N-1 security in the dispatch solve only**, when the investment solve with it takes too long ([New lines](../reference/groups.md#n-1-security)).

## How to use Benders decomposition (spatial)

Large systems that naturally split into regions (e.g. an interconnected pan-continental network where each country's internal grid is cheap but the joint solve is large) can be solved with a spatial Benders decomposition. A coordinating master holds the inter-regional trade flows and the trade-connection investment plus one recourse variable per region; each region is solved as an operational subproblem with the master's trade fixed, returning duals that become optimality cuts the master accumulates. The master objective is a valid lower bound and the loop converges on the optimality gap.

Benders decomposition (`decomposition`, `benders_*` and the group's `decomposition_method`) needs the database extension *complex solves* (`complex_solves`), which the example databases have (see [Database extensions](../terminal_workflow.md#database-extensions)).

Set up the regions in the database:

- create one `group` per region, list its `node` members via `group__node`; units and connections belong to the region of their nodes (listing them with `group__unit` / `group__connection` is optional). A unit that converts through the unit itself (several inputs or outputs, or one input and one output with a `piecewise_linear_efficiency` curve of two or more segments) with nodes in more than one region is solved in the master, and so are the units and connections of a user constraint over more than one region (see [Groups](../reference/groups.md#decomposition-spatial-benders) for what they then cannot have, and for the CO2 caps, reserve requirements, flow limits and price ladders that must stay within one region); the run log line `Benders master: …` counts the connections and the `unit__inputNode` / `unit__outputNode` arcs in the master. A unit with one input and one output and a single efficiency (one direct flow) is cut between two regions like a connection, unless it has online variables (a `startup_method`) or reserves: then it is refused, as such a connection is. A one-variable connection (`no_losses_no_variable_cost`) between regions works in both directions; a DC power-flow line (`dc_power_flow_n_0`) between regions is refused: put both its nodes in one region
- set the group parameter `decomposition_method` to *benders_regional* on each region group
- declare at least two such region groups in the active scenario: the value counts as in the scenario's alternatives, like any parameter, so a value in an alternative the scenario does not use is ignored, and a scenario can switch a region off by setting `none` in a higher-ranked alternative (its nodes are then hosted in the master, unless another region group lists them)

See the `group.decomposition_method` parameter in [Groups](../reference/groups.md#decomposition-spatial-benders) and the algorithm write-up in [dev/decomposition.md](../dev/decomposition.md).

Then turn on Benders decomposition **on the solve itself** — set the
`solve` parameter `decomposition` to *benders* on the solve(s) you want
decomposed (optionally tuning `benders_max_iter` and `benders_tolerance`;
they default to `50` / `1e-3`). Then run normally:

```bash
flextool-run \
    sqlite:///input_data.sqlite \
    --scenario-name multi_region
```

The choice is per solve, so a single chain can mix schemes (e.g. a
Benders investment solve followed by a monolithic dispatch solve — the
Benders invest solve's realised trade + in-region capacity threads into
the downstream dispatch). The per-solve routing is in
`flextool/engine/solve/_orchestration/_cascade.py` and the coordinator (master +
cut loop) in `flextool/engine/solve/_benders/`. `benders_max_iter`
caps the cut loop and `benders_tolerance` is the relative
optimality-gap threshold for declaring convergence. Use Benders when the
per-region solve is cheap but the monolithic solve is expensive; if the
regions are tightly coupled (i.e. cross-region flows dominate the
dispatch) the cut loop may need many iterations and a monolithic solve is
usually better.

**What a Benders solve writes.** After the Benders loop, the solve ends
with a **final solve**: the whole model, solved once with every investment,
retirement and life-extension decision fixed to the Benders result. That
solve writes all result tables of the Benders solve (dispatch, prices,
costs, capacities, investment marginal values) and hands the next solve
the same results as an undecomposed solve would. Its costs equal those of
the undecomposed model up to the Benders gap. See
[Results of a Benders solve](../results.md#results-of-a-benders-solve).

**Memory.** The final solve builds the whole model in FlexTool's process,
without a warm start, and solves it as every other solve of the run: in
FlexTool's process, or with `--save-memory` (HiGHS) in a separate solver
process. The peak memory of the run is the larger of the Benders loop and
the whole model. A final solve that runs out of memory while FlexTool
builds it, scales it or reads its solution, or in a separate solver process,
stops or finds no solution is reported (warning W-0572) and the run goes on
with the Benders result; a solver in FlexTool's process that the operating
system stops for lack of memory stops the run, so use `--save-memory` when the whole model is close
to the memory available; a solver configuration or licence error stops the run
as without Benders. If the whole model does not fit in memory —
often the reason to use Benders — run with `--benders-final-solve off`
(`FLEXTOOL_BENDERS_FINAL_SOLVE=off`): a Benders investment solve then writes
only its investments, retirements, their costs and its `summary_solve`
row (no investment marginal values, note W-0571), and a later dispatch
solve (for example a rolling one, which needs less memory) writes the
dispatch. A run whose only solve is a Benders solve writes only those
investment results with the final solve off (warning W-0570), so add a
dispatch solve after it to get the dispatch.

Connections between regions (or between a region and the master) are
replaced by trade flows in the decomposition, so they cannot have a
`startup_method`, the *exclusive_mip* transfer method or reserve: the run stops with
an error naming them. Nor can such a connection (or a unit with one input and one
output cut like one) have a CO2 term of its own: a flow drawn from a node of a group
with a CO2 price or cap, or delivered into one, is an error naming the connection or
unit and the CO2 group. The exception is a connection with both nodes in the same CO2
group: what it draws at one end it delivers at the other, so the two terms cancel and
the decomposition leaves out only the CO2 of the connection's losses. Integer online variables or *exclusive_mip* connections inside a
region make the region subproblem a mixed-integer problem; the cuts are then
not exact (a warning is printed), so prefer `startup_method` *linear* in
decomposed solves.
