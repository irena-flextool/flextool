# Model limitations

FlexTool is a linear (or mixed-integer) optimisation model of an energy system. Like every model, it leaves some things out and simplifies others. This page lists the limitations that matter most in planning studies, with the usual way around them. Read it before you trust a result that depends on one of these features.

## Emissions

- **CO2 is the only emission.** Each commodity has one constant `co2_content` [tCO2/MWh]; other pollutants are not tracked.

    The emissions of a group come from the fuel its units draw from the group's commodity nodes. A cap or a price
    for a sector therefore needs separate fuel nodes for that sector. The emissions of a unit with several
    products (combined heat and power, cogeneration with desalination) are not split between the products.

- **A CO2 limit has no slack.** If the system cannot meet `co2_max_annual` or `co2_max_cumulative`, the model leaves demand unserved at the node's `penalty_up` instead (or is infeasible when the node's `penalty_method` is *off*).

    Check the slack results of a run with a tight limit; see
    [How to compare emission trajectories](how_to/emissions.md#how-to-compare-emission-trajectories).

## Thermal units and unit commitment

- **Linear commitment is an approximation.** With `startup_method` *linear*, a part of a unit can be online: with `min_load` 0.5, a 500 MW unit can run at 25 MW with 50 MW (10 %) of it online.

    Minimum load and start-up costs apply only to the part that is online, so a large unit looks more flexible and
    cheaper to cycle than it is. *integer* commits whole units (a mixed-integer problem): it is exact, but slower.
    `virtual_unitsize` splits a fleet into smaller units to keep an *integer* model fast.

- **No start-up fuel.** A start-up costs only `startup_cost` [CUR/MW]: it uses no fuel or heat, and there is no shut-down cost and no hot, warm or cold start.
- **Fuel use is piecewise linear and convex.** With `conversion_method` *min_load_efficiency* the fuel use is a straight line from minimum load to full load; with *piecewise_linear* it is linear between the points of a part-load curve. A curve whose incremental heat rate falls from one segment to the next (a non-convex curve) is not accepted, and the curve cannot vary in time.
- **The failure of one subunit is known only with yes/no variables.** Without them a large_failure reserve requirement covers all of a plant's flow (default), a full subunit whether the plant runs or not, or an equal share that is too low at part load (`large_failure_method`). In the solve that builds a plant or can retire it, *full_subunit_always* covers its whole flow. See [What fails](reference/reserves.md#what-fails-in-a-large_failure-requirement).
- **A part-load curve is a lower bound on the input.** A *piecewise_linear* curve with two or more segments requires the input to be at least the curve's fuel use. Where extra input costs nothing or pays (a surplus or free input, a negative price or CO2 credit, a reserve or a minimum on the input), the input can be above the curve; a warning after the solve gives the amount. See [Part-load efficiency curve](reference/units.md#part-load-efficiency-curve-piecewise_linear).
- **No parameter that keeps a unit online.** A unit can be made to produce (a profile, a flow group floor), but there is no parameter that fixes its online status alone.

    A user constraint on the units online (`constraint_online_coeff`) sets a minimum number of units online; see
    [How to make a unit run all the time](how_to/thermal_chp.md#how-to-make-a-unit-run-all-the-time-must-run).

## Inertia and reserves

- **Inertia of units without online variables comes from their flow.** A unit without online variables (no `startup_method` and no `minimum_time_method`) gives flow × `inertia_constant`, so a unit at half load gives half of its inertia.

    Give the synchronous units online variables (a `startup_method` other than *no_startup*) to count their inertia from
    the capacity online; see [How to set a minimum inertia](how_to/emissions.md#how-to-set-a-minimum-inertia).

- **The inertia limit is entered, not computed.** FlexTool reports the largest single flow into the group, but the `inertia_limit` does not follow it.
- **Upward reserve comes from online capacity.** A unit with online variables holds upward reserve only from the capacity it has online. There is no separate reserve from offline units that can start fast.
- **Reserve activation is not modelled.** The model holds the reserve capacity back; the energy of activating it and its cost are not part of the dispatch.

## Investment and adequacy

- **The dispatch does not feed back into the investment.** An investment solve does not see the results of the dispatch solves that follow it.

    If a dispatch check shows unserved energy or reserve shortfall, change the investment solve by hand: a better
    sample of representative periods, a capacity margin (`capacity_margin_method`) or an energy margin, and run again; see
    [Several milestones](how_to/solve_sequences.md#several-milestones-representative-period-investment-then-a-full-year-dispatch-of-each).
    The net-load re-selection of representative periods is the one loop that FlexTool runs for you.

- **The capacity margin is held by firm and VRE capacity only.** Firm units count at capacity × `availability`, VRE
    at capacity × profile × `availability`; storage-backed units, connections and consumption count by their actual
    flow at the time step (see [The capacity margin](reference/groups.md#the-capacity-margin)).

    Storage counts only with what it discharges at that step, which is conservative for a full reservoir or a
    long-duration store. Imports count only as their actual flow, so a group fed only by imports cannot hold a
    margin. A unit fed from a fuel or commodity node, or from a balance node with limited supply, counts at its
    capacity: the fuel is assumed to last through the peak. Connections and lossy units inside the group are left
    out, so the losses inside the group at the peak are not part of the requirement (add an estimate to the margin
    if they matter). Energy made by the balance slack of a node outside the group and exported into it is not
    taken back (that of a storage node feeding the group is). Under spatial Benders decomposition, a
    capacity-margin group with nodes in more than one region is an error.

- **Representative periods leave hours out.** An investment made on a sample of weeks cannot see the hours outside the sample; check the plan with a full-year dispatch.
- **Costs count only within the model horizon.** The annuity and the fixed cost of new capacity are paid in the periods it operates within the model; the years after the last period are not counted.

## Discounting

- **Only `social_discount_rate` discounts between periods.** With the default 0, a cost in the last milestone weighs the same as in the first.

    Set `social_discount_rate` to discount later costs (a real rate for real inputs, a nominal one for nominal
    inputs). The per-technology `discount_rate` only turns investment costs into annuities; see
    [Discounting between milestone years](advanced_concepts.md#discounting-between-milestone-years).

## Storage

- **The standing loss is proportional to the content.** `self_discharge_loss` is a share of the stored energy per hour. A loss that depends on the size of the storage (for example the heat loss of a hot tank) cannot be given.

## User constraints and policy targets

- **The right-hand side of a user constraint per time step does not change within a period.** The `constant` of a constraint with a row for each time step is one value, or one value per period.

    Limits on totals are possible. `constraint_period_method` *period_total* limits the total of a period, such as "renewables
    make at least 30 % of the year's electricity", and *window_total* the total of each window of hours, with a `constant` that
    can also change over time. See [User constraints](reference/user_constraints.md#rows-per-period-or-per-time-step).

## Networks

- **No AC power flow.** A connection moves energy with losses as a share of the flow, or the network uses a linear DC power flow (`dc_power_flow_n_0`). Voltages, reactive power and AC losses are not modelled.
- **N-1 security is preventive.** With `dc_power_flow_n_1` the dispatch before an outage must be secure as it is: no redispatch, HVDC set points or phase shifters after the outage. After the outage of a unit, a storage or a link that leaves the network the reserve that replaces its power is used where it suits the lines best; real units share by droop, so this is optimistic. A unit at several nodes of one network cannot be an outage, and with a `fixed_flow_share` over them it cannot hold the reserve that replaces one either. After an outage that splits the network nothing is required, and no line is checked, unless the line has a `large_failure_ratio`; then only the side with the ratio is checked, not the other one. New lines can be planned with it only in whole units (`capacity_integrality_method` *integer*). Then the outages that split the network of the lines that exist are not checked as line outages, also when a new line holds it together: the dispatch solve after it checks them, so it can be stricter than the investment solve. See the how-to [N-1 security and new lines](how_to/n_1_security.md).

## Time, foresight and uncertainty

- **Perfect foresight within a solve.** A solve knows its whole horizon, so storage and investments are planned with full knowledge of the future. Rolling and nested solves limit what each solve sees; see [Solve sequences](how_to/solve_sequences.md).
- **Forecasts differ only in time series.** In a stochastic solve, the forecasts can differ only in the parameters marked "stochastic time" in the reference (profiles, inflow, availability and a few others); see [How to use stochastics](how_to/stochastics.md).

## Mathematics and solvers

- **Linear or mixed-integer only.** Every relation in the model is linear. A nonlinear effect has to be made linear (for example with several units or a profile) before it goes in.
- **Solver.** The free HiGHS solver comes with FlexTool; commercial solvers can be used through [Solvers](solvers/index.md). A large mixed-integer model can take long with any solver.
