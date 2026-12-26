# Investment and multi-year models

##  How to make investments (storage/unit) 
**(examples.sqlite scenario: wind_battery_invest)**
***init - west - wind - battery - battery_invest - 5weeks***

Here we will use the previous battery scenario to represent the investment options in the tool. The last alternative, *5weeks*, makes the model's solve *y2020_5week*: the periods p2020 and p2025 on the sample timeset *5weeks*, with `invest_periods` p2020 and p2025 and `realized_periods` p2020.

The solve will invest only if it has an array of `invest_periods` set, telling the periods where it is allowed to make investment decisions. In a multi solve investment model (rolling investments) it can be useful to separately set `realized_invest_periods` so that the investment results get reported only from the chosen periods from each solve (in order to avoid overlapping reporting of investment decisions that are replaced by  investment decisions in later solves). Furthermore, `realized_periods` will define the solves and periods from which the dispatch results are output into results.

A period in `realized_invest_periods` must also be in the same solve's `invest_periods`; FlexTool stops with an error naming the solve and the periods otherwise. A solve dispatches a period (`realized_periods`) only once its investments are realized: when another solve lists the period in `invest_periods`, a solve up to and including the dispatching one (not a rolling one) must list it in `realized_invest_periods` (a solve without `realized_invest_periods` realizes the investments of its `realized_periods` that are also in its `invest_periods`), otherwise FlexTool stops with an error naming the solve and the period, before anything solves. A solve's own `invest_periods` count as decided for its own dispatch: a solve that dispatches a period it invests in without listing it in `realized_invest_periods` runs, with warning W-0641, since the investments that dispatch used are neither reported nor handed to later solves. Without investments, and in a chain where each solve realizes the investments and the dispatch of its own period, nothing changes. Each period's investments should be realized by only one solve: do not list the same period in the `realized_invest_periods` of two solves. If you do, FlexTool logs a warning naming both solves and the period. Dispatch timesteps, on the other hand, may be realized by more than one solve (for example an investment solve and a dispatch solve nested inside it that both have the same period in `realized_periods`). For the overlapping timesteps the solve that runs later is kept and the earlier solve's results are not reported. FlexTool logs one warning per pair of solves and period, giving the number of overlapping timesteps. Timesteps that only the earlier solve realizes are still reported from the earlier solve.

Plain investment (the methods *not_allowed*, *invest_no_limit*, *invest_period*, *invest_total*, *invest_period_total* with their costs and limits) is core. Retirements, cumulative limits, group limits, `lifetime_method`, life extension, `net_salvage_value`, `construction_lead_time`, `payback_time` and the age of existing capacity (`age_at_model_start`, `build_year` with the `model` parameter `start_year`) need the database extension *complex investments and retirements* (`complex_investments`), which the example databases have (see [Database extensions](../terminal_workflow.md#database-extensions)).

First, the investment parameters need to be included both for the connection *battery_inverter* and the storage *battery* (a *node_is_the_storage* storage on the node *battery*):

- `invest_method` - the modeller has options to limit the investment and retirement. Options are *not_allowed*, invest, retire or invest and retire. These have the sub options of no limit *invest_no_limit*, limit the amount per period: *invest_period*, limit the total amount invested *invest_total* or limit both the total investment and the investment per period *invest_period_total*. 

  - If the investment is limited, it requires the corresponding maximum/minimum investment in MW (units, connections) or MWh (storages). This can be set to individual entities or groups of entities:
    
    - `invest_max_total`
    - `invest_max_period`
    - `invest_min_total`
    - `invest_min_period`
    - `retire_max_total`
    - `retire_max_period`
    - `retire_min_total`
    - `retire_min_period`
 
- `invest_cost` - overnight investment cost new capacity [currency/kW] for the *battery_inverter*; for the storage *battery* it is `invest_cost_energy` [currency/kWh]. Other one can be left empty or zero, since they will be tied together in the next phase. Here we will assume a fixed relation between kW and kWh for this battery technology, but for example flow batteries could have separate investments for storage and charging capacities.
- `discount_rate` - discount rate (WACC) [e.g. 0.05 means 5%] for the technology that reflects the financing cost and risk. In the same terms as the cost inputs (real or nominal); not the model's `social_discount_rate`, which weighs costs over time.
- `lifetime_technical` - technical lifetime of the technology: how long new capacity operates [years]
- `payback_time` - years over which the investment cost is annualized (together with the discount rate). Without it,
  the investment is paid back over `lifetime_technical`. It sets only the size of the yearly investment cost: with
  `lifetime_method` *reinvest_choice* or *no_reinvestment* the annuity's present value is spread evenly over
  `lifetime_technical`, so with a `discount_rate` equal to the model `social_discount_rate` it changes nothing (for a
  whole number of years); with a `discount_rate` above it a shorter payback time is cheaper, below it dearer (see
  [the discount rate](../advanced_concepts.md#the-discount-rate-per-technology)).

Additional parameters:

- `lifetime_method`: at the end of the technical lifetime the plant is replaced automatically (`reinvest_automatic`), the model chooses how much new capacity to build (`reinvest_choice`, the default), or nothing is rebuilt (`no_reinvestment`, investment only during the first technical lifetime from the model start — for one-off additions like plant refurbishments).
- `age_at_model_start` (or `build_year` with the `model` parameter `start_year`) and `end_of_life_method`: the age of the existing capacity, and how an end of life inside a period is rounded to a period start (`closest_seam` by default; `previous_seam` for capacity-adequacy studies). See [lifetime, age and end of life](../reference/units.md#lifetime-age-and-end-of-life).
- **Schedule or age?** Existing capacity is given one of two ways. A constant `existing` with its age (`age_at_model_start` or `build_year`) and `lifetime_technical`: the capacity ends at its end of life (with `reinvest_choice`, 500 MW aged 3 years with a 12-year life is gone from year 9, rounded to a period start), and the model decides what replaces it. A period map of `existing` (`number_of_existing_storages` for a storage): the existing capacity of each period, a schedule you give, for example from a plant retirement plan (500 / 300 / 200 MW); lifetime and age never cut it, it is never replaced and has no salvage value, and it must give every period of each solve. An age given with a schedule is ignored, with a warning. Without a `lifetime_technical` the capacity never ends. The age needs the extension *complex investments and retirements*: without it a constant `existing` is new at the model start, and the schedule is the way to describe an older fleet that declines during the model horizon.
- `construction_lead_time` [years]: time from the investment decision until the capacity starts to operate. The start is rounded to the start of a period by `construction_lead_time_method` (below), on the periods of the whole model (all its solves). Constant or period (a map may set a different lead time per decision period). Default 0. Applies to `unit`, `connection` and `storage` investments, deterministic and stochastic alike.
  - **Terms.** The *investment decision* is taken in a period of the solve's `invest_periods`. The capacity is *in construction* from the decision period until it *comes online* at the *start of operation*; from then on it is in service. Without a lead time, the capacity comes online in the decision period.
  - **Results.** In the capacity results (`unit_capacity__d`, `connection_capacity__d`, `storage_capacity__d`) *invested* is the capacity that comes online in the period and *in_construction* the capacity decided but not yet operating (empty without a lead time); *total* is the capacity in service and does not include capacity in construction. Over combined solves (a chain of solves, invest then dispatch) every realized investment is counted once, in the period it comes online.
  - **Limits.** `invest_max_period` / `invest_min_period` (also of groups) count the capacity coming online in the period; the investment is decided earlier. `invest_max_total` / `invest_min_total` count every investment decision.
  - **Costs.** `invest_cost` is the overnight cost: construction time costs with their interest must be included in it. With `lifetime_method` *reinvest_choice* or *no_reinvestment* new capacity pays the level yearly cost of a plant of its `lifetime_technical` (the annuity over `payback_time`, its present value spread evenly over the lifetime) for each year it is in service, from the year it starts to operate to its end of life as `end_of_life_method` rounds it (a 12-year plant whose life is rounded to 10 years pays the yearly cost of the 12-year plant for 10 years); with *reinvest_automatic* the plant is replaced at its end of life by a plant at the values of the period the replacement comes online, each paying its own level yearly cost for its years in service (with constant values, no `net_salvage_value` and a `payback_time` equal to the `lifetime_technical`: the annuity every year). Its `fixed_cost` is paid over the years it operates, the `fixed_cost` of each of those periods (as for existing capacity), both only within the model horizon. The `invest_cost`, `payback_time`, `discount_rate` and `lifetime_technical` of the period it comes online are used: a period map describes the plant as constructed in that period. The `lifetime_technical` starts when the capacity comes online; without `payback_time` the annuity is over this lifetime too.
  - **Horizon.** An investment whose rounded start of operation is after the end of the solve (including its look-ahead periods) or after the model horizon is not offered, with a warning naming the entity, the lead time and the solve. A chain of myopic solves whose horizon is not longer than the lead time therefore never invests in that technology: use a longer solve horizon or `construction_lead_time_method = immediate`.
- `construction_lead_time_method`: how the start of operation (decision year plus `construction_lead_time`) is rounded to the start of a period:
  - `immediate` — no lead time; the capacity operates from the decision period. This is also the effective default when no lead time is set.
  - `closest_seam` — the nearest period start; a tie goes to the later one. This is the effective default once a lead time **is** set but no method is chosen.
  - `previous_seam` — the period start before.
  - `next_seam` — the period start after.

    **Construction lead time and stochastics compose automatically.** When the investments of a stochastic investment solve are per forecast after the reveal (`invest_solve_branching_method` `investments_after_reveal_period` or `investments_at_reveal_period`, see [Stochastic investment](stochastics.md#stochastic-investment)), a long-lead technology that must be online *after* the reveal has to be *ordered* in a period whose investments are shared, so its investment is a single here-and-now decision, while a short-lead technology can be ordered in a per-forecast period and react per forecast. This staging is emergent (no extra parameter). The two stay separate: the branching method is the *information* boundary (which order periods are shared), the lead time is the *physics* (how early you must order); set both consistently for staging.

- `net_salvage_value`: the value received when capacity stops operating [CUR/kW]: scrap value minus decommissioning cost (an income when positive, a cost when decommissioning costs more). Existing capacity can be retired with an `invest_method` that allows retirement (*retire_…*, *invest_retire_…*, *cumulative_limits*), and with *invest_retire_…* or *cumulative_limits* also the capacity the model builds. A retirement happens at the start of a period: the investment is sunk (a built plant pays the rest of its loan then), the full net salvage value of that period is received, and the fixed costs stop. Capacity kept to its end of life gets its salvage value as a level yearly credit in its yearly price. A period map can express a resale value that falls with age or time. See [retirements](../reference/units.md#retirements) and the example below.
- `fixed_cost`: Annual cost for capacity [CUR/kW] (for a storage `fixed_cost_energy` [CUR/kWh], and for a built-in storage also `fixed_cost_flow`)

In many cases some of the investment decisions are tied to each other. Here the battery capacity and the connection capacity of the *battery_inverter* will be tied as they are simultaneously limited by the choice of the battery technology to be invested in.

To model this, a new constraint needs to be created that ties together the storage capacity of the *battery* and the charging/discharging capacity of the *battery_inverter*.  User constraints need the database extension *user constraints* (`user_constraints`), which the example databases have (see [Database extensions](../terminal_workflow.md#database-extensions)).

A new `constraint` entity *battery_tie_kW_kWh* is created. A `constraint` is active by default, so it needs no row in the Spine editor's *Entity alternative* dock (add one with *false* to turn the constraint off in an alternative).

It is given parameters `constant` and `sense`. Constant could be left out, since it is zero. The `sense` of the constraint must be *equal* to enforce the kw/kWh relation.

Both *battery_inverter* and *battery* need a coefficient to tell the model how they relate to each other. The equation has the capacity variables on the left side of the equation and the constant on the right side.

```
sum_i(`constraint_invested_capacity_coeff` * `v_invest`) = `constant`
      where i is any unit, connection or storage that is part of the constraint
```

On a storage the parameter is `constraint_energy_invested_capacity_coeff` (it counts the energy capacity). When it is set at 1 for *battery* and `constraint_invested_capacity_coeff` at -8 for the *battery_inverter*, then the equation will force *battery_inverter* `v_invest` to be 8 times smaller than the *battery* `v_invest`. The negative term can be arranged to the right side of the equation, which yields:

```1 x *battery* = 8 x *battery_inverter*, which can be true only if *battery_inverter* is 1/8 of *battery*```

`constraint_invested_capacity_coeff` is not a parameter with a single value, but a map type parameter (index: constraint name, value: coefficient). It allows the entity to participate in multiple constraints. (In older databases this parameter was `constraint_capacity_coefficient`; migration renames it.)

To tie cumulative, built-up capacity rather than the current period's new build, use `constraint_cumulative_pre_built_capacity_coeff`. It takes the capacity in service at the start of the period: existing capacity plus the capacity that came online in earlier periods, minus earlier retirements. Capacity coming online in the period itself is in the invested term (`constraint_invested_capacity_coeff`, the capacity that comes online in the period; without a construction lead time, the capacity invested in that period). Paired with `constraint_invested_capacity_coeff`, it expresses period-over-period growth limits:

```
v_invest[e, d] <= growth_rate * pre_built[e, d]
```

is written as: `constraint_invested_capacity_coeff = { c: 1.0 }` and `constraint_cumulative_pre_built_capacity_coeff = { c: -growth_rate }` on entity `e`, with constraint `c` having `sense = less_than` and `constant = 0`. A 10% growth cap starting from 1000 MW of existing wind would allow 100 MW in period 1, 110 in period 2, 121 in period 3, and so on.

To tie the capacity in service in the period (the capacity that limits the flows, for example for a share of the fleet or a ratio between technologies), use `constraint_capacity_coeff`; for the capacity retired in the period, `constraint_retired_capacity_coeff`; for the capacity in construction (decided but not yet operating, only with a construction lead time), `constraint_in_construction_capacity_coeff`. Capacity in service = pre-built + invested − retired, with or without a construction lead time; capacity in construction is not in service.

Finally, FlexTool can mix several types of constraint coefficients: `constraint_invested_capacity_coeff`, `constraint_retired_capacity_coeff`, `constraint_cumulative_pre_built_capacity_coeff`, `constraint_capacity_coeff`, `constraint_state_coeff`, `constraint_online_coeff` and `constraint_flow_coeff` allowing the user to create custom constraints between any types of entities in the model for the main variables in the model (*flow*, *state*, *online* as well as *invest*). So, the equation above is in full form:

```
  + sum_i [constraint_invested_capacity_coeff(i) * v_invest]
           where i contains [storage, unit, connection] belonging to the constraint
  + sum_i [constraint_retired_capacity_coeff(i) * v_divest]
  + sum_i [constraint_cumulative_pre_built_capacity_coeff(i) * pre_built]
           where pre_built = existing + Σ v_invest of earlier periods still in service − Σ v_divest of earlier periods
  + sum_i [constraint_capacity_coeff(i) * capacity_in_service]
           where capacity_in_service = existing + Σ v_invest still in service − Σ v_divest up to this period
  + sum_j [constraint_flow_coeff(j) * v_flow]
           where j contains [unit--node, connection--node] belonging to the constraint,
           and v_flow is the flow in the time step
  + sum_k [constraint_state_coeff(k) * v_state]
           where k contains [storage] belonging to the constraint,
           and v_state is the storage state in the time step
  + sum_m [constraint_online_coeff(m) * v_online]
           where m contains [unit, connection] with online variables belonging to the constraint,
           and v_online is the number of units online in the time step (of virtual_unitsize;
           without it, the largest existing capacity, else 1000 MW)
  =
  constant (a constant, or a period map giving each period its own value)
```

A built-in storage has further coefficients for its charge and discharge and for its flow, charging and discharging capacities; see [User constraints](../reference/user_constraints.md#the-coefficient-parameters).

![Add battery investments](../img/concept/battery_invest.png)

## Total and cumulative limits: what counts

*total* and *cumulative* sound alike but limit different things. A **total** limit counts decisions, over all periods and all
solves. A **cumulative** limit looks at the capacity that is in service in each period.

| | `invest_max_total` | `retire_max_total` | `cumulative_max_capacity` |
|---|---|---|---|
| Limits | the capacity ever invested in | the capacity ever retired | the capacity in service, in each period |
| Existing capacity | does not count | counts only when the model retires it | counts |
| Investments | every decision, also one to build again and one whose life has ended | do not count | count while in service |
| Retirements | do not give anything back | every one | lower it |
| End of life | does not give anything back | is no retirement | lowers it |
| Life extension | is no investment | does not count | counts as capacity |
| Value | one number | one number | a number for every period, or one per period |
| Read with `invest_method` | a *…_total* or *…_period_total* option | the same, with *retire* in it | *cumulative_limits* |

**Example.** 500 MW exist. The model invests 300 MW in p1 and 100 MW in p2, and retires 200 MW in p2.

- `invest_max_total` must be at least 300 + 100 = **400**: the retirement gives nothing back, and the 500 do not count.
- `retire_max_total` must be at least **200**.
- `cumulative_max_capacity` must be at least 500 + 300 = **800** in p1 and 800 + 100 − 200 = **700** in p2.

Use a total limit for something that is used up, such as the sites for wind power that are left. Use a cumulative limit for
something that a retired plant makes free again, such as a grid connection or a target for the capacity of a year. The
minimums (`invest_min_total`, `retire_min_total`, `cumulative_min_capacity`) and the limits of a group count in the same way.

The limits of **CO2** have nothing to do with capacity. `co2_max_annual` limits the emissions of a year in each period, and
`co2_max_cumulative` the emissions of all periods added up. So there *cumulative* counts what was emitted, not what is in
service: nothing leaves it when a plant retires (see [CO2 costs and limits](../reference/groups.md#co2-costs-and-limits)).

## How to decide on an aged plant: retire, extend or keep

Retirements, life extension and `net_salvage_value` need the database extension *complex investments and retirements* (`complex_investments`) (see [Database extensions](../terminal_workflow.md#database-extensions)).

An existing plant that is getting old can be kept to the end of its life, kept longer with a life extension, or
retired early. FlexTool weighs the three against new capacity with one principle: **each plant pays a level yearly
price for each year it serves, computed from its real lifetime, and only the modelled years count.** A new plant
with a 40-year life built ten years before the end of the horizon pays ten of its forty yearly prices; the other
thirty years are neither paid nor served inside the model, so leaving out both sides keeps the comparison fair.

**The case.** The numbers below come from runs of the small test model of the FlexTool repository
(`tests/fixtures/tests.json`, built into a database): the node *west* with growing demand, *wind_plant* (1000 MW)
and *coal_plant*, and the solve *y2020_2035_5week* with the periods p2020, p2025, p2030 and p2035 of 5 years each
(a 20-year horizon). One added alternative gives *coal_plant*:

| Parameter | Value |
|-----------|-------|
| `existing` | 500 MW |
| `lifetime_technical`, `age_at_model_start` | 40, 30 years: 10 years left, the life ends at the start of p2030 |
| `lifetime_method`, `invest_method` | *reinvest_choice*, *invest_retire_no_limit* |
| `invest_cost`, `net_salvage_value` | 400 and 20 CUR/kW |
| `life_extension_years` | 10 |
| `life_extension_cost` | 150 or 60 CUR/kW (below) |
| `fixed_cost`, `discount_rate`, model `social_discount_rate` | 0 |

Both rates are 0 so that the arithmetic stays visible; with rates above 0 the same comparison holds in present
values.

**The yearly prices, per kW.** A new plant pays (400 − 20) / 40 = 9.5 a year: its investment less its salvage
value, over its 40-year life. The extension is a plant of its own: its cost plus the salvage value it gives up
(20, which stays in the plant), less the salvage value received at its extended end of life (20), over 10 years:
E / 10 a year. The existing plant's investment is sunk; it receives its salvage value of 20 as a credit over its
10 remaining years.

| Option for the 500 MW, per kW over the horizon | Cost |
|------------------------------------------------|------|
| Keep to p2030, then new capacity for the last 10 years | 10 × 9.5 − 20 = 75 |
| Keep to p2030, then extend for 10 years | E − 20 + 20 − 20 = E − 20 |
| Retire at the start of p2020, new capacity for 20 years | 20 × 9.5 − (salvage value in p2020) |

So extending pays when E < 95, and retiring at once pays when the plant can be sold for more than 115 at the
start of p2020.

**The runs.**

1. *Keep.* `life_extension_cost` 150, `net_salvage_value` 20: the plant runs to its end of life
   (`unit_retirement__d`: 500 MW *end_of_life* in p2030) and the model builds new capacity from p2030. The
   objective is 3169.28 M CUR.
2. *Extend.* `life_extension_cost` 60: the 500 MW are extended at p2030 (500 MW *extended*; the cohort
   `extend:p2030:existing:p2020` in `unit_cohort_capacity__d`) and the model builds 500 MW less new capacity
   there. The objective is 3151.78 M CUR, 17.50 M lower: 500 MW × (95 − 60) CUR/kW. In `summary_solve.csv` the
   extension shows as *Extension* 30 M (500 MW × 60), *Salvage extended* 10 M (the salvage value the extension
   gives up) and, inside *Salvage end of life*, −10 M at the extended end of life.
3. *Retire.* `life_extension_cost` 150 and a `net_salvage_value` period map that falls with age, {p2020: 120,
   p2025: 60, p2030: 20, p2035: 20} (a resale value): the 500 MW are retired at the start of p2020 (500 MW
   *economic*) and replaced by new capacity. The objective is 3164.20 M CUR, 5.07 M lower than *keep*: 500 MW ×
   (75 − 70) = 2.5 M from the swap, and 2.6 M because the old plant was larger than the system needed in p2020
   (the model builds 444.6 MW there and the rest in p2025). *Salvage economic* is −60 M (500 MW × 120); the
   credits the existing plant no longer receives come back as +10 M.

Two effects of the finite horizon and of the rates are worth knowing; they are economics of the inputs, not
errors (see [retirements](../reference/units.md#retirements)). Near the end of the horizon a retirement collects
the whole salvage value, while a kept plant would receive it only after the horizon, so a retirement or a swap
for an identical plant can pay there. With a `discount_rate` different from the `social_discount_rate` the timing
of the investor's payments changes the cost, which can also make a retirement pay.

## How to create a multi-year model

A multi-year model is constructed from multiple periods. In the example case there are four periods, p2020, p2025, p2030 and p2035, each representing five years (`years_represented` 5) and each modelled with the sample timeset *5weeks* (five four-hour samples of the timeline *y2020*). The periods are otherwise the same, but the demand is increasing in the *west* `node`. This means that all periods can use the same timeset *5weeks* from the same timeline *y2020*, but one can also make separate timelines for each year, if data is available for this. The `inflow` time series are scaled to match the value in `annual_flow` that is mapped for each period (the alternative *invest_solveSequence_5weeks*). The model is using the `inflow_method` *scale_to_annual_flow* in order to achieve this (default is *use_original* that would not perform scaling). There should also be a `social_discount_rate` parameter set for the `model` entity *flexTool* if later costs should weigh less than now (the model default 0 is no time preference; with nominal inputs use the combined rate of inflation and time preference).

**Discounting later years.** Only `social_discount_rate` discounts the costs of later periods; with the default 0, a cost in the last period weighs the same as in the first. Set `social_discount_rate` (in the same real or nominal terms as the cost inputs) to get present values. See [Discounting between milestone years](../advanced_concepts.md#discounting-between-milestone-years).

![Multi-year inflow](../img/concept/multi_year_inflow.png)

A multi-year model could be solved at one go (multi_year_one_solve) or by rolling through several solves (multi_year) where each solve has a foresight horizon and a realisation horizon. Next we will go through both options.

### Multi year with one solve
**(examples.sqlite scenario: multi_year_one_solve)**

In this example, one solve is used for all the four periods. All the four periods need to be added to the solve arrays `invest_periods` and `realized_periods`. Here the same timeset is used for all the four periods, so only difference between them is the increasing inflow set above. The parameters that need to be added to the `solve` entity:

- `years_represented` parameter is used by the model to calculate the discounting factors for the periods in the model (often future years). It should state the number of years each period will be representing. For example, a period for 2025 could represent the years 2025-2029 if its `years_represented` is set to 5. Any investments would be taking place at the start of 2025 and discounted to the beginning of 2025, but the operational costs would accrue from each year in 2025-2029 each with a different discounting factor (decreasing based on the model's `social_discount_rate`).
- `invest_periods` the periods in which the model is allowed to make investments.
- `realized_periods` the periods that will be realized in this solve (outputs dispatch results for these periods).
- `period_timeset` defines the set of representative 'periods' (timesets in FlexTool) to be used in each FlexTool `period`.

![Multi-year one solve](../img/concept/multi_year_one_solve.png)

### Multi year with rolling solves 
**(examples.sqlite scenario: multi_year)**

If the solving time gets too big, there is an option to split the timeline into overlapping parts and solve them separately. This shortens the solving time as it increases exponentially as the model grows. Therefore, collection of smaller solves is faster. The drawback is that the accuracy will be affected if there are dependencies with a larger time interval than the split size. 

When dealing with investments the splitting only works if the different periods are similar, for example when each period is represented by the same kind of sample of a year. If the first solve is really windy, it would invest too much on wind which wouldn't produce enough energy in later solves and then it would need to invest again to something else. It can also be challenging to consider lifetimes. If the option of retiring is allowed, it might retire something that is needed for later solves. In this example, every period uses the same *5weeks* sample of the timeline *y2020* and the only difference between periods is increased demand.

The model rolls through several solves and therefore, the `model` entity *flexTool* has four values in the `solves` array. Each value represents one solve and it's position in the sequence of solves. The next figure illustrates the realization (blue) and foresight horizons (grey). The first solve (*y2020_5week*) will solve both the year 2020 and year 2025, but it will only output the year 2020. The next will solve both 2025 and 2030 but only output 2025. The last solve, *y2035_5week*, has only the period p2035.

![One vs multi solve](../img/concept/one_multi_solve.png)

Next figure shows the values needed to define one solve (out of the four solves in the example). Each of these need to be repeated for each solve in the model.

- `years_represented` parameter is used by the model to calculate the discounting factors for the periods in the model (often future years). It should state the number of years each period will be representing. For example, a period for 2025 could represent the years 2025-2029 if its `years_represented` is set to 5. Any investments would be taking place at the start of 2025 and discounted to the beginning of 2025, but the operational costs would accrue from each year in 2025-2029 each with a different discounting factor (decreasing based on the model's `social_discount_rate`).
- `invest_periods` the periods in which the model is allowed to make investments. To be given for each solve.
- `realized_periods` the periods that will be realized in this solve (outputs dispatch results for these periods). To be given for each solve.
- `realized_invest_periods` parameter states the periods that will realize the investment decisions. If not stated, it will use the `realized_periods` that are also `invest_periods`.
- `period_timeset` defines the set of representative 'periods' (timesets in FlexTool) to be used in each FlexTool `period`.

Note the the `solve_mode`: *rolling_window* is not used! This is not for investment runs (without nesting) as it rolls freely, and investments should only be made at the start of the period. This example is called 'manual rolling' later when those are discussed.

A solve can also carry solver options in its `solver_arguments` map (the solver's own option names, e.g. `presolve` or `parallel` for HiGHS); the examples do not set any. They usually affect only the speed, the default values are good enough in most cases, and the user should only change them if they understand how the solvers work.

![Solve data](../img/concept/data_for_one_solve.png)

## How to model CSP with thermal storage

**(examples.sqlite scenarios: csp_without, csp_existing, csp_fixed_design, csp_optimised_design, csp_gas_backup)**
***init - west - coal - csp_system - (plant and design alternatives)***

**Three entities.** A concentrating solar power (CSP) plant with thermal storage is three generic entities: a solar *field* unit that makes heat from a profile, a heat storage (a node *csp_heat* with a *node_is_the_storage* storage *csp_heat* on it), and a *turbine* unit that turns the heat into electricity. Each has its own capacity and its own investment, so the model can choose the solar multiple and the storage hours itself, or you can fix them with user constraints. The heat storage is modelled like the battery (see [How to add a storage unit](storage_hydro.md#how-to-add-a-storage-unit-battery) and [Storage state methods](../reference/storages.md#storage-state-methods)). Storing MWh of heat is the same model as a two-tank molten-salt system at fixed temperatures. To have the results say so, set `unit_of_measure` *MWh_th* on the node *csp_heat*: its storage is then labelled MWh_th, the field's output and the turbine's input MW_th, its price CUR/MWh_th and its investment cost CUR/kWh_th, while *west* stays in MW (see [Units of measure](../reference/entities_and_time.md#units-of-measure)). The numbers do not change.

**The example system.** The alternatives *init*, *west* and *coal* are the tutorial's system: the 48-hour solve *y2020_2day_dispatch*, the node *west* and the 500 MW *coal_plant* (coal 20 CUR/MWh of fuel, `efficiency` 0.4: 50 CUR/MWh of electricity), which is the backup. The other alternatives add:

| Alternative | Entity | Parameter | Value |
|---|---|---|---|
| *csp_system* | `node` *west* | `inflow` | −150 [MW] |
| *csp_system* | `profile` *csp_field_yield* | `profile` | a time series: 1.0 for t0007–t0018 and t0055–t0066 (clear days), 0.4 for t0031–t0042 (cloudy day), 0 otherwise |
| *csp_plant* | `unit` *csp_field* | `conversion_method`, `existing` | *none*, 500 [MW_th] |
| *csp_plant* | `unit__node__profile` (*csp_field*, *csp_heat*, *csp_field_yield*) | `profile_method` | *upper_limit* |
| *csp_plant* | `node` *csp_heat* | `node_type`, `penalty_up`, `penalty_down` | *balance*, 1000, 1000 [CUR/MWh] |
| *csp_plant* | `storage` *csp_heat* (`storage__node` *csp_heat*, *csp_heat*) | `storage_method`, `unit_size_energy`, `number_of_existing_storages` | *node_is_the_storage*, 2500 [MWh_th], 1 |
| *csp_plant* | `storage` *csp_heat* | `storage_binding_method` | *bind_within_timeblock* |
| *csp_plant* | `unit` *csp_turbine* | `conversion_method`, `efficiency`, `existing` | *constant_efficiency*, 0.4, 100 [MW_e] |

**Entities.** *csp_plant* turns on *csp_field*, the node and the storage *csp_heat* and *csp_turbine* (Entity Alternative). *csp_field* has no input and one `unit__outputNode` (*csp_field*, *csp_heat*). *csp_turbine* has a `unit__inputNode` (*csp_turbine*, *csp_heat*) and a `unit__outputNode` (*csp_turbine*, *west*).

**The field-yield profile.** The profile is the heat the field delivers to the storage per MW_th of its design output, with the optical and receiver losses already taken off. Prepare it outside FlexTool, from the direct normal irradiance (DNI) of the site or from the hourly output of a plant simulation tool. The *upper_limit* lets the field deliver less than the profile: that is curtailment (defocusing), and it costs nothing.

**The results.** Totals over the 48 hours; the objective is the 48-hour cost × 8760 / 48 / 10⁶ plus the annuities.

| Scenario | Field used / curtailed [MWh_th] | Turbine [MWh_e] | Coal [MWh] | Objective [M CUR] |
|---|---|---|---|---|
| *csp_without* | – | – | 7200 | 65.700 |
| *csp_existing* | 7900 / 500 | 3160 | 4040 | 36.865 |
| *csp_fixed_design* | 7900 / 500 | 3160 | 4040 | 49.897 |
| *csp_optimised_design* | 12 000 / 2000 | 4800 | 2400 | 41.949 |
| *csp_gas_backup* | 7900 / 500, boiler 4100 | 4800 | 2400 | 31.877 |

**Only totals are unique.** The field's heat is free and coal costs the same in every hour, so the model does not care when the turbine runs. The totals, the capacities and the costs are unique; the hourly dispatch and the storage state are not. Compare scenarios with period results (`unit__outputNode__d`, `unit_capacity__d`, `storage_capacity__d`, the costs), not with hourly ones.

### Existing plant

**(examples.sqlite scenario: csp_existing)**
***init - west - coal - csp_system - csp_plant***

**What it does.** On the clear day the field makes 500 MW_th for 12 hours, 6000 MWh_th. The turbine takes 250 MW_th (100 MW_e / 0.4) directly, 3000 MWh_th, and the tank stores the rest until it is full at 2500 MWh_th; the last 500 MWh_th are curtailed. After sunset the tank runs the turbine for 10 more hours. On the cloudy day the field makes 200 MW_th for 12 hours, 2400 MWh_th, and all of it is used. The turbine makes 0.4 × 7900 = 3160 MWh_e, and coal makes the other 4040 MWh.

### Fixed design: solar multiple and storage hours

**(examples.sqlite scenario: csp_fixed_design)**
***init - west - coal - csp_system - csp_plant - csp_invest_common - csp_fixed_design***

**Investment data.** *csp_invest_common* sets `invest_periods` [*p2020*] on the solve *y2020_2day_dispatch*, and on each of the three entities `existing` 0 (for the storage `number_of_existing_storages` 0 and `unit_size_energy` 1000), `invest_method` *invest_total*, `lifetime_technical` 25 (no `payback_time`: the investment pays back over the 25 years) and `discount_rate` 0.07:

| Entity | `invest_max_total` | `invest_cost` (storage: `invest_cost_energy`) |
|---|---|---|
| `unit` *csp_turbine* | 100 [MW_e] | 500 [CUR/kW_e] |
| `unit` *csp_field* | 1000 [MW_th] | 150 [CUR/kW_th] |
| `storage` *csp_heat* | 5000 [MWh_th] | 15 [CUR/kWh_th] |

**The recipe.** The solar multiple (SM) is the field's thermal capacity divided by the turbine's thermal input at design point, and the storage hours (h) are the tank capacity divided by the same input. The turbine's thermal input is its capacity divided by its design efficiency η_d. So the ties are field − (SM / η_d) × turbine = 0 and tank − (h / η_d) × turbine = 0. With SM 2, 10 hours and η_d 0.4 the coefficients are −5 and −25.

**The data.** *csp_fixed_design* adds the two constraints, both with `sense` *equal* and `constant` 0: User constraints need the database extension *user constraints* (`user_constraints`), which the example databases have (see [Database extensions](../terminal_workflow.md#database-extensions)).

| Entity | Parameter | Value |
|---|---|---|
| `constraint` *csp_solar_multiple*, *csp_storage_hours* | `sense`, `constant` | *equal*, 0 |
| `unit` *csp_field* | `constraint_capacity_coeff` | (*csp_solar_multiple* \| 1) |
| `storage` *csp_heat* | `constraint_energy_capacity_coeff` | (*csp_storage_hours* \| 1) |
| `unit` *csp_turbine* | `constraint_capacity_coeff` | (*csp_solar_multiple* \| −5), (*csp_storage_hours* \| −25) |

**Use the capacity, not the investment.** `constraint_capacity_coeff` (on a storage `constraint_energy_capacity_coeff`) ties the capacity in service: existing + invested − retired. `constraint_invested_capacity_coeff` ties only the new build of a period, so it breaks the ratio when there is existing capacity or when the parts are built in different periods. The rows have only capacity terms, so they are written once per period (see [user constraints](../reference/user_constraints.md#example-storage-size-tied-to-turbine-capacity)).

**Use the design efficiency.** η_d in the coefficients is a constant, the turbine's efficiency at its design point, even when the turbine's `efficiency` is a time series (for example lower on hot days with dry cooling). For a solar multiple in a range instead of a fixed value, use two rows: *greater_than* with SM_min and *less_than* with SM_max.

**The results.** The plant pays: it saves 288 350 CUR per MW_e and year of coal, against 130 320 CUR of annuities, so the turbine is built to its bound of 100 MW_e. The ties then give a field of 500 MW_th and a tank of 2500 MWh_th, the plant of *csp_existing*, with the same dispatch. The annuities are (100 × 500 + 500 × 150 + 2500 × 15) × 1000 × 0.0858 / 1.07 = 162.5 M × 0.0802 (7 % over 25 years, paid at the start of each year) = 13.032 M CUR, so the objective is 36.865 + 13.032 = 49.897 M CUR.

### Optimised design

**(examples.sqlite scenario: csp_optimised_design)**
***init - west - coal - csp_system - csp_plant - csp_invest_common***

**What it does.** Without the ties the model chooses the three capacities within their bounds. It can still build the fixed design, so its objective can only be lower or the same: 41.949 against 49.897 M CUR. Here it builds the turbine and the tank to their bounds (100 MW_e and 5000 MWh_th) and a field of 833 MW_th: a solar multiple of 3.3 and 20 storage hours, with the turbine running in every hour.

**Which bound decides what.** Two bounds bind. Each extra MW_e of turbine still pays: it saves 438 000 CUR of coal a year against about 266 000 CUR of turbine and field annuities. A tank MWh_th is cheaper than the field it replaces, so the tank also runs to its bound. The field of 833 MW_th is then set by the tank bound: a smaller tank needs a larger field to carry the cloudy day.

**Without the bounds.** With the tank bound lifted, the costs alone would choose a field of 714 MW_th and a tank of 5571 MWh_th (solar multiple 2.86, 22.3 h). With the turbine bound lifted, free heat against the flat 50 CUR/MWh of coal makes every MW_e pay until the plant meets the whole demand.

**What to do.** Set `invest_max_total` from real limits (land, grid connection, the planned plant size) and use realistic costs. If a bound binds without such a reason, the design is the bound's, not the model's: raise or remove the bound, or fix the ratios with the ties of the [previous section](#fixed-design-solar-multiple-and-storage-hours). Check `unit_capacity__d` and `storage_capacity__d` against the bounds you set.

### Gas backup

**(examples.sqlite scenario: csp_gas_backup)**
***init - west - coal - csp_system - csp_plant - csp_gas_backup***

**The data.** *csp_gas_backup* adds a gas boiler that heats the storage node *csp_heat*:

| Entity | Parameter | Value |
|---|---|---|
| `commodity` *natural_gas* | `price` | 12 [CUR/MWh] |
| `node` *natural_gas_market* | `node_type` | *commodity* |
| `unit` *csp_backup_boiler* | `conversion_method`, `efficiency`, `existing` | *constant_efficiency*, 0.9, 250 [MW_th] |

*csp_gas_backup* turns on *natural_gas_market* and *csp_backup_boiler*. The boiler has a `unit__inputNode` (*csp_backup_boiler*, *natural_gas_market*) and a `unit__outputNode` (*csp_backup_boiler*, *csp_heat*), and the `commodity__node` (*natural_gas*, *natural_gas_market*) links the price.

**What it does.** Boiler heat costs 12 / 0.9 = 13.3 CUR/MWh_th, which is 33.3 CUR/MWh_e through the turbine, less than coal. So the turbine runs at 100 MW_e in every hour. The field still delivers 7900 MWh_th (the tank is still full on the clear day) and the boiler makes the other 4100 MWh_th from 4555.6 MWh of gas. Coal makes 2400 MWh, and the objective is 31.877 M CUR.

**A share of the yearly output.** Rules such as "the boiler makes at most 15 % of the plant's heat over the year" are a user constraint with `constraint_period_method` *period_total*: one row per period over the year's total, not one per time step. Add a `constraint` *csp_gas_share* with `sense` *less_than*, `constant` 0 and `constraint_period_method` *period_total*, and the coefficients `constraint_flow_coeff` (*csp_gas_share* | 0.85) on `unit__outputNode` (*csp_backup_boiler*, *csp_heat*) and (*csp_gas_share* | -0.15) on `unit__outputNode` (*csp_field*, *csp_heat*). The row is boiler ≤ 0.15 × (field + boiler) over the year, written as 0.85 × boiler − 0.15 × field ≤ 0. The boiler may then make at most 15 % of the heat that the field and the boiler make together, in whichever hours it is most useful. (For a share of the field's heat alone, use 1 on the boiler.) See [Period total](../reference/user_constraints.md#period-total-units-and-weighting) for how the row is weighted.

**PV and an electric heater.** Another hybrid is a unit from the electricity node to *csp_heat* (an electric heater, `efficiency` about 0.99). Cheap PV power can then charge the tank in the middle of the day.

### Plant summary from the outputs

**One plant, three entities.** FlexTool reports the field, the tank and the turbine separately. The plant's figures come from the outputs as below; the values are those of *csp_existing* (the costs of *csp_fixed_design*). Mind the units: the `__d` tables are scaled to a full year (× 8760 / 48 here, one 48-hour period); divide by 182.5 for the sums over the 48 hours.

| Figure | Output | Value |
|---|---|---|
| Field potential | `unit_outputNode_VRE_potential__d` (*csp_field*, *csp_heat*) | 1 533 000 MWh_th/a (8400 × 182.5) |
| Field curtailed | `unit_curtailment__outputNode__d` (*csp_field*, *csp_heat*) | 91 250 MWh_th/a (500 × 182.5) |
| Curtailment share | `unit_outputNode_VRE_curtailment_share__d` | 91 250 / 1 533 000 = 5.95 % |
| Field used | `unit__outputNode__d` (*csp_field*, *csp_heat*) | 1 441 750 MWh_th/a (7900 × 182.5) |
| Turbine output | `unit__outputNode__d` (*csp_turbine*, *west*) | 576 700 MWh_e/a (3160 × 182.5) |
| Capacity factor | `unit_cf__outputNode__d` (*csp_turbine*, *west*) | 3160 / (100 × 48) = 65.8 % |
| Tank cycles | the decreases of `storage_state__dt` (*csp_heat*) summed, divided by the tank capacity | at least 1 in the 48 h (the 2500 MWh_th stored on the clear day: day 1 must store ≥ 2500 MWh_th because the turbine can take only 3000 of the 5500 used) |
| Plant cost | the *investment* columns of `cost_unit_annualized__d` (*csp_field*, *csp_turbine*) and the *investment* column of `cost_storage_annualized__d` (*csp_heat*) | 6.0148 + 4.0098 + 3.0074 = 13.032 M CUR/a |
| Levelised cost | plant cost / turbine output | 13.032 M / 576 700 = 22.6 CUR/MWh |
| Average price received | Σ turbine flow × `node_prices__dt` (*west*) / Σ turbine flow | 50 CUR/MWh (coal sets the price in every hour) |

**Not unique.** The tank cycles depend on the hourly timing, which is free in this example, so they are not unique. The levelised cost is the plant's own cost, not its value to the system: show the average price received next to it.

**Keep the heat out of the electricity indicators.** The field is a unit with an *upper_limit* profile, so FlexTool counts its curtailment as VRE curtailment. Do not put *csp_heat* in a `group` with `print_indicators` for electricity, or the field's curtailment counts in that group's VRE curtailment.

### Caveats and limitations

- **Net or gross output.** Use the net turbine efficiency (after the plant's own electricity use), so the turbine's output is the net output. For the own use as a separate flow, give the turbine a second input from the electricity node and tie it to the output with a user constraint.
- **Capacity margin.** The turbine runs from the heat tank, so the capacity margin counts it by its actual flow at each time step, not at its capacity. With a gas backup input whose `input_share_max` is 1 (the gas can run the turbine alone), it counts at its capacity.
- **Representative periods.** The tank cycles every day. Use hourly representative days or weeks with a `*_blended_weights` `storage_binding_method` (see [Nested Rolling window solves](solve_sequences.md#how-to-use-nested-rolling-window-solves-investments-and-long-term-storage)); a long `new_stepduration` loses the daily cycle.
- **Annual fossil share in rolling dispatch.** A *period_total* share (see [Gas backup](#gas-backup)) holds in an investment solve, in a single dispatch solve and in a rolling dispatch solve: each roll may use the share pro rata to the part of the year it reaches, less what the earlier rolls realized (see Rolling solves in [User constraints](../reference/user_constraints.md)).
- **Start-up heat.** A turbine that warms up on tank heat before it delivers power: give it online variables (a `startup_method` other than *no_startup*) and set, on its `unit__inputNode` (*csp_turbine*, *csp_heat*), `startup_input_method` *startup_and_input* and `startup_energy` [MWh_th per MW_e started]. Each start-up then takes that heat from the tank on top of the turbine's flow, and the tank's reported input to the turbine includes it. See [How to give a unit a start-up fuel or start-up heat](thermal_chp.md#how-to-give-a-unit-a-start-up-fuel-or-start-up-heat).
- **Standing losses.** `self_discharge_loss` is a share of the content; a loss proportional to the tank's size is not available.
