# Compliance fees

A limit in FlexTool is hard: the model must keep to it. A **compliance fee** puts a price on going beyond a limit
instead: the model keeps to the limit where that costs less than the fee, and pays the fee where it costs more. Use
it for what a real actor would pay when it does not comply: an alternative compliance payment of a renewable
portfolio standard, the shortfall payment of a take-or-pay contract, the excess-emission penalty of an emission
trading system, a curtailment compensation, the cost of leaving a reservoir's rule curve.

A fee is not a slack penalty. A slack penalty (`penalty_up`, `penalty_inertia`, `penalty_reserve`, …) keeps a solve
feasible when a constraint cannot be met; it is an artificial number and its costs are reported as penalties. A fee is
a cost of the modelled system: it is part of the total cost, reported in its own cost lines, and the AI assistant's
slack summary lists it apart from the slack penalties.

## Which limits take a fee

| Limit | Fee parameters | Unit | Reference |
|---|---|---|---|
| user constraint (`constraint`) | `fee_above`, `fee_below` | CUR per unit of the constraint (per hour on a row per time step, per year on a period row) | [User constraints](reference/user_constraints.md#compliance-fees) |
| flow group cumulative flow | `fee_above_max_cumulative_flow`, `fee_below_min_cumulative_flow` | CUR/MWh | [Flow groups](reference/flow_groups.md#compliance-fees) |
| flow group instant flow | `fee_above_max_instant_flow`, `fee_below_min_instant_flow` | CUR/MWh | [Flow groups](reference/flow_groups.md#compliance-fees) |
| profile (`unit__node__profile`, `connection__profile`, `storage__profile`) | `fee_above`, `fee_below` | CUR/MWh (CUR/MWh per hour on a storage state) | [Units](reference/units.md#compliance-fees-on-profiles) |
| CO2 cap (`group`) | `fee_above_co2_max_annual`, `fee_above_co2_max_cumulative` | CUR/tCO2 | [Groups](reference/groups.md#compliance-fees-on-the-co2-caps) |

## Hard, free and priced sides

A limit compares an expression (a flow, a sum of terms, emissions) with a target. It has two sides: *above* the
target and *below* it. Without a fee, each side is **hard** (not allowed) or **free** (allowed at no cost); the
limit's sense or method decides which (a *less_than* constraint or a maximum: above is hard, below free). A fee on a
side makes it **priced**:

| above \ below | hard | free | priced |
|---|---|---|---|
| **hard** | equal to the target | at most the target | equal to the target, a shortfall at the fee |
| **free** | at least the target | no limit | at least the target, a shortfall at the fee |
| **priced** | equal to the target, an excess at the fee | at most the target, an excess at the fee | the target, both deviations at their fees |

- **A fee on a hard side makes the limit soft.** This is the common case: a maximum that may be exceeded at the fee,
  a minimum that may be missed at the fee.
- **A fee on a free side prices the deviation from a target.** A curtailment cost is the fee below an *upper_limit*
  profile; a user constraint with `fee_below` on a *less_than* row charges for staying below its constant. The CO2
  caps and the flow-group limits price only the side the limit makes hard.

Without a fee nothing changes: the model is the same as before the fee existed.

## Shapes and ladders

A fee is a constant, a period map, a time map or a period + time map (time maps only on a limit with a row per time
step: user constraints with rows per time step, instant flow limits, profiles), or a **fee ladder**: a map over
`tier` of `price` and `quantity`, optionally under `period`. The ladder splits the deviation into tiers: the first
`quantity` units cost the first `price`, the next tier's units the next price, and so on.

- Prices must not decrease from one tier to the next (the model fills the cheaper tiers first).
- The last tier may leave out its `quantity` (or give `inf`): unlimited. If the last tier has a quantity, deviation
  beyond the ladder is not allowed: the limit is hard again there. A tier with price `inf` ends the ladder the same
  way.
- A first tier with price 0 is a dead band: that much deviation is free.
- A tier's `quantity` is in the deviation's own unit, as the limit itself (see each reference page): MW on a flow
  row, MW of average flow on a cumulative flow limit, tCO2/a on `co2_max_annual`, tCO2 on `co2_max_cumulative`.
- Name the tier level of the map `tier`: that tells a ladder from a period + time map.

**Special values.** Not set, or `inf` as a constant or a period value: no fee (the side keeps its sense). A period
map or a per-period ladder that leaves out a period of the solve gives that period no fee, so a fee can start in a
later period; a key that is no period (a typing mistake such as `y2030`) stops the run. A time map (or the time level of
a period + time map) must not contain `inf` in any time step that is solved, also not in all the time steps of a period
or a roll: the run stops. A fee of 0 on a hard side removes the limit there, and FlexTool warns (W-0597 user constraints,
W-0653 flow groups, W-0654 profiles, W-0656 CO2 caps); a dead band (a free first tier with a finite quantity) does
not warn. A negative fee, a tier quantity of 0 or less and a decreasing ladder are errors.

In Excel, a number fee is on the class's constant / period / time sheets and a ladder on its own sheet (see
[Excel as input/output](excel_interface.md)).

## Duals and prices

The shadow price of a limit with a fee is at most the fee: one more unit of the limit can save at most the fee of one
unit of deviation. This is the economic reading: an alternative compliance payment caps the certificate price, an
excess-emission penalty caps the CO2 price. Where the model pays the fee, the reported price is the fee; where it
complies, the price is the cost of complying, below the fee. For the CO2 prices see
[Groups](reference/groups.md#compliance-fees-on-the-co2-caps): the cumulative cap's price is in discounted currency.

## Rolling solves and chains of solves

A limit over a whole period or the whole horizon — a flow group's cumulative flow limit, a CO2 cap — spans several
rolls of a rolling solve, or several solves of a chain. FlexTool carries such a limit across them, and the fee with
it:

1. **Carry.** Each roll may use the limit times the share of the period (or horizon) reached by the end of its
   horizon (by hours; with unequal `timeset_weights` each hour counts by its weight), minus what earlier rolls and solves already realized. A maximum makes the dispatch hold back early
   enough, a minimum makes it deliver early enough.
2. **No forgiveness.** A violation that earlier rolls realized stays in the carried amount. Within the next roll it
   is a sunk cost that changes no decision, but it sets which tier of a ladder the next unit falls on, so every further
   unit costs the fee that actually applies.
3. **Settle once.** Each roll's objective prices the deviation projected so far; that is guidance for the dispatch.
   The fee in the results is computed afterwards from the realized amounts: the realized violation of the period (or
   horizon) priced through the ladder, so a violation is paid once, not once per roll. A run that ends partway
   through a period settles against the limit times the share it realized. Settled fees are annualised and
   discounted like operating costs.
4. **Stochastic solves.** Each forecast branch period (or path) has its own row and deviation, weighted by its
   probability in the objective; the settlement reads the realized branch.

A limit per time step (instant flow, profiles, user constraints with rows per time step) pays its fee in each time
step, like any operating cost; nothing needs settling. A user constraint's *period_total* row is carried over the rolls
like an annual CO2 cap: each roll writes it for the part of the period reached, less what was realized, and pays its
deviation times the share reached; the reported fee is that of the last roll that realizes steps of the period (at
the period's end, the realized period's).

## Results

Each family has its fee tables (deviation and fee per entity, side and tier; see
[Model outputs](results.md#compliance-fees)), and the cost tables get a line per family, only in a run with such a
fee: *user constraint fee*, *user constraint period fee*, *instant flow fee*, *cumulative flow fee*, *profile fee*,
*CO2 fee*. They are part of the total cost, not of the slack penalties.
