# N-1 security and new lines

Can the network stand the loss of any one line or plant? That is the *N-1* question: N parts are in service, and one
of them fails. A dispatch that only fits the network while everything works is called *N-0*. This page goes from the
question to the answer on one small network, then plans a new line for it, and ends with two simpler rules: one for
the supply of a town, and one for a system without a network model.

All scenarios are in `n_1_security.sqlite`, and each runs in seconds. The rules in full are in the reference:
[N-1 security](../reference/groups.md#n-1-security) and
[what fails in a large_failure requirement](../reference/reserves.md#what-fails-in-a-large_failure-requirement).

**Database extensions.** The network needs *transfer physics*, the outages of plants *reserves*, the settings that
leave detail out of a solve *complex solves*, and the rule for the town *user constraints*. The example databases have
them all (see [Database extensions](../terminal_workflow.md#database-extensions)).

## The example network

```
              north
            /       \
 coal_west /         \
      west            east ---- town
           \         /  gas_east
            \       /
              south
```

- The four lines of the ring (*west_north*, *north_east*, *west_south*, *south_east*) carry 200 MW each and have the
  same `reactance`. So the power from west to east splits in two equal halves, over north and over south.
- *town_line* (100 MW) is the only line to the town.
- *coal_west* has five generators of 150 MW at 20 CUR/MWh. *gas_east* is one plant of 300 MW at 60 CUR/MWh.
- There is one day with three levels of demand:

| [MW] | night (8 h) | day (12 h) | peak (4 h, 17–20) |
|---|---|---|---|
| east | 190 | 360 | 430 |
| town | 40 | 70 | 90 |
| together | 230 | 430 | 520 |

All nodes are in the group *network* (`group__node`). Its `transfer_method` *dc_power_flow_n_0* makes the power follow
the reactances of the lines. This is the scenario *n_0*: *coal_west* produces as much as the lines can carry, 230 / 400
/ 400 MW, and *gas_east* the rest. It costs 78.5 M CUR a year (one day × 365).

## How to check a network for N-1 security

### See what an outage would do to the dispatch

**(n_1_security.sqlite, scenario: n_1_check)**
***base - network - n_1 - overload_free***

Set two parameters on the group *network*:

- `transfer_method`: *dc_power_flow_n_1*. FlexTool now computes the flows after the loss of each line.
- `penalty_n_1_overload`: 0 [CUR/MWh]. An *overload* is flow above the rating of a line after an outage. At a price of
  0 it changes nothing: the dispatch is the one of *n_0*, and the results show what an outage would do to it.

**Read the results in this order:**

1. The run log. The line *N-1 outages of group 'network'* in `_run.log` says how many lines, plants, storages and links are checked, and where they
   come from: the default or the members of the group. Warning W-0411 says that the solve is not N-1 secure: *4 lines, 24 steps, worst 200 MW on north_east
   after south_east*. A solve without this warning is N-1 secure.
2. The table `n_1_loading_d_e`, for each line: *loading_max* is 2.0 on the lines of the ring. After its worst outage the
   line would carry twice its rating.
3. The table `n_1_worst_outage_d_e`: the *outage* behind it, and its *time*. For *west_north* it is *south_east*. When
   one line of the southern path fails, all 400 MW go over north, where 200 fit.
4. The tables `n_1_loading_dt_e` and `n_1_worst_outage_dt_e` have the same for each time step.

[Results: N-1 security](../results.md#n-1-security) describes each column.

### Let the model find a secure dispatch

**(n_1_security.sqlite, scenario: n_1_lines)**
***base - network - n_1***

With a price on the overload the model avoids it. The security is *preventive*: the dispatch must be right before
anything fails, because it is not changed after the outage.

| [MW] | night | day | peak |
|---|---|---|---|
| *coal_west* | 200 | 200 | 220 |
| *gas_east* | 30 | 230 | 300 |
| overload on each line of the ring | 0 | 0 | 20 |

One path must be able to carry everything, so 200 MW are secure. At peak *gas_east* is full, and 20 MW more must come
from the west. They are an overload, and W-0411 names it. **An overload means that the network is not N-1 secure.** It
is no solution, only the size of the problem.

**Mind the price of the overload.** Every protected line pays for its own worst outage. Here four lines are 20 MW over,
so one more MW from the west costs 4 × `penalty_n_1_overload`. The default is 5000 CUR/MWh, and 4 × 5000 is more than
the `penalty_up` of 10 000 at the nodes: the model would leave 20 MW of demand unserved instead, and show no overload.
The example uses 1000. So look at the unserved demand too.

Warning W-0419 says when demand is unserved where N-1 security holds the solution back: *N-1 limits may be the cause*. To find
out, solve the scenario once with `reduce_network_detail_method` *n_1* in the `solve`. The demand that is served then was
left unserved because of N-1 security. Or lower `penalty_n_1_overload`: the results then show the overload instead.

**Protect only some lines.** Put them in a group of its own (`group__connection`) with `n_1_monitored_lines` *yes*.
Without such a group all lines of the network are protected.

### Use the higher rating for a short time

**(n_1_security.sqlite, scenario: n_1_rating)**
***base - network - n_1 - rating_after_outage***

A line can often carry more for a short time after an outage, until the operators have changed the dispatch. Give this
as the `post_outage_rating_ratio` of the `connection` (RATE B / RATE A in grid data). With 1.2 the lines of the ring can
carry 240 MW after an outage. The network is now secure in all time steps: *coal_west* produces 230 / 240 / 240 MW and
*gas_east* 0 / 190 / 280.

**The cost of security** is the difference to *n_0*: 115.9 − 78.5 = 37.4 M CUR a year. The node prices show where it
comes from: by day 20 CUR/MWh in the west and 60 in the east, although no line is full before an outage.

## How to include the loss of plants

### Say which plants can fail, and who replaces them

**(n_1_security.sqlite, scenario: n_1_plants)**
***base - network - n_1 - rating_after_outage - plant_reserve***

When a plant fails, reserve replaces its power. So a plant becomes an outage when a reserve has to cover its loss:

- `reserve__upDown__group` (*primary*, *up*, *network*): `reserve_method` *large_failure_only*. The reserve covers the
  largest failure.
- `reserve__upDown__unit__node` for *coal_west* and *gas_east*: `large_failure_ratio` 1 says that the loss of the plant
  is covered in full, and `max_share` 1 that the plant itself may hold reserve in all of its free capacity.

Now two things are checked for each plant: is there enough reserve in the others, and can the lines bring it. In the
results such an outage has the reserve in its name: *coal_west (primary up)*.

The result is a *reserve shortfall* of 130 MW by day and 220 MW at peak (table `slack__reserve__upDown__group__dt`),
and W-0411 says *reserve does not cover … worst 220 MW after coal_west (primary up)*. By default a plant fails with all
that it produces, and *gas_east* cannot replace 240 MW.

### Say how much of a plant fails

**(n_1_security.sqlite, scenario: n_1_generators)**
***base - network - n_1 - rating_after_outage - plant_reserve - coal_subunits***

*coal_west* has five generators, and they do not all fail at the same time. Its `virtual_unitsize` is 150 and its
`existing` 5, so `large_failure_method` can say that one of them fails. Choose by the plant:

| Plant or line | `large_failure_method` |
|---|---|
| One generator, or several that share a fuel supply or a grid connection | *whole_flow* (default) |
| Several independent generators, *integer* start-ups | *full_subunit_when_online* |
| Several independent generators, *linear* start-ups or none | *full_subunit_always* |
| A plant whose generators always run alike or at full output | *equal_subunit_share* (too low at part load) |
| A few time steps or a very small system | *exact_subunit* (slow) |
| A line with several circuits that fail one at a time | *equal_circuit_share* |

The reasons, and the numbers behind them, are in
[Which method fits](../reference/reserves.md#what-fails-in-a-large_failure-requirement).

With *full_subunit_always* the loss is 150 MW, and the other generators replace it. The shortfall is gone. What is left
is an overload of 20 MW at peak, and the worst outage is now *gas_east (primary up)*.

**There is enough reserve, but it cannot get there.** *gas_east* serves 260 MW or more at peak. When it fails, all 520 MW must
come from the west, 260 MW on each path, and each path can carry 240 after an outage. A reserve requirement without N-1
security does not see this.

**Only the lines as outages.** With `n_1_outage_method` *lines* on the group *network* the reserve is still required,
but nobody checks that it can get through (scenario *n_1_generators_lines*). That solve has no warning, although the loss of
*gas_east* would overload the lines as before.

### Put reserve in the right place

**(n_1_security.sqlite, scenario: n_1_engine)**
***base - network - n_1 - rating_after_outage - plant_reserve - coal_subunits - town_engine***

An engine of 50 MW in the town, *town_engine*, can hold reserve (`max_share` 1). After the loss of *gas_east* it brings
the 40 MW that the lines cannot. The network is secure, and the cost is that of *n_1_rating*: the engine never runs.

## How to handle a line whose loss splits the network

When *town_line* fails, the town has no other line. FlexTool requires nothing after such an outage. Note W-0410 names
the line, and the tables `n_1_lost_dt_e` and `n_1_lost_d_e` show the power that is lost: 40 / 70 / 90 MW. For many small
towns that is accepted. Where it is not, say how much must be kept:

- `reserve__upDown__connection__node` (*primary*, *up*, *town_line*, *town*): `large_failure_ratio` is the share of the
  flow that reserve **in the town** must replace. Reserve on the other side of the line does not count.
- `max_share` 0 on the same entity, because the line makes no power and holds no reserve. The default is 1.

**(n_1_security.sqlite, scenario: n_1_town_half)**
***… - town_engine - town_line_half***

With a ratio of 0.5 the town needs 20 / 35 / 45 MW. The engine has 50, so the network is secure at no extra cost. The
other half is lost, and `n_1_lost_dt_e` shows it.

**(n_1_security.sqlite, scenario: n_1_town_all)**
***… - town_engine - town_line_half - town_line_all***

With a ratio of 1 the engine is too small: 20 MW are missing by day and 40 at peak. Running the engine does not help. Each MW that
it produces takes one MW from the line, and also one from the reserve. Only more capacity in the town or a second line
does, see [below](#how-to-state-a-rule-for-the-supply-of-a-town).

**Repair the largest shortfall first.** A reserve group pays for its largest shortfall only. While 40 MW are missing
for *town_line*, the model can hold up to 40 MW too little for the other failures as well, at no cost. W-0411 leaves out a
plant whose loss the units could cover with their free capacity, as that of *gas_east* here. It cannot tell for units with a ramp limit
or a profile, so a plant that it names beside a larger shortfall may be covered as soon as that one is.

## How to plan new lines

*west_east* is a possible new line of 300 MW between west and east, with the `reactance` of one line of the ring. It has
the usual [investment parameters](investment.md#how-to-make-investments-storageunit) and costs 18.6 M CUR a year. Half
of the power from the west would go over it, and a quarter over each path of the ring.

### Build new AC lines whole

**(n_1_security.sqlite, scenarios: new_line_linear, new_line_whole)**
***base - network - invest - new_line***, ***base - network - invest - new_line - whole_line***

The `capacity_integrality_method` of the `connection` says whether a solve builds any capacity (*linear*, the default) or
whole units of `virtual_unitsize` (*integer*). For a new line in a DC power flow this is more than rounding:

| | *linear* | *integer* |
|---|---|---|
| Built | 260 MW | nothing |
| *coal_west* at peak | 520 MW | 400 MW |
| Investment + operation [M CUR/a] | 16.1 + 66.3 = 82.4 | 0 + 78.5 = 78.5 |

Both are without N-1 security. The *linear* plan is dearer than building nothing, and the solve cannot see it. **A
*linear* line is part of the network also while it has no capacity.** It then holds the voltage angles of its two ends
equal, so nothing can flow from west to east over the ring either. The solve buys the line only to free the lines that exist.
With *integer* a line that is not built is not there. Warning W-0405 names the *linear* new lines.

*Linear* is right for reinforcing a line that exists, and for connections without a DC power flow.

**The price of *integer*:** the solve is an integer problem, which is slower. Set a small
`solver_mip_gap` on the solve when single lines matter (the example has 0.0001). Its node prices are those with the lines
as the solve chose them ([Prices of a solve with integers](../results.md#prices-of-a-solve-with-integers)).

### Let N-1 security decide

**(n_1_security.sqlite, scenario: new_line_whole_n_1)**
***base - network - n_1 - rating_after_outage - invest - new_line - whole_line***

The same whole line is now built. Without N-1 security it saves 12.3 M CUR a year, less than it costs. With N-1 security
the west can send 480 MW instead of 240, which saves 47.3 M CUR. **An investment solve without N-1 security undervalues
lines whose main use is security.**

Only *integer* new lines work with N-1 security in the solve that builds them; a new *linear* line is an input error there.

**Keep the list short.** Every candidate is a yes or no in every investment period. Choose 10 to 30 that can matter. On the IEEE 118-node
network, three days of hours take half a minute with 10 candidates and five minutes with 30, without N-1 security. One day with 10 candidates
and N-1 security takes one to two and a half minutes. More advice: [Many candidate lines](performance.md#many-candidate-lines).

### Invest first, then check with a detailed dispatch

An investment solve is kept simple, so its plan must be checked. Give the `model` two `solves`, *invest* and
*dispatch*: the second gets the capacities of the first
([solves in a sequence](solve_sequences.md#how-to-run-solves-in-a-sequence-investment-dispatch)). The dispatch has all the detail: N-1
security with lines and plants, and `startup_method` *integer*.

| Usual question | Investment solve | Dispatch solve |
|---|---|---|
| Which plants? The lines are given, or change little | without N-1 security | with N-1 security |
| Which lines? | with N-1 security for the lines, new lines whole, start-ups in part | with N-1 security for lines and plants |

Parameters of the investment solve that leave detail out:

- `reduce_network_detail_method` *n_1*: no N-1 security. *Linear* new lines then work too. With *whole_units* or
  *whole_units_n_1* the solve also builds whole lines in any size, so do not use these in a solve that must build whole lines.
- `reduce_system_detail_method` *reserves*: no reserves. N-1 security, where the solve keeps it, then checks lines only.
- `reduce_unit_detail_method` *integers*: start-ups in part. New lines stay whole: this parameter is about how units and connections run.

**(n_1_security.sqlite, scenarios: chain_linear, chain_whole)**

- *chain_linear*: a linear investment solve without N-1 security. All three are set.
- *chain_whole*: whole lines with N-1 security of the lines. The reserves are left out, and start-ups are in part. The dispatch solve
    then has the whole line, N-1 security for all outages and *integer* start-ups.

| [M CUR/a] | *n_1_start_ups* (no new line) | *chain_linear* | *chain_whole* |
|---|---|---|---|
| New line | – | 260 MW | 300 MW |
| Investment | – | 16.1 | 18.6 |
| Operation in the dispatch solve | 121.9 | 77.6 | 77.6 |
| Together | 121.9 | 93.7 | 96.1 |

Both dispatch solves are N-1 secure: no W-0411. That is the check that the plan has to pass. Two things to learn from the numbers:

- **The dispatch costs more than the investment solve expected**, 77.6 against 66.3 M CUR in *chain_linear*. The investment solve let
  *coal_west* serve the whole peak. With all outages the lines bring at most 468 MW, so *gas_east* has to start and run at its minimum load.
- **The *linear* plan was lucky.** It built the line for the wrong reason (above), and in a size that nobody sells. Round such a plan to real
  lines, or decide on whole lines as *chain_whole* does.

If the dispatch is not secure, the results name the line and the outage. Add candidates there, or keep N-1 security in the investment solve.

## How to use a reduced network

A large network is often reduced before it goes into a model: nodes are removed, and *equivalent lines* between the remaining nodes take the
place of the lines that went with them (Kron reduction). For a DC power flow this is exact. The flows on the lines that remain are those of the
whole network, before and after the outage of any of them. But whatever stood at a removed node must be moved to the remaining nodes in fixed
shares, which the reduction gives. FlexTool does not reduce networks. This is how to enter the result:

- **Demand:** split the time series by the shares.
- **A plant:** one unit with an output to each of the nodes, and the shares as `fixed_flow_share` (`unit__outputNode`), for example 0.6 and 0.4.
  Do not split it into one unit per node. The model could then move the output between them, so the flows would no longer be those of the
  plant. A profile is needed at one of the nodes only, costs at every node.
- **A plant that can fail or holds reserve:** give every one of the nodes the same `reserve__upDown__unit__node` data, and put them all in the
  reserve group. The plant is then one outage, *coal (primary up)*.
- **A storage:** two units and a node outside the network that has the storage, a `storage` with `storage_method` *node_is_the_storage*. One
  unit takes from that node and gives to the network with shares on its outputs (discharge). The other takes from the network with shares on
  its inputs and gives to that node (charge). The [example below](#example-a-battery-at-a-removed-node) has all the data.
- **An `is_DC` link into the network:** likewise a unit for each direction.

### Example: a battery at a removed node

A battery of 50 MW and 200 MWh stood at a removed node. The reduction gives the shares 0.6 at *north* and 0.4 at *south*. The network group
is *grid*, and the reserve group *area* has a *large_failure* requirement for *primary* *up*.

1. The node *battery_store* (`node_type` *balance*) is in no group of the network and in no reserve group.
2. The storage *battery* has `storage_method` *node_is_the_storage*, `unit_size_energy` 200, `number_of_existing_storages` 1 and the link
   `storage__node` to *battery_store*.
3. The unit *battery_out* (50 MW, its efficiency for the discharge) has the input *battery_store* and the outputs *north* and *south*, with
   `fixed_flow_share` 0.6 and 0.4.
4. The unit *battery_in* (50 MW, its efficiency for the charge) has the inputs *north* and *south*, with the same shares, and the output
   *battery_store*.
5. Both units hold reserve: *battery_out* can give more, *battery_in* can take less. So give both, at *north* and at *south*, the
   `reserve__upDown__unit__node` data for *primary* *up*, with the same `reliability` at both nodes.
6. Only the discharge is lost power that upward reserve has to replace: only *battery_out* gets the `large_failure_ratio` (1 at both nodes),
   and only it is in the outage list (`group__unit` *grid*, *battery_out*). For downward reserve it is the other way round: a failure of
   *battery_in* leaves too much power in the network, so that unit has the ratio of *primary* *down* and is in the list.

An equivalent line is no real line: it cannot fail, and it has no rating. So say which lines count:

- Leave `existing` of the equivalent lines larger than any flow.
- Give the *dc_power_flow_n_1* group an outage list: the real lines (`group__connection`), and the plants and storages that can fail
  (`group__unit`, `group__storage`). Of a plant that was split this is the one unit.
- Make a group with `n_1_monitored_lines` *yes* and the real lines as members.

**What is not exact:**

- *Unserved demand.* The model can leave demand unserved at one of the remaining nodes and not at the others, which no removed node could do. It
  matters only where `penalty_up` is paid.
- *Lines that were removed* are not checked, and their outages neither. Keep the nodes at both ends of a line that matters.
- *Very weak lines* can give shares below 0.000001. These count as 0.
- *New or retired lines* are fine between remaining nodes. The equivalent lines stay as they are.

## How to make N-1 security fast

The times below are for the IEEE 118-node network with 177 lines, on one computer. Take them as a rough guide.

| Case | Time |
|---|---|
| A day of hours, all lines as outages | 4 seconds in the solver (79 with every row at once) |
| The same with ten plants as outages | about 6 seconds in all |
| A day with *integer* start-ups, gap 0.2 % | under three minutes |
| A year in weekly rolls, all lines | about 7 minutes |
| A year in weekly rolls, with ten plants | about 14 minutes, without writing the results |

- **Leave `n_1_solve_method` at *automatic*.** A large solve is then solved a few times with only the outages that matter. The
  cost is the same.
- **Use rolls of a week or so for a long dispatch** ([rolling window](solve_sequences.md#how-to-use-a-rolling-window-for-a-dispatch-model)). A
  roll starts with the outages that mattered in the one before it, so most rolls need one or two solves.
- **Check only lines in the investment solve.** `n_1_outage_method` belongs to the group, so it holds for every solve of the scenario. To
  check plants in the dispatch only, leave the reserves out of the investment solve, as *chain_whole* does.
- **Protect only the lines that can be a problem** (`n_1_monitored_lines`).
- **No *integer* start-ups beside new lines in whole units.** Set `reduce_unit_detail_method` *integers* on the investment solve, as *chain_whole* does. See [Many candidate lines](performance.md#many-candidate-lines).

## How to state a rule for the supply of a town

Is a second line to the town worth it? **The model does not answer this by itself.** The loss of *town_line* cuts the town off, and
the power that is lost has no price. A price in every time step would count the outage as if it lasted all year. The real value depends on
how many hours a year the line is out and on what an interruption costs, and FlexTool has neither. In the scenario *town_no_rule* a second line
and new engines are possible, and nothing is built.

Many grid companies have a rule instead. Example: a town with a peak of 90 MW may lose at most 20 MW when a line fails. So 70 MW must remain:

> capacity of the **other** lines + firm capacity in the town ≥ 90 − 20 = 70 MW

**(n_1_security.sqlite, scenario: town_supply_rule)**
***base - network - n_1 - rating_after_outage - ring_outages - invest - town_options - supply_rule***

This is one [user constraint](../reference/user_constraints.md) on capacities. It has one row per period and needs no outages:

| Entity | Parameter | Value |
|---|---|---|
| `constraint` *town_supply* | `sense` | *greater_than* |
| `constraint` *town_supply* | `constant` | 70 [MW] |
| `connection` *town_line_2* | `constraint_capacity_coeff` | (*town_supply* \| 1) |
| `unit` *new_engine* | `constraint_capacity_coeff` | (*town_supply* \| 1) |

*town_line* itself is not in it, because it is the line that fails. *town_line_2* can be built as one line of 60 MW (`capacity_integrality_method`
*integer*) for 300 CUR/kW, and *new_engine* in any size for 600 CUR/kW.

**The result** is the line of 60 MW and 10 MW of engines, for 1.5 M CUR a year. The line alone is 10 MW short, and 70 MW of engines alone would cost
2.6 M CUR.

**Variants**

- *The demand grows:* give `constant` as a period map.
- *Capacity that is not always there:* use its firm share as the coefficient, for example 0.9 for engines and 0 for solar.
- *A shortfall may be bought:* `fee_below` on the constraint, in CUR per MW and year.
- *Several lines to the town:* one constraint for each line that can fail, with all the other lines in it.

**The rule accepts a loss that N-1 security does not.** With two lines to the town, *town_line* no longer splits the network. Its loss is
then an outage as any other: *town_line_2* would have to carry all 90 MW, and W-0411 would name an overload of 30 MW. So the
example gives N-1 security an outage list without the two town lines. The list is made of the members of the group *network* itself
(`group__connection`): here the four lines of the ring. With a list, only its members are outages, so add the plants that can fail too
(`group__unit`).

If N-1 security should decide on the town as well, use the `large_failure_ratio` of *town_line* instead. A new line in whole units then counts beside the
reserve ([a new line beside a line that splits the network](../reference/groups.md#n-1-security)).

## How to cover the loss of an interconnection without a network model

**(n_1_security.sqlite, scenarios: island_import, island_secure)**
***base - island***, ***base - island - island_reserve***

A reserve can cover the largest failure in any system. It needs no DC power flow and no `reactance`. The example is an island with a demand of 60 / 100 / 130 MW
(night, day, peak). A cable of 150 MW brings power for 30 CUR/MWh. The island has five engines of 30 MW at 100 CUR/MWh, with *integer* start-ups and a
`min_load` of 0.3. Without a reserve everything comes over the cable, and no engine is online when it fails.

1. Make a group with the nodes that the reserve must protect: *island_group* with the node *island*.
2. `reserve__upDown__group` (*primary*, *up*, *island_group*): `reserve_method` *large_failure_only*.
3. `reserve__upDown__connection__node` (*primary*, *up*, *cable*, *island*): `large_failure_ratio` 1, and `max_share` 0, because the cable cannot replace
   itself.
4. `reserve__upDown__unit__node` (*primary*, *up*, *island_engines*, *island*): `max_share` 1.

| [MW] | night | day | peak |
|---|---|---|---|
| Engines online | 2 | 4 | 5 |
| Engines produce | 18 | 36 | 45 |
| Cable brings | 42 | 64 | 85 |

The engines that are online must be able to take over the whole demand, and each runs at 9 MW at least. So the island imports less than it could. The
table `reserve__upDown__group__dt` has the requirement and the reserve that covers it.

- **More failures:** give plants a `large_failure_ratio` too (`reserve__upDown__unit__node`). The reserve then covers the largest of them.
- **Several circuits or generators:** `virtual_unitsize` and [`large_failure_method`](#say-how-much-of-a-plant-fails) say that only one of them fails.
- **An interconnection that exports:** its loss leaves too much power. Use a second reserve with the direction *down*.
- **What it does not check:** whether the lines inside the group can bring the reserve. That is what [N-1 security](#how-to-include-the-loss-of-plants) adds.
