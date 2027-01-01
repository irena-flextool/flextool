# Reserves

The reserve classes and parameters on this page need the database extension *reserves* (`reserves`), which the example databases have (see [Database extensions](../terminal_workflow.md#database-extensions)). The non-synchronous limits of groups (`has_non_synchronous`, `non_synchronous_limit`, `penalty_non_synchronous`) and `is_non_synchronous` belong to the same extension.

The user defines reserve categories through `reserve` entity. Reserves are reservations of capacity (either upward or downward) and that capacity will not therefore be available for other use (flowing energy or commodities). There are three different ways how a reserve requirement can be calculated: timeseries, large_failure and dynamic. 

- Timeseries requires that the user provides a pre-defined time series for the amount of reserve to be procured in each time step. 
- Large_failure requires that the user defines the energy flows that could be the largest failure in the system. The highest possible failure (flow multiplied by `large_failure_ratio`) in each timestep will then set the reserve requirement for that timestep. Each failing unit, connection or storage is checked separately. How much of it fails at once is its `large_failure_method`: by default all of its flow (see [What fails](#what-fails-in-a-large_failure-requirement)). The reserve that fails with it does not count towards covering the failure. For upward reserve the failure is the loss of the flow into the group's nodes; for downward reserve it is the loss of a large consumption (flow out of the group's nodes). Every unit or connection given a `large_failure_ratio` adds one small reserve constraint per reserve group and time step (its failure against the group's total reserve minus its own reserve), so the model grows with the number of such units plus the number of reserve providers. Two methods of units add more: *full_subunit_when_online* a second constraint and a yes/no variable, *exact_subunit* two more constraints and two variables, one of them yes/no. Still give the ratio only to the units and connections whose failure can be the largest, since each one adds constraints. 
- Dynamic means that there is a requirement based on user chosen energy flows - each participating flow is multipled by `increase_reserve_ratio` and then summed to form the reserve requirement, for upward and downward reserve alike (the ratio stands for the variability of the flow, which can go either way). This can be useful for covering variability within timesteps. Also demand variability can be included through `increase_reserve_ratio` parameter in `reserve__upDown__group` entity: the requirement then also grows with the demand of the group's nodes (see below).

When the same reserve category (e.g. primary upward) has more than one of these (timeseries, large_failure and dynamic) in use, then the largest requirement will apply for that timestep. If they are separated into different reserves, then they need to be fulfilled separately. The results can show more reserve than the requirement ([Reserves](../results.md#reserves) in the results).

Reserve requirement is defined for groups of nodes. This means that multiple nodes can have a common reserve requirement (but it is also possible to make a group with only one node). One node can be in multiple groups and therefore subject to multiple overlapping reserve requirements. Only units can generate reserve, but connections can move reserve from one node to another (therefore, there is no impact if the nodes are in the same reserve group, but it can be useful to import reserve from outside the group).

## What fails in a large_failure requirement

A plant can have several subunits: generators, boilers or turbines of `virtual_unitsize`. A connection can have several circuits, a built-in storage several `number_of_existing_storages`. (A *subunit* is one of them, because *unit* is the whole plant. A *circuit* is one of several parallel units of any connection, also of a pipeline.) `large_failure_method` of the `unit`, `storage` or `connection` says how much of it fails at once. The examples are for a plant of 3 × 100 MW with a `large_failure_ratio` of 1:

| `large_failure_method` | What the reserve covers | At an output of 0 / 90 / 240 / 300 MW | For |
|---|---|---|---|
| *whole_flow* (default) | all of the flow | 0 / 90 / 240 / 300 | units, storages, connections |
| *full_subunit_always* | one full subunit, in every time step in which one is available | 100 / 100 / 100 / 100 | units, storages |
| *full_subunit_when_online* | one full subunit while any subunit is online | 0 / 100 / 100 / 100 | units with *integer* start-ups |
| *equal_subunit_share*, *equal_circuit_share* | the flow divided by the subunits (circuits) in service | 0 / 30 / 80 / 100 | units, storages; connections |
| *exact_subunit* | the flow, but at most one full subunit | 0 / 90 / 100 / 100 | units, a few time steps only |

**Which method fits:**

| Plant | Method | Why |
|---|---|---|
| All subunits can fail together: one fuel supply, one grid connection, one control system, two circuits on the same towers | *whole_flow* | The only method that covers a common cause. It asks for the most reserve when the plant runs at more than one subunit. In the tests it raised the cost by about 4 to 6 % where capacity for reserve was plentiful, and more than doubled it where reserve was short. |
| Several independent subunits, *integer* start-ups | *full_subunit_when_online* | Never too little. The cost was within about 0.1 % of that of *exact_subunit*. It adds a yes/no variable per plant and time step. A week of hours took from seconds to five minutes, and longer in one of five cases, much as with *whole_flow*. |
| Several independent subunits, *linear* start-ups or none; investment solves | *full_subunit_always* | Never too little for capacity that exists, and no more variables. The cost was at most 1 % higher than with *full_subunit_when_online*, but 1 to 5 % higher where wind lets the large plants stop: the reserve is asked for all the same. |
| A line or link with several circuits, a pipeline with parallel pipes | *equal_circuit_share* | Parallel circuits share the flow, so this is right when they fail one at a time. The method also says what fails in [N-1 security](groups.md#n-1-security). |
| A plant whose subunits always run alike, or at full output | *equal_subunit_share* | Right then, and the fastest. Otherwise it is **too low at part load**: in the tests by up to 70 % of a subunit, in a third to a little more than half of the hours (35 to 55 %). |
| A snapshot of a few time steps, or a very small system | *exact_subunit* | Neither too much nor too little, but a solve with it is an integer problem with a yes/no variable for each requirement and time step, and slow. Weeks of hours that took seconds to minutes with the other methods were often not solved in five minutes. |

(The numbers are from three synthetic systems of 5 to 18 plants over a week, solved with HiGHS on one thread. Take them as a rough guide.)

**Details**

- **Size.** The methods other than *whole_flow* need `virtual_unitsize`, the size of one subunit; without it they are an input error. A built-in storage always has its `unit_size_flow`.
- **Subunits in service** are the existing ones × `availability`; an `availability` above 1 makes no more of them. Of a connection they are the circuits that [N-1 security](groups.md#n-1-security) uses too: of one that the solve can retire in whole units, the fewest that it can leave, at least 1. With `availability` 0.667 a plant of 3 × 100 MW that produces 200 MW runs two full subunits: the equal share is 100 MW. Below one subunit in service the methods with a full subunit ask for that part only (`availability` 0.2: 60 MW), and for nothing at 0, unless subunits can be online and draw power there (*A full subunit*, below). A profile does not change the number: all turbines of a wind farm run at part load.
- **Own reserve.** What fails takes its own reserve with it. *whole_flow*: all reserve that the plant holds does not count. Equal shares: the reserve divided by the subunits. A full subunit holds none, so with the methods of a full subunit all reserve counts, also that of the plant's other subunits; *exact_subunit* covers the output and the own reserve together, but at most one full subunit.
- **A full subunit** loses `virtual_unitsize` × `large_failure_ratio`, or × `reliability` where the plant can hold this reserve itself and its `reliability` is larger. For downward reserve it loses its input at full load. A unit with several inputs in the group shares that input among them, up to the `input_share_max` of each and first where the ratio is largest; with a *piecewise_linear* curve or a delay each input counts in full. A subunit that is online but not available (kept by `min_uptime` or fixed by an earlier solve) still draws the idle input of its *min_load_efficiency* or of its *piecewise_linear* curve: that counts too, up to one full subunit. At `availability` 0 it counts only where a subunit can be online then: not with a `min_load` above 0, because a subunit online must produce at least that, and not for a unit without start-ups.
- **Flows that the size of the unit does not limit.** An input or output with `conversion_flow_coeff` 0 is no part of a full subunit: its size says nothing about such a flow. Reserve that the unit holds there counts with one subunit's share, at most `max_share` × `virtual_unitsize` × `reliability`. A `large_failure_ratio` on such a flow is an input error with *full_subunit_always*, *full_subunit_when_online* and *exact_subunit*. Use *whole_flow*, which counts what flows, or leave the ratio out there. (In a unit with one input and one output both are one flow, so a coefficient of 0 at one of them counts for both.)
- **Upward reserve at an input.** A unit that can hold upward reserve at its input (it would use less) counts as if a full subunit held as much of it as its input at full load, on top of its output. With a `min_load`, or where `reliability` is above the ratio, one subunit cannot reach both, so the methods of a full subunit then ask for more than it can lose: the safe side.
- **Start-ups and solves without integers.** *full_subunit_when_online* needs `startup_method` *integer*. With *linear* start-ups or without them it works as *full_subunit_always*. So do *full_subunit_when_online* and *exact_subunit* in a solve whose `reduce_unit_detail_method` leaves out integers. The first does so too for downward reserve of a unit with a `delay` that holds none of it at its input (`reliability` 0), because it can draw power before a subunit is online. Note W-0114 in the run log names the units. An investment solve of that kind never plans with less reserve for them than the dispatch solve after it asks for, but for capacity that it decides itself (next point).
- **Capacity that the solve decides.** Subunits that earlier solves built count as existing ones. In the solve that builds, retires or extends the life of a plant the number of its subunits is not known in advance:
    - *full_subunit_always*: one full subunit where at least one exists in any case. A new plant, one that the solve can retire and one that it can keep beyond its lifetime **fail as a whole** there, as with *whole_flow*, and ask for nothing while they are not built. With an output of 240 MW from a new plant that is 240 MW in the investment solve and 100 MW in the dispatch after it.
    - *full_subunit_when_online*: one full subunit as soon as one is online, also of a new plant. Give the investment a limit: warning W-0116 names a unit that can have more than 100 000 subunits, because the solver cannot tell one of so many from none.
    - Equal shares: divided by the subunits that exist before the solve, so a new plant fails as a whole. Those that the same solve retires still count. A connection keeps the number of circuits that it had, also when the solve extends its life or builds again what is gone.
    - *exact_subunit*: what the solve builds fails together with one of the existing subunits.
- **The size of the problem.** *exact_subunit* has a yes/no variable per plant, requirement and time step, but none for a plant with one subunit available or one that a `lower_limit` or `fixed` profile keeps at one full subunit or more. Note W-0115 in the run log gives their number in a solve of more than three days.
- **Margins.** A `large_failure_ratio` above 1 raises the requirement of every method: 1.2 asks for 20 % more. If a certain subunit always runs at full output, its size can be a `reservation` of the same group instead, with a `reserve_method` that has both.

## Reserve that must come through the lines

A large_failure requirement asks only for enough reserve in the group. It does not ask whether the lines can bring it to the place of the failure. The how-to [N-1 security and new lines](../how_to/n_1_security.md) has an example of the difference, and one of a [requirement without a network model](../how_to/n_1_security.md#how-to-cover-the-loss-of-an-interconnection-without-a-network-model). In a DC power-flow network with `transfer_method` *dc_power_flow_n_1* that is checked: see [Outages that take power away](groups.md#n-1-security). There only the reserve that can come counts for the failure of a unit, storage or `is_DC` connection, and for the failure of a line that splits the network only the reserve on the side that loses its power ([Outages that split the network](groups.md#n-1-security)). In a solve that decides on lines in whole units, reserve behind such a line counts only when the line is there. A unit with a [`fixed_flow_share`](units.md#properties-of-unit-inputnode-and-unit-outputnode-entities) over several nodes of the network fails and brings its reserve in these shares. The reserve price then includes the cost of the lines: it is the cost of one more MW at the node of what fails.

The model tests this with a hypothetical use of the reserve after each outage. No flow in the results changes, and the reserve stays a reservation.

**New lines beside a failing line.** In a DC power-flow network a new AC line in whole units (`capacity_integrality_method` *integer*) that joins the same two sides as a line with a `large_failure_ratio` takes over a part of its flow when that line fails. Its free capacity then counts beside the reserve in the requirement of this failure, with N-1 security or without it, and also in the solves after the one that builds it: see [A new line beside a line that splits the network](groups.md#n-1-security). In the results it is in *counted*, not in *provided*: a requirement of 40 MW can be met with 30 MW of reserve.

## Reserves in market stages

For `reserve` entities:

- `realization_release_method` - [choice] `keep` (default) or `release`. Only for a `market_design` solve (extension *complex solves*): with `keep` the realization (the last stage) holds the awards and meets the reserve requirement as the other stages do; with `release` the realization drops this reserve's requirement and holds its awards at zero at the time steps it realizes, so the capacity the earlier stages held back (`fixes` `reserve`) produces energy; without such fixes the realization simply holds none of this reserve there. The time steps a realization roll looks ahead past its realized ones keep the requirement and the awards. Other solves ignore it. Constant.

A stage holds a fixed reserve award whatever its own requirement for that reserve (more than it needs is still held; a higher requirement is met by the other providers or left short). See the market stage parameters in [Entities and time](entities_and_time.md) for how awards are lowered when a stage cannot hold them.

## Reserve groups

For `reserve__upDown__group` entities:

- `reserve_method` - Choice of reserve method (`no_reserve`, `timeseries_only`, `dynamic_only`, `large_failure_only` or their combinations). A dynamic or large_failure requirement needs no `reservation`: it applies once a unit or connection at a node of the group has an `increase_reserve_ratio` (dynamic; or the group has one) or a `large_failure_ratio` (large_failure) for this reserve.
- `reservation` - [MW] Amount of reserve required. Used only with a `reserve_method` that has `timeseries`. Constant, period, time, period+time or stochastic time.
- `penalty_reserve` - [CUR/MW per hour] Penalty cost for not fulfilling the reserve requirement, per MW of shortfall and hour. Constant. Default 5000 (applied to every reserve group without a value of its own, so a reserve requirement is never free to leave unmet). The unmet part (reserve shortfall) can cover the whole requirement of every method and is always priced with this penalty: for a timeseries requirement the shortfall is at most `reservation`; for a dynamic requirement at most the sum of the participating flows' capacities × `increase_reserve_ratio` (at a node a unit consumes from, its full-load input), plus the group's demand term; for a large_failure requirement at most the largest failing unit's or connection's capacity × `large_failure_ratio`, or the part of it that its `large_failure_method` lets fail (summed over its flows into the group, or the full-load input it draws from the group for downward reserve) (capacity = existing plus the most that can be invested by that period; with unlimited investment `max_flow_for_unconstrained_variables` is used). A group combining methods adds these up.
- `increase_reserve_ratio` - [factor] For a group with a dynamic `reserve_method`: in each time step the requirement increases by this ratio times the demand of the group's nodes in that step (the negative part of each node's inflow, in MW: the step's inflow divided by the step duration; a node with positive inflow does not count and does not offset another node's demand). The extra demand of an `energy_margin` does not count: the requirement follows the real demand. Ignored (with a warning) for other methods. Constant.
- `reserve_duration` - [hours] Time span over which committed reserve power must be sustainable from storage. Constant. Absent or 0 means the reserve is instantaneous-power-only (legacy behaviour); no storage-energy coupling is added.

### Storage-backed reserve energy adequacy (`reserve_duration`)

By default a reserve reservation only withholds *power* (MW of headroom) from
the provider. `reserve_duration` additionally requires the provider to hold
enough *energy* to actually sustain that committed power for the given number
of hours, when the provider draws on (upward reserve) or charges into
(downward reserve) a storage node. This is a single-scalar simplification of
Backbone's duty-cycle formulation (self-discharge over the window is ignored
in this first version).

For each committed reserve MW the required energy is `reservation_MW ×
reserve_duration`, corrected by the provider's efficiency:

- **Upward / discharge** — the storage node is the provider's *source*, so the
  energy drawn is divided by the efficiency (`÷ η`): a lossy discharge must
  draw more stored energy to deliver the same MW. The stored energy floor is
  `v_state · unitsize ≥ Σ reservation_MW · reserve_duration / η`.
- **Downward / charge** — the storage node is the provider's *sink*, so the
  energy stored is multiplied by the efficiency (`× η`): a lossy charge stores
  less per MW of charging. The free-headroom bound is
  `v_state · unitsize + Σ reservation_MW · reserve_duration · η ≤ capacity`
  (with the same invest/divest capacity replication as the storage state
  bound).

A unit with several inputs or outputs (an indirect unit) is a provider of the
same kind when one of its inputs (upward reserve) or outputs (downward reserve)
is a storage node. The floor then takes the whole change of the unit's input
(output) from (into) that storage node, the safe side: the energy is
`reservation_MW × reserve_duration ÷ η` (upward) or `× η` (downward), multiplied
by the ratio of the `conversion_flow_coeff` of the reserve node's flow to that
of the storage node's flow (upward: output coefficient ÷ input coefficient;
downward: input coefficient ÷ output coefficient; 1 with the defaults). An
input or output with a `conversion_flow_coeff` of 0 is not part of the
conversion and is not paired.

The coupling is storage-only: reserve provided by non-storage units (e.g. a
gas turbine drawing on a fuel commodity) is unaffected. The obligation uses the
provider's full committed MW — the trust derating (`reliability`) is
deliberately excluded, since the physical energy required is independent of how
much of the reservation is counted towards the requirement.

Limitation under representative periods: the constraints reference the
state inside each representative block (`v_state`) only. Under the
representative-period *blended-weights* storage modes that state is the block's
own level, from a start the solve chooses for the block: it can be high while
the level of the base periods the block stands for is low.  That level is
bounded through the block's highest and lowest state (see Storages), not at
the reserve's time steps, so `reserve_duration` couples reserve to the block's
own level only.

## Reserve provision by units

For `reserve__upDown__unit__node` entities (active by default; to leave a link out of a scenario without deleting
it, make it inactive in an alternative of the scenario, as for any entity; the same holds for the storage and
connection links below):

- `max_share` - [factor] Maximum share of the unit's capacity at this node that can be held as this reserve: `max_share` × built capacity (existing + invested − retired), also for units with online variables (their online capacity limits the reserve separately, see below). At a node the unit consumes from, the capacity is the unit's full-load input there (for a unit with one input and one output: capacity / efficiency; for a unit with several inputs: `input_share_max` × full-load input). At a node with a [`fixed_flow_share`](units.md#properties-of-unit-inputnode-and-unit-outputnode-entities) it counts times that share, and the reserve at these nodes keeps the shares. The default is 1, the whole capacity; 0 offers no reserve. Constant.
- `reliability` - [factor] The share of the reservation that is counted to reserves (sometimes reserve sources are not fully trusted). Constant.
- `increase_reserve_ratio` - [factor] The reserve requirement is increased by the flow between the unit and the node multiplied by this ratio, for upward and downward reserve alike. At a node the unit consumes from, the flow is what the unit draws there (output / efficiency, as in the node balance). Constant.
- `large_failure_ratio` - [factor] Each unit using the N-1 failure method will have a separate constraint to require sufficient reserve to cover a failure of the unit generation (multiplied by this ratio); for downward reserve, the loss of the consumption the unit draws from the group's nodes (output / efficiency). How much of the unit fails at once is its `large_failure_method` (see [What fails](#what-fails-in-a-large_failure-requirement)), by default all of it. The own reserve of what fails does not count towards covering the failure. Constant.

A unit can only offer reserve that reduces its flow as far as its flow allows: downward reserve at a node the unit feeds, and upward reserve at a node the unit consumes from (a consumption cut), cannot exceed the flow, and for an online unit cannot take the sum of its outputs below `min_load` × online capacity, nor, for a unit with two or more outputs, an output with `min_share_of_min_load` below its own floor. The effective limit is the smaller of this and `max_share` × capacity. An upward reserve at the input node of a unit with one input and one output is converted to output flow by the unit's efficiency. A unit with several outputs or inputs that offers upward reserve at an input node is only kept from cutting that input below zero; together with downward reserve on its outputs it can then end up below `min_load`.

Reserve that raises a unit's flow needs headroom: upward reserve at a node the unit feeds and downward reserve at a node it consumes from (consuming more) cannot exceed the free capacity of that flow (built capacity; online capacity for a unit with online variables), so a unit at full consumption offers no downward reserve at its input, and an offline unit none. A downward reserve at the input node of a unit with one input and one output is converted to output flow by the unit's efficiency, and it counts together with the upward reserve at the output against the unit's capacity and ramp room (as do the two that lower the flow, against the flow above `min_load`), although one change of the unit could serve both. A unit with several inputs is only kept within that input's capacity, and its upward reserve at an output and downward reserve at an input (both "burn more") are each checked against the unit's capacity separately, not together. The effective limit is the smaller of these and `max_share` × capacity. A connection's reserve at a node is limited by its net position there: upward reserve by its free capacity towards the node plus the flow it sends away from the node (which it can stop), downward reserve by the flow it brings to the node plus its free capacity away from it (power at the node, after losses). A one-way connection can therefore offer upward reserve at its sending node only up to what it draws there. For a connection with online variables the online capacity counts; for an *exclusive_mip* connection, the capacity of the direction it is set to.

An `upper_limit` or `lower_limit` profile of a connection limits its reserve at both of its nodes: the profile must still hold if the reserve were used. A one-way line of 100 MW with an `upper_limit` of 0.5 that sends 40 MW can hold 10 MW of upward reserve at its receiving node and 10 MW of downward reserve at its sending node (before losses). On a two-way line, using the reserve could also stop or raise the flow in the other direction. At the node where the limited flow arrives this is not counted, neither for upward reserve under an `upper_limit` nor for downward reserve under a `lower_limit`, so the line can hold less there than it is able to, except on a *no_losses_no_variable_cost* connection. For a line with online variables the flow in the other direction counts only up to the online capacity.

A `fixed` profile is an `upper_limit` and a `lower_limit` at once, for units, connections and storages. The flow has no headroom, so it offers no reserve, upward or downward; a warning (W-0113) names the reserve links that can offer nothing. A unit with several outputs or fuels, or a storage that both charges and discharges, still offers reserve with its other flows (for a unit, see below: not when all its fuels or all its outputs are fixed). The fixed flow still counts in a dynamic or large_failure requirement. To hold reserve on such a flow, use `upper_limit` or `lower_limit`, or put a fee on the profile.

A profile also limits the reserve at the other end of a unit, with every `profile_method`, because using the reserve would take more or less fuel. A reserve is only a reservation: it changes no flow, neither of the fuel nor of another output, nor of the lines ([N-1 security](groups.md#n-1-security) checks what a use of the reserve would do to them). It needs room: if it were used in full, there would have to be flows that keep all the profiles. In a unit with one input and one output, a profile at either node limits the reserve at both. In a unit with several flows, the room is what all flows at the other end could do together:

- **Reserve at an output.** Upward reserve needs room for the fuel that its use would take. When every fuel has an upper limit (`upper_limit` or `fixed`), the room is what the fuels leave together: a CHP plant with an efficiency of 0.5 and an `upper_limit` of 120 MW on its only fuel can have at most 60 MW of output and upward reserve together. A fuel without an upper limit could supply the rest, so there the reserve is not limited. Downward reserve needs room to burn less: each fuel could go down to its lower limit (`lower_limit` or `fixed`), and to 0 without one. With one of two fuels fixed at 60 MW, that plant's output less its downward reserve is at least 30 MW. The other outputs count with the flow that they have.
- **Reserve at an input.** Here the room is in the outputs. When every output has an upper limit, downward reserve (the possibility to consume more) is limited to what they leave; an output without one could take the rest, up to the unit's capacity. Upward reserve (the possibility to consume less) is limited by the lower limits of the outputs. The other inputs count as far as they could give way or take over within their own profiles.

One possible change of the unit covers the reserve at both its ends, so the profiles are checked for each end on its own. A CHP plant or a *piecewise_linear* unit of 100 MW at standstill, with an efficiency of 0.5 and at most 120 MW of fuel, can hold 60 MW upward at its output and 120 MW downward at its fuel. In other units with one input and one output the capacity counts the two together (see above): such a unit can hold 40 MW and 120 MW.

Simplifications of these limits:

- An input or output with a `conversion_flow_coeff` of 0 does not count, as it needs no fuel and gives no output. A unit with a `delay` (its input belongs to other time steps) or with a negative `conversion_flow_coeff` has only the limits at the node of each profile.
- An input without an upper limit is taken to be able to supply everything, also with an `input_share_max` below 1, and an output without one to take the whole capacity, also with a `max_share_of_capacity` below 1.
- An `input_share_min` is not counted. A plant of 100 MW with an efficiency of 0.5 that must take at least half of its input from each of two fuels, one of them fixed at 60 MW, produces 60 MW. It can still hold 40 MW upward and 30 MW downward, although neither could be used.
- A ratio between the outputs that a user constraint sets, as in a backpressure CHP plant, is not counted either: the room does not include the heat that would rise with the power. With at most 120 MW of fuel, an efficiency of 0.5 and twice as much heat as power, 20 MW of power is possible (with 40 MW of heat). At standstill the plant can still hold up to 60 MW of upward reserve at its power output.
- For a *piecewise_linear* unit with two or more lines in its curve, upward reserve at its outputs follows the curve. Its downward reserve and all reserve at its inputs count the line of the curve that is on the safe side: the unit can hold less, or pay more fee, than the curve would need. A unit that burns more fuel than its curve cannot offer the difference as reserve.

With a [compliance fee](../compliance_fees.md) on the profile, reserve beyond the profile pays the fee as a flow beyond it does: upward reserve of a unit fixed at 60 MW with a `fee_above` of 35 CUR/MWh costs 35 CUR for each MW and hour it is held, whether it is used or not. The reserve price shows it. Where several profiled flows could give the room for the reserve, the cheapest fee counts. For the reserve at both ends of a unit the fee is paid once, as one change of the unit would cover both. `fee_above` prices what raises the flow above the profile, `fee_below` what lowers it below; a side without a fee stays hard.

A unit with online variables (a `startup_method` other than `no_startup`, or a `minimum_time_method` other than *none*) holds upward reserve only from its online capacity: at a node the unit feeds, its output plus the upward reserve it holds there cannot exceed its online capacity (× `max_share_of_capacity`), and for a unit with several outputs the sum of its outputs plus the upward reserve held at them cannot exceed its online capacity; both also stay within the built capacity × availability, as for every unit. An offline unit therefore offers no upward reserve, and an upward reserve requirement can make it worth committing a unit. This is a simplification: offline units are assumed unable to start within the reserve's activation time (reserve activation time versus unit start-up time is not modelled yet). Units without online variables are limited by their built capacity.

A unit with ramp limits (`ramp_method` `ramp_limit` or `both`) can hold upward reserve only within its upward ramp room of the time step after the change of its flow from the previous step, and downward reserve within its downward ramp room: the flow plus the upward reserve may rise from the previous step's flow by at most `ramp_speed_up × 60 × (average duration of the two steps) × capacity`, and the flow minus the downward reserve may fall by at most the same with `ramp_speed_down` (so a unit ramping down in a step can hold more upward reserve in it). "Consume more" downward reserve at a node the unit consumes from uses the ramp room of that input (an upward input ramp), converted by the efficiency on a unit with one input and one output; upward reserve there (consume less) uses the downward room. In the first step of a solve, and after a gap in the timeline, the reserve alone is limited to one step's room, using the online capacity for a unit with online variables. For units with online variables the reserve uses the ramp room of the unit's online capacity: a unit starting or stopping in a step is limited by its startup / shutdown output there instead (see the how-to on start-ups), not by any extra room from declaring the start or stop itself. The ramp room is per model step; the reserve's activation time is not considered.

## Reserve provision by storages

A built-in storage (any `storage_method` but *node_is_the_storage*) provides reserve at its node with
`reserve__upDown__storage` entities (reserve, upDown, storage). The node is the storage's own node (`storage__node`).
A *node_is_the_storage* storage provides no reserve of its own: give the reserve to the units and connections of its
node (a `reserve__upDown__storage` on it is an error).

- `max_share` - [factor] Largest share of the storage's flow capacity at the node that can be held as this reserve. That is of its flow capacity (`unit_size_flow` × number of units). The default is 1, the whole capacity; 0 offers no reserve. Constant.
- `reliability` - [factor] The share of the reservation that is counted to reserves. Constant.
- `increase_reserve_ratio` - [factor] The reserve requirement grows by this ratio times the storage's flows at the node: its discharge and its charging draw. Constant.
- `large_failure_ratio` - [factor] With a large_failure method, the reserve must cover the loss of the storage's discharge into the node (upward reserve) or of its charging draw (downward reserve) times this ratio. How much of the storage fails at once is its `large_failure_method` (see [What fails](#what-fails-in-a-large_failure-requirement)), by default all of it. The own reserve of what fails does not count. Constant.

A storage's upward reserve is its free discharge capacity plus the charging it can stop, and its downward reserve
the discharge it can stop plus its free charging capacity. After the reserve is used, charge and discharge stay
within the storage's flow capacity: with *round_trip_combined_limit* they keep sharing it, and with
*round_trip_exclusive_mip* the storage holds reserve only in the direction it is set to in the step (while it
charges, its upward reserve is the charging it can stop). A built-in storage provides as a connection to its node
does (its net position). A charge or discharge profile of a built-in storage holds after the reserve is used: with a discharge `upper_limit` its
upward reserve is the charging it can stop plus the discharge the profile leaves free, with a charge `upper_limit`
its downward reserve is the discharge it can stop plus the charging the profile leaves free; a `lower_limit` keeps
the profiled flow from dropping below it, and the reserve then comes from the other direction (a *charge_only* or
*discharge_only* storage has none, nor has a *round_trip_exclusive_mip* one in that step: it can stop only what is above
the limit; with *round_trip_combined_limit* the other direction has the capacity that the limit leaves). With a `fixed`
profile both hold: a fixed discharge leaves the charge that the storage can stop or add. With profiles on both flows the
reserve is what the two leave together: none, when both are fixed.
`reserve_duration` works as for a storage node: the storage holds the energy for its upward reserve (divided by the
discharge efficiency) and the room for its downward reserve. The charging it can stop also counts as discharged
energy there (as for any connection).

In the results, a storage's reserve is under the storage's name in the process reserve tables
(`process__reserve__upDown__node__dt`, `process__reserve__upDown__node__d_average` and the group providers in
`reserve__group__provider__dt`), and in `results.sqlite` as
`storage__reserve__upDown` (`reservation_t`, `reservation_average`; the node is the storage's).

## Reserve transfer by connections

For `reserve__upDown__connection__node` entities:

- `max_share` - [factor] Maximum share of the connection's built capacity (existing + invested − retired) that can be held as this reserve at this node. The default is 1, the whole capacity; 0 offers no reserve. Constant.
- `reliability` - [factor] The share of the reservation that is counted to reserves (sometimes reserve sources are not fully trusted). Constant.
- `increase_reserve_ratio` - [factor] The reserve requirement is increased by the flow between the connection and the node, in either direction, multiplied by this ratio, for upward and downward reserve alike (at the node the connection takes from: the flow it draws there, including its losses; a *no_losses_no_variable_cost* or DC power-flow connection's reverse flow counts too). Constant.
- `large_failure_ratio` - [factor] Each connection using the N-1 failure method will have a separate constraint to require sufficient reserve to cover a failure of the connection (multiplied by this ratio): for upward reserve the loss of its flow into the group's nodes, for downward reserve the loss of the flow it draws from them, in either direction (a *no_losses_no_variable_cost* or DC power-flow connection's reverse flow counts too). How much of the connection fails at once is its `large_failure_method` (see [What fails](#what-fails-in-a-large_failure-requirement)), by default all of it. The own reserve of what fails does not count towards covering the failure. Constant.
