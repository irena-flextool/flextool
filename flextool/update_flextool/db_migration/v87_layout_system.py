"""The data version 87 description layout of the other classes: part of
:data:`.v87_layout.V87_DESCRIPTION_LAYOUT`, which says how the step applies it."""
from __future__ import annotations

#: ``{(class, name): (old text, laid-out text)}``; one line of source per line of the laid-out text.
LAYOUT: dict[tuple[str, str], tuple[str, str]] = {
    ("commodity", "co2_content"): (
        "[tCO2/MWh] Constant.",
        "[tCO2/MWh] CO2 content of the commodity, e.g. 0.2 for natural gas.\n"
        "- Constant."),
    ("commodity", "price"): (
        "[CUR/MWh or other unit] Price of the commodity. Constant, period, time or stochastic time. A stochastic-time price is read per forecast when a node of the commodity is in a group with include_stochastics; otherwise every forecast reads the price of the realized branch.",
        "[CUR/MWh or other unit] Price of the commodity.\n"
        "- A stochastic-time price is read **per forecast** when a node of the commodity is in an `include_stochastics` group.\n"
        "- Constant, period, time or stochastic time."),
    ("commodity", "price_ladder_annual"): (
        "[CUR/MWh; MWh/a] Stepped supply curve for price_method price_ladder_annual. Map of tier → price and quantity (optionally per period). Quantity is per year; a shorter solve gets its share by the hours it covers. quantity = inf can be used to mark an unlimited last tier.",
        "[CUR/MWh; MWh/a] Stepped supply curve of the commodity, with a quantity per year for each tier.\n"
        "- **Works only** with `price_method` `price_ladder_annual`.\n"
        "- A shorter solve gets its **share** of the quantity by the hours it covers.\n"
        "- Quantity `inf` marks an **unlimited** last tier.\n"
        "- Index: tier, value: price and quantity, optionally under period."),
    ("commodity", "price_ladder_cumulative"): (
        "[CUR/MWh; MWh] Stepped supply curve for price_method='price_ladder_cumulative'.  2d map with rows 'tier,price,quantity' — one row per tier, giving the tier's unit price and its cumulative quantity cap.  1-based integer tier index.  quantity=inf marks an unbounded tail tier.  Period-agnostic — the cap is a single total across the full model horizon.",
        "[CUR/MWh; MWh] Stepped supply curve of the commodity, with a quantity over the whole model for each tier.\n"
        "- **Works only** with `price_method` `price_ladder_cumulative`.\n"
        "- Quantity `inf` marks an **unlimited** last tier.\n"
        "- Rolling solves **carry** the remaining quantities on.\n"
        "- Index: tier, value: price and quantity."),
    ("commodity", "price_method"): (
        "[choice] How the commodity's price enters the LP.  'price' = scalar or time-series price x flow (current behaviour); 'price_ladder_annual' = stepped supply curve with a per-year quantity cap per tier; 'price_ladder_cumulative' = stepped supply curve with a total-model quantity cap per tier (handoff-carried across rolling solves).",
        "[choice] How the price of the commodity enters the model.\n"
        "- `price` (default): each MWh costs **`price`**.\n"
        "- `price_ladder_annual`: a **stepped supply curve** with a quantity per year for each tier.\n"
        "- `price_ladder_cumulative`: a stepped supply curve with a quantity over the **whole model** for each tier."),
    ("commodity", "unitsize"): (
        "[MWh] Per-commodity scaling coefficient applied to the v_trade tier variable when the commodity uses the price-ladder feature (gated by commodity.price_method = price_ladder_annual or price_ladder_cumulative).  When set, v_trade is expressed in user-MWh divided by this value; pick the unitsize so the largest tier quantity sits at O(10) in the scaled LP.  The coefficient multiplies v_trade in the commodity_ladder_balance LHS, the per-tier cap LHS, and the per-tier objective term.  When absent (the default), the price-ladder consumer substitutes 1.0 internally so v_trade is in user-MWh (identity scaling).  Ignored entirely when commodity.price_method is not a price_ladder_* value.",
        "[MWh] Scaling of the trade variable of a price ladder, e.g. 1000.\n"
        "- **Works only** with `price_method` `price_ladder_annual` or `price_ladder_cumulative`.\n"
        "- Pick it so that the largest tier quantity is **about 10** units.\n"
        "- **No value** means 1, no scaling.\n"
        "- Constant."),
    ("constraint", "constant"): (
        "[the constraint's own unit] Right-hand side of the user constraint. A period map gives each period its own value; it must cover every period of the solve. Constant or period. inf (sense less_than) or -inf (greater_than) means no constraint in that period.",
        "[the constraint's own unit] Right-hand side of the user constraint.\n"
        "- A **period map** must cover every period of the solve.\n"
        "- `inf` (`less_than`) or `-inf` (`greater_than`) means **no constraint** in that period or window.\n"
        "- Time maps work **only** with `window_total`, which takes the value at each window's first step.\n"
        "- Constant, period, time or period+time."),
    ("constraint", "constraint_period_method"): (
        "[choice] How the user constraint is applied in time. per_timestep (default): a row for every time step (a constraint with only capacity terms has one row per period). period_total: one row per period over the sum of the time steps, each step's terms times its duration and weight, annualised (divided by the period's share of a year): flows count in MWh per year and units online in unit-hours per year; capacity terms and their existing capacity are multiplied by the hours of the year, and constant is per year. A state coefficient is not allowed. In a rolling solve the row is written only in a roll that realizes the whole period; otherwise the solve leaves it out with a warning. Constant.",
        "[choice] How the user constraint is applied in time.\n"
        "- `per_timestep` (default): one row **per time step**, or per period with only capacity terms.\n"
        "- `period_total`: one row **per period** over the annualised sum of its time steps.\n"
        "- `window_total`: one row **per window** of `constraint_window` hours over the window's total.\n"
        "- `period_total` and `window_total` do **not allow** a state coefficient."),
    ("constraint", "is_enabled"): (
        "[yes/no] Whether the entity is enabled. Set to 'no' to disable without deleting the entity. Constant.",
        "[yes/no] Whether the user constraint is in the model.\n"
        "- `no` **leaves it out** without deleting the entity."),
    ("constraint", "sense"): (
        "[choice] The sense of the constraint ('greater_than', 'less_than' or 'equal').",
        "[choice] How the left side of the user constraint compares with the constant.\n"
        "- `equal` (default): the left side **equals** the constant.\n"
        "- `greater_than`: the left side is **at least** the constant.\n"
        "- `less_than`: the left side is **at most** the constant."),
    ("flowGroup", "flow_aggregator"): (
        "[choice] Choice of flow-aggregation method for this flowGroup: 'none' (used for flow limits only, no aggregated output), 'dispatch_plots_only' (used as an aggregated flowGroup within 'print_dispatch' group of nodes - do not include one flow in multiple flow aggregators to avoid double counting), 'standalone_aggregator_only' (just make time series available for manual output processing / simple plots), 'both'.",
        "[choice] Whether the flows of the flowGroup are aggregated for output.\n"
        "- `none` (default): the flowGroup only **limits flows**, without aggregated output.\n"
        "- `dispatch_plots_only`: the flows show **as one item** in the dispatch plots of `print_dispatch` groups.\n"
        "- `standalone_aggregator_only`: the aggregated flow is a **time series** of its own, for output processing.\n"
        "- `both`: the flowGroup gives **both** outputs.\n"
        "- Put each flow in **one** dispatch aggregator only, to avoid double counting."),
    ("flowGroup", "max_cumulative_flow"): (
        "[MW] Largest allowed average flow into the group. A constant gives one limit per solve; a period map gives one limit per period. Average flow times the weighted hours gives the energy limit. Constant or period. inf means no limit in that period.",
        "[MW] Largest average net flow into the group over a solve or a period.\n"
        "- A **constant** limits each period and the whole model, a **period map** each period.\n"
        "- The energy limit is the average flow times the **weighted hours**.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("flowGroup", "max_instant_flow"): (
        "[MW] Maximum instantenous flow for the aggregated flow of all group members. Constant, period, time or period+time. inf means no limit in that period or time step. With a solve's new_stepduration, a solve step that combines inf time steps with finite ones has no limit for the whole solve step (a warning says so).",
        "[MW] Largest net flow into the group in each time step.\n"
        "- `inf` means **no limit** in that period or time step.\n"
        "- Constant, period, time or period+time."),
    ("flowGroup", "min_cumulative_flow"): (
        "[MW] Smallest required average flow into the group. A constant gives one limit per solve; a period map gives one limit per period. Average flow times the weighted hours gives the energy limit. Constant or period. -inf means no limit in that period.",
        "[MW] Smallest average net flow into the group over a solve or a period.\n"
        "- A **constant** limits each period and the whole model, a **period map** each period.\n"
        "- The energy limit is the average flow times the **weighted hours**.\n"
        "- `-inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("flowGroup", "min_instant_flow"): (
        "[MW] Minimum instantenous flow for the aggregated flow of all group members. Constant, period, time or period+time. -inf means no limit in that period or time step. With a solve's new_stepduration, a solve step that combines -inf time steps with finite ones has no limit for the whole solve step (a warning says so).",
        "[MW] Smallest net flow into the group in each time step.\n"
        "- `-inf` means **no limit** in that period or time step.\n"
        "- Constant, period, time or period+time."),
    ("group", "base_MVA"): (
        "[MVA] Base power for the per-unit system used in DC power flow. Default 100. susceptance = base_MVA / reactance_pu.",
        "[MVA] Base power of the per-unit system in DC power flow, e.g. 100.\n"
        "- The susceptance of a line is this **divided by** its `reactance`.\n"
        "- **No value** means 100.\n"
        "- Constant."),
    ("group", "candidate_precapacity_to_avoid_big_m"): (
        "[MW] Small pre-existing capacity assigned to investment candidate connections in DC power flow groups that have zero existing capacity. This avoids the need for big-M / MIP constraints by ensuring the angle constraint is always active. Default 0.1 MW. The value should be small enough to not affect results but large enough for numerical stability.",
        "[MW] Not applied by the model: a DC line without existing capacity carries no flow until invested in.\n"
        "- Give such a line a **small `existing`** yourself, e.g. 0.1 MW.\n"
        "- Constant."),
    ("group", "capacity_margin_absolute"): (
        "[MW] Capacity the group needs above its demand at every time step of an investment period. Used only with capacity_margin_method absolute. No value means 0 (the demand must still be covered). Constant or period. -inf means no capacity-margin requirement in that period.",
        "[MW] Capacity the group needs above its demand in each time step of an investment period.\n"
        "- **Works only** with `capacity_margin_method` `absolute`.\n"
        "- **No value** means 0: the demand must still be covered.\n"
        "- `-inf` means **no requirement** in that period.\n"
        "- Constant or period."),
    ("group", "capacity_margin_method"): (
        "[choice] Whether the group needs a capacity margin in investment solves, and how the margin is given. none (default): no margin. absolute: capacity_margin_absolute MW. relative_of_peak_demand: capacity_margin_relative times the group's peak demand in the period. At every time step of an investment period, the capacity of the group's firm units (capacity x availability x capacity_max_coeff) and VRE units (capacity x profile x availability) must cover the group's demand plus the margin. Units fed from a storage node, connections and the units consuming from the group count by their actual flow, so exports add to the requirement; connections and lossy units inside the group are left out (their losses are not required). Units fed from fuel or commodity nodes count at capacity: the fuel is assumed to last.",
        "[choice] Whether the group needs a capacity margin in investment solves, and how it is given.\n"
        "- `none` (default): the group needs **no margin**.\n"
        "- `absolute`: the margin is **`capacity_margin_absolute`**.\n"
        "- `relative_of_peak_demand`: the margin is **`capacity_margin_relative`** times the peak demand of the period.\n"
        "- The group's **firm and VRE capacity** must cover its demand plus the margin in each time step."),
    ("group", "capacity_margin_relative"): (
        "[-] e.g. 0.15 means 15%. Capacity margin as a share of the group's peak demand: the largest sum of the demand of the group's nodes over the period's full time series (before representative periods and new_stepduration). Used only with capacity_margin_method relative_of_peak_demand. No value means 0. Constant or period. -inf means no capacity-margin requirement in that period.",
        "[-] Capacity margin as a share of the group's peak demand, e.g. 0.15 for 15%.\n"
        "- **Works only** with `capacity_margin_method` `relative_of_peak_demand`.\n"
        "- The peak comes from the **full time series**, before representative periods.\n"
        "- **No value** means 0, and `-inf` means no requirement in that period.\n"
        "- Constant or period."),
    ("group", "co2_max_period"): (
        "[tCO2/a] Largest annual CO2 emissions in each period. In a rolling solve, each roll may use the part of the limit its horizon reaches, minus what earlier rolls already emitted in that period (co2_max_nested_method). Constant or period. inf means no limit in that period.",
        "[tCO2/a] Largest annual CO2 emissions of the group in each period.\n"
        "- **Works only** with a `co2_method` that has `period`.\n"
        "- A rolling solve **splits** it over its rolls by `co2_max_nested_method`.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("group", "co2_max_total"): (
        "[tCO2] Largest CO2 emissions over the whole model horizon. Each period counts its annual emissions times its years_represented. Rolling solves and chains of solves pass the remaining budget on (co2_max_nested_method). Each stochastic forecast gets the whole remaining budget. Constant.",
        "[tCO2] Largest CO2 emissions of the group over the whole model horizon.\n"
        "- **Works only** with a `co2_method` that has `total`.\n"
        "- Each period counts its annual emissions times its **`years_represented`**.\n"
        "- Rolling solves and chains **pass the remaining budget** on (`co2_max_nested_method`).\n"
        "- Constant."),
    ("group", "co2_method"): (
        "[choice] Choice of the CO2 method: none, price, period, total, price_period, price_total, period_total, price_period_total",
        "[choice] Which CO2 price and limits apply to the group's emissions.\n"
        "- `none` (default): the group has **no** CO2 price or limit.\n"
        "- `price`: the emissions pay **`co2_price`**.\n"
        "- `period`: the emissions stay within **`co2_max_period`**.\n"
        "- `total`: the emissions stay within **`co2_max_total`**.\n"
        "- `price_period`, `price_total`, `period_total`, `price_period_total`: the **combinations** of these."),
    ("group", "co2_price"): (
        "[CUR/tCO2] CO2 price for a group of nodes. Constant, period, time or period+time.",
        "[CUR/tCO2] CO2 price of the group's emissions.\n"
        "- **Works only** with a `co2_method` that has `price`.\n"
        "- Constant, period, time or period+time."),
    ("group", "cumulative_max_capacity"): (
        "[MW or MWh] Maximum cumulative capacity for a group of entities (considers existing, invested and retired capacity). Constant or period. inf means no limit in that period.",
        "[MW or MWh] Largest capacity in service of the group's members in each period.\n"
        "- **Works only** with `invest_method` `cumulative_limits`.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("group", "cumulative_min_capacity"): (
        "[MW or MWh] Minimum cumulative capacity for a group of entities (considers existing, invested and retired capacity). Constant or period. 0 or -inf means no minimum in that period.",
        "[MW or MWh] Smallest capacity in service of the group's members in each period.\n"
        "- **Works only** with `invest_method` `cumulative_limits`.\n"
        "- 0 or `-inf` means **no minimum** in that period.\n"
        "- Constant or period."),
    ("group", "decomposition_method"): (
        "[choice] Decomposition strategy to apply to this group. Currently supported: 'none' (no decomposition — default), 'benders_regional' (group is solved as an independent region in the Benders master/subproblem decomposition, with shared-commodity trade coupling handled by the master).",
        "[choice] Decomposition of the model that this group takes part in.\n"
        "- `none` (default): the group is **not decomposed**.\n"
        "- `benders_regional`: the group is solved as an **independent region** of a Benders decomposition."),
    ("group", "has_inertia"): (
        "[yes/no] Whether the group has an inertia constraint. Without yes, inertia_limit is ignored.",
        "[yes/no] Whether the group has an inertia limit.\n"
        "- **Without** `yes`, `inertia_limit` is ignored."),
    ("group", "has_non_synchronous"): (
        "[yes/no] Whether the group has a non-synchronous share limit. Without yes, non_synchronous_limit is ignored.",
        "[yes/no] Whether the group has a limit on the share of non-synchronous supply.\n"
        "- **Without** `yes`, `non_synchronous_limit` is ignored."),
    ("group", "include_stochastics"): (
        "[yes/no] Includes the stochastic branches to be used for the nodes/units/connections in this group (a node of a commodity in the group also makes the commodity's stochastic-time price per forecast)",
        "[yes/no] Whether the group's nodes, units and connections use the stochastic branches.\n"
        "- A commodity of a node in the group also gets a **stochastic price** per forecast."),
    ("group", "inertia_limit"): (
        "[MWs] Minimum synchronous inertia in the group. Used only when has_inertia is yes. No value (or 0) means no requirement. Constant, period, time or period+time. A time map must give a value for every time step of the solve (a missing time step is an error). Over a coarse time step the row uses the step mean. -inf also means no requirement in that period or time step. With a solve's new_stepduration, a solve step that combines -inf time steps with finite ones has no requirement for the whole solve step (a warning says so).",
        "[MWs] Smallest synchronous inertia in the group.\n"
        "- **Works only** with `has_inertia` `yes`.\n"
        "- **No value**, 0 or `-inf` means no requirement.\n"
        "- A time map must give **every time step** of the solve.\n"
        "- Constant, period, time or period+time."),
    ("group", "invest_max_period"): (
        "[MW or MWh] Largest allowed capacity coming online in each period, summed over the group's units and connections (MW) and storage nodes (MWh). With a construction lead time, the investment is decided earlier. Constant or period. inf means no limit in that period.",
        "[MW or MWh] Largest new capacity of the group's members coming online in each period.\n"
        "- It **sums** units and connections in MW, and storages in MWh.\n"
        "- **Works only** with an `invest_method` that has period limits.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("group", "invest_max_total"): (
        "[MW or MWh] Largest allowed total investment of the group over all solves. Every investment decision counts; retirements do not reduce it. Constant.",
        "[MW or MWh] Largest total investment of the group's members over all solves.\n"
        "- **Every decision counts**, and retirements do not reduce it.\n"
        "- **Works only** with an `invest_method` that has total limits.\n"
        "- Constant."),
    ("group", "invest_method"): (
        "[choice] How the group limits investment and retirement of its members. not_active: the group sets no limits. invest / retire / invest_retire: which decisions the limits apply to. _period uses the …_period limits, _total the …_total limits, _period_total both. no_limit: no limits even if values are set. cumulative_limits: uses the cumulative capacity limits.",
        "[choice] Whether the group limits the investments and retirements of its members.\n"
        "- `not_active` (default): the group sets **no limits**.\n"
        "- `invest_...`, `retire_...`, `invest_retire_...`: the limits apply to **investments**, **retirements** or both.\n"
        "- `..._period`, `..._total`, `..._period_total`: the **limits** apply per period, in total or both.\n"
        "- `..._no_limit`: the group sets **no limits**, even where values are given.\n"
        "- `cumulative_limits`: `cumulative_min_capacity` and `cumulative_max_capacity` **bound** the capacity in service."),
    ("group", "invest_min_period"): (
        "[MW or MWh] Smallest required capacity coming online in each period, summed over the group's units and connections (MW) and storage nodes (MWh). With a construction lead time, the investment is decided earlier. Constant or period. 0 or -inf means no minimum in that period.",
        "[MW or MWh] Smallest new capacity of the group's members coming online in each period.\n"
        "- It **sums** units and connections in MW, and storages in MWh.\n"
        "- **Works only** with an `invest_method` that has period limits.\n"
        "- 0 or `-inf` means **no minimum** in that period.\n"
        "- Constant or period."),
    ("group", "invest_min_total"): (
        "[MW or MWh] Smallest required total investment of the group over all solves. Every investment decision counts; retirements do not reduce it. Constant.",
        "[MW or MWh] Smallest total investment of the group's members over all solves.\n"
        "- **Every decision counts**, and retirements do not reduce it.\n"
        "- **Works only** with an `invest_method` that has total limits.\n"
        "- Constant."),
    ("group", "new_stepduration"): (
        "[hours] Balances the energy of the group's nodes once per step of this length instead of every time step, e.g. daily hydrogen next to hourly electricity. Within the step, energy can move freely between time steps, and a storage node has one state per step. A unit or connection whose nodes are all in such groups also uses the longer step: it has one flow, units online and reserve per step, so the model gets smaller. Its limits, and rows that combine only such units and connections, apply to their average over the step, and ramp limits apply between steps. Units and connections with a node outside these groups keep the solve's time step, and so do those with a delay (an info line names them). Listing units or connections has no effect. Must be a multiple of the solve's step.",
        "[hours] Length of the step over which the group's nodes balance, e.g. 24 for daily hydrogen.\n"
        "- Energy can **move freely** between the time steps within the step.\n"
        "- Units and connections with **all their nodes** in such groups use the longer step too.\n"
        "- It must be a **multiple** of the solve's time step.\n"
        "- Constant."),
    ("group", "non_synchronous_limit"): (
        "[-] e.g. 0.8 means 80%. Largest share of non-synchronous supply in the group, measured against the real demand. Flows between the group's nodes do not count. Used only when has_non_synchronous is yes; no value means 0. Constant, period, time or period+time. A time map must give a value for every time step of the solve (a missing time step is an error). Over a coarse time step the row uses the step mean. inf means no limit in that period or time step. With a solve's new_stepduration, a solve step that combines inf time steps with finite ones has no limit for the whole solve step (a warning says so).",
        "[-] Largest share of non-synchronous supply in the group, e.g. 0.8 for 80%.\n"
        "- **Works only** with `has_non_synchronous` `yes`.\n"
        "- It is a share of the **real demand**: flows between the group's nodes do not count.\n"
        "- **No value** means 0, and `inf` means no limit.\n"
        "- Constant, period, time or period+time."),
    ("group", "penalty_capacity_margin"): (
        "[CUR/kW/a] Penalty for violating the capacity margin constraint. Uses operational discounting (not annualized over a payback time like investment costs), so the value is not directly comparable to annualized investment costs. Constant or period.",
        "[CUR/kW/a] Penalty for capacity missing from the capacity margin.\n"
        "- It is **discounted as an operational cost**, not annualised like investment costs.\n"
        "- Constant or period."),
    ("group", "penalty_inertia"): (
        "[CUR/MWs per hour] Penalty for violating the inertia constraint. Cost scales with the duration of the violation. Constant or period.",
        "[CUR/MWs per hour] Penalty for inertia missing from `inertia_limit`.\n"
        "- The cost **scales** with the duration of the shortfall.\n"
        "- Constant or period."),
    ("group", "penalty_non_synchronous"): (
        "[CUR/MWh] Penalty for violating the non synchronous constraint. Constant or period.",
        "[CUR/MWh] Penalty for non-synchronous supply above `non_synchronous_limit`.\n"
        "- Constant or period."),
    ("group", "print_dispatch"): (
        "[yes/no] Combines unit/connection flows, flowGroup aggregated flows, and other balance elements (slack, demand, internal_losses, etc.) into a set of timeseries and a preconfigured plot per group. Also gives the group's ramp envelope (ramp_envelope_t: how much the flows at its member nodes could still change toward the next step, next to the net-load ramp) and its Ramp envelope and Ramp frequency plots.",
        "[yes/no] Whether to output the dispatch time series and plot of the group.\n"
        "- They **combine** the flows, flowGroup flows and other balance items of the group's nodes.\n"
        "- The group also gets its **ramp envelope**, with the Ramp envelope and Ramp frequency plots."),
    ("group", "print_indicators"): (
        "[yes/no] Output indicators for the set of nodes in the group (Loss of Load, VRE generation, etc.).",
        "[yes/no] Whether to output indicators of the group's nodes, such as loss of load and VRE generation."),
    ("group", "reference_node"): (
        "[name] Name of the reference bus node (angle fixed to zero) for DC power flow. Optional — if not specified, automatically selected as the node with the largest existing capacity in each connected component of the DC power flow network.",
        "[name] Reference node of DC power flow, whose angle is fixed to zero.\n"
        "- **No value** picks the node with the largest existing capacity in each connected part of the network.\n"
        "- Constant."),
    ("group", "retire_max_period"): (
        "[MW or MWh] Largest allowed retirement in each period, summed over the group's members. Needs a retire …_period option in the group's invest_method. Constant or period. inf means no limit in that period.",
        "[MW or MWh] Largest capacity of the group's members retired in each period.\n"
        "- **Works only** with an `invest_method` that retires with period limits.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("group", "retire_max_total"): (
        "[MW or MWh] Largest allowed total retirement of the group over all solves. Needs a retire …_total option in the group's invest_method. Constant.",
        "[MW or MWh] Largest total retirement of the group's members over all solves.\n"
        "- **Works only** with an `invest_method` that retires with total limits.\n"
        "- Constant."),
    ("group", "retire_min_period"): (
        "[MW or MWh] Smallest required retirement in each period, summed over the group's members. Needs a retire …_period option in the group's invest_method. Constant or period. 0 or -inf means no minimum in that period.",
        "[MW or MWh] Smallest capacity of the group's members retired in each period.\n"
        "- **Works only** with an `invest_method` that retires with period limits.\n"
        "- 0 or `-inf` means **no minimum** in that period.\n"
        "- Constant or period."),
    ("group", "retire_min_total"): (
        "[MW or MWh] Smallest required total retirement of the group over all solves. Needs a retire …_total option in the group's invest_method. Constant.",
        "[MW or MWh] Smallest total retirement of the group's members over all solves.\n"
        "- **Works only** with an `invest_method` that retires with total limits.\n"
        "- Constant."),
    ("group", "share_loss_of_load"): (
        "[choice] Force the upward slack of the nodes in this group to be equal or inflow (demand) weighted",
        "[choice] Sharing of loss of load (upward slack) among the group's nodes, not applied by the model.\n"
        "- The model **ignores** it: each node keeps its own loss of load.\n"
        "- `no` (default), `equal` and `inflow_weighted` all give the **same** results."),
    ("group", "transfer_method"): (
        "[choice] Override transfer_method for all connections within this nodeGroup. Options: use_connection_transfer_methods (default, no override), no_losses_no_variable_cost, regular, exclusive_mip, variable_cost_only, unidirectional, dc_power_flow_with_angles. Setting 'unidirectional' gates every member connection to one-way flow (source → sink only). Setting 'dc_power_flow_with_angles' uses B-theta DC power flow (requires reactance on connections).",
        "[choice] Transfer method of all connections between the group's nodes, over their own.\n"
        "- `use_connection_transfer_methods` (default): the group sets **no override**.\n"
        "- `regular`, `exclusive_mip`, `variable_cost_only`, `no_losses_no_variable_cost`: **every** member uses it.\n"
        "- `unidirectional`: every member flows **one way**, from the first node to the second.\n"
        "- `dc_power_flow_with_angles`: the members use **DC power flow**, and each needs a `reactance`."),
    ("group", "use_for_representative_periods"): (
        "[yes/no] A flag whether this group of nodes is an aggregation unit for net-load representative-period selection. When 'yes', the representative-periods preprocessor aggregates the member nodes' net load (demand minus available VRE) into a single regional signal used for clustering; when 'no' (default) the group is ignored by that selection. If no group carries the flag, the selection falls back to per-node net-load signals.",
        "[yes/no] Whether the group's net load is one signal in the selection of representative periods.\n"
        "- `yes` **sums** the member nodes' net load (demand minus available VRE) into one regional signal.\n"
        "- **Without** any such group, the selection uses the net load of each node."),
    ("model", "discount_offset_investment"): (
        "[years] Where in each year the yearly investment payments and the yearly salvage credits fall, counted from the start of the year, between 0 and 1: 0 (default) the start, 1 the end. The loan over payback_time is sized so that, at the entity's discount_rate, its payments are worth invest_cost when the capacity starts to operate, at any offset; the salvage credits are sized the same way. The offset moves the payments and credits that social_discount_rate weighs. No effect when both rates are 0. Constant.",
        "[years] Where in each year the investment payments and salvage credits fall, between 0 and 1.\n"
        "- 0 (default) is the **start** of the year, and 1 the **end**.\n"
        "- It moves the payments that `social_discount_rate` **weighs**, not their size.\n"
        "- **No effect** when both discount rates are 0.\n"
        "- Constant."),
    ("model", "discount_offset_operations"): (
        "[years] Where in each year operating and fixed costs are weighed by social_discount_rate, counted from the start of the year, between 0 and 1: 0.5 (default) the middle of the year, standing for costs spread over the year. No effect when social_discount_rate is 0. Constant.",
        "[years] Where in each year the operating and fixed costs fall, between 0 and 1.\n"
        "- 0.5 (default) is the **middle** of the year, for costs spread over the year.\n"
        "- **No effect** when `social_discount_rate` is 0.\n"
        "- Constant."),
    ("model", "max_flow_for_unconstrained_variables"): (
        "[MW] Upper bound for capacities and flows that have no other limit: how much capacity an entity with `invest_method` `invest_no_limit` or `invest_retire_no_limit` (or `cumulative_limits` without `cumulative_max_capacity`) can add on top of its `existing` capacity, and the flow on a unit's input or output whose `conversion_flow_coeff` is 0. The value is used as given; with several model entities the largest value is used. Keep it large enough not to limit the real solution and small enough to avoid numerical problems. Default 1,000,000.",
        "[MW] Upper bound of the capacities and flows that have no other limit, e.g. 1000000.\n"
        "- It bounds investments **without limits** and flows with `conversion_flow_coeff` 0.\n"
        "- Keep it large enough **not to limit** the solution, and small enough for the numerics.\n"
        "- With several model entities, the **largest** value is used.\n"
        "- Constant."),
    ("model", "output_horizon"): (
        "[yes/no] Debug flag. yes writes one raw parquet file per LP variable and constraint, with every row of every solve and a realized column. Normal outputs do not change.",
        "[yes/no] Debug output of the raw results of the optimisation problem.\n"
        "- `yes` writes one parquet file **per variable and constraint**, with every row of every solve.\n"
        "- The normal outputs do **not change**."),
    ("model", "periods_available"): (
        "[name] (Optional) Array of periods available for the model. Periods that are in the data, but are not in period_timeset.",
        "[name] Periods in the data that are not in any `period_timeset`.\n"
        "- Array."),
    ("model", "small_number_threshold"): (
        "[unit of each LP coefficient] Coefficients and right-hand-side terms whose absolute value is below this are treated as 0 when building the optimisation problem. Reduces the numerical range (conditioning) of the LP. Default 0.0001.",
        "[unit of each LP coefficient] Coefficients smaller than this are treated as 0, e.g. 0.0001.\n"
        "- It **narrows the numerical range** of the optimisation problem.\n"
        "- It applies to the right-hand-side terms too.\n"
        "- Constant."),
    ("model", "social_discount_rate"): (
        "[-] e.g. 0.03 means 3% per year. The model's time discount rate: a cost or income is weighed by 1 / (1 + social_discount_rate)^t, with t the years from the start of the run to the moment it falls (its year plus discount_offset_investment or discount_offset_operations). Give it in the same terms as the cost inputs. 0 (default): no time preference; a cost in a later period weighs the same as now (with real-price inputs, inflation is already in the prices). Above 0: later costs and incomes weigh less (the planner's preference for now over later); with nominal inputs, use the combined rate (1 + inflation) x (1 + social rate) - 1. Not the discount_rate of a unit, connection or node: that is the investor's rate (WACC), which turns invest_cost into yearly payments. Constant.",
        "[-] Time discount rate of the model, e.g. 0.03 for 3% per year.\n"
        "- A cost or income t years from the start **weighs** 1 / (1 + rate)^t.\n"
        "- 0 (default) means **no time preference**.\n"
        "- Use the **same terms** as the cost inputs: real for real prices, nominal for nominal prices.\n"
        "- It is **not** the `discount_rate` of an entity, which annualises its investment cost.\n"
        "- Constant."),
    ("model", "solves"): (
        "[name] Sequence of solves in the model. Array.",
        "[name] Sequence of the solves of the model.\n"
        "- Array."),
    ("model", "start_year"): (
        "[year] The calendar year in which the first period of the model's first solve starts. Used by build_year (age = start_year - build_year).",
        "[year] Calendar year in which the first period of the first solve starts, e.g. 2025.\n"
        "- `build_year` uses it: the age is **`start_year` minus `build_year`**.\n"
        "- Constant."),
    ("node", "annual_flow"): (
        "[MWh/a] Annual flow in energy units (always positive, the sign of inflow defines in/out). Inflow time series can be scaled to match annual flow. By default, there is no scaling of inflow. Constant or period.",
        "[MWh/a] Annual energy of the node's inflow, always positive.\n"
        "- `inflow_method` **scales** the inflow time series to it.\n"
        "- The sign of `inflow` says whether it is a demand or a supply.\n"
        "- Constant or period."),
    ("node", "energy_margin_adder"): (
        "[MWh] per time step of the timeline. Extra demand (negative inflow) added to every time step of the investment solve, when `energy_margin_method` = `inflow_adder`. The value is not a total that is divided over the steps: each time step gets the full value. On a timeline of 24 h time steps, a margin of 10 MW needs a value of 240. When the investment solve uses `new_stepduration`, a solve step gets the sum of the values of the time steps it combines (a constant or period value counts once per time step). Dispatch solves are not affected. 0 = off. Constant, period or period+time.",
        "[MWh] per time step of the timeline. Extra demand added to every time step of the investment solve.\n"
        "- **Works only** with `energy_margin_method` `inflow_adder`.\n"
        "- Each time step gets the **full value**: 10 MW on 24 h time steps is 240.\n"
        "- Dispatch solves are **not affected**.\n"
        "- Constant, period or period+time."),
    ("node", "energy_margin_method"): (
        "[choice] How the node's investment-stage energy margin is applied. 'none' (default) = off, no scaling. 'inflow_multiplier' multiplies this node's inflow by 'energy_margin_multiplier' in the solve that carries investment periods only (dispatch solves are unaffected). 'inflow_adder' instead adds 'energy_margin_adder' MWh of extra demand (negative inflow) to each time step of that same investment solve. Both offset representative-period VRE optimism that would otherwise cause underinvestment.",
        "[choice] How the investment solve adds an energy margin to the node's demand.\n"
        "- `none` (default): the solve adds **no margin**.\n"
        "- `inflow_multiplier`: the solve **multiplies** the inflow by `energy_margin_multiplier`.\n"
        "- `inflow_adder`: the solve **adds** `energy_margin_adder` of demand to each time step.\n"
        "- The margin offsets **optimistic** wind and solar on representative periods. Dispatch solves ignore it."),
    ("node", "energy_margin_multiplier"): (
        "[-] e.g. 1.1 means 10% more demand. Multiplier applied to this node's inflow in the investment solve only, when energy_margin_method = 'inflow_multiplier'. Offsets representative-period VRE optimism (rep-period average VRE availability exceeds the annual average). 1 = off. e.g. 1.1 builds ~10% more capacity to serve the true annual demand under the true (lower) annual VRE. Constant.",
        "[-] Multiplier of the node's inflow in the investment solve, e.g. 1.1 for 10% more demand.\n"
        "- **Works only** with `energy_margin_method` `inflow_multiplier`.\n"
        "- Dispatch solves are **not affected**.\n"
        "- Constant."),
    ("node", "inflow"): (
        "[MWh] per time step. Energy flowing into the node in each time step (negative is outflow, e.g. demand). The value is the energy of the whole step, not a rate: on 1 h steps it equals the average MW, and on 3 h steps it is 3 × the average MW. When the step length of your data changes, rescale the values yourself, e.g. sum hourly values to get 3 h steps, or halve MW values for 0.5 h steps. FlexTool does not convert them, and time-series values whose time names are not on the timeline are ignored. FlexTool sums the values for you only when a solve's `new_stepduration` coarsens the timeline, and when a group's `new_stepduration` balances the node per coarse step. A constant value is used as the same energy in every step. Constant, time or stochastic time.",
        "[MWh] per time step. Energy flowing into the node.\n"
        "- A **negative** value is a demand.\n"
        "- The value is the **energy of the step**, not a rate: on 3 h steps it is 3 times the average MW.\n"
        "- `inflow_method` can **scale** it to `annual_flow` and `peak_inflow`.\n"
        "- Constant, time or stochastic time."),
    ("node", "inflow_method"): (
        "[choice] Choice how to treat inflow time series. Empty defaults to 'use_original', which does not scale the time series. 'no_inflow' ignores the inflow time series. 'scale_to_annual_flow' scales the inflow time series by a single factor (shape preserved) so its annual energy equals 'annual_flow'. The annualisation uses each timestep's share of the year: for a full or evenly sampled timeline this is 8760/'hours_in_solve' (every step weighted equally); for a representative timeset with 'timeset_weights', each timestep is weighted by its declared share of the year, so a biased sample of timesteps still annualises correctly. The same weighting is used for energy reporting and operating-cost accounting, so the energy the model is scaled to serve, reports, and costs all coincide. If 'timeset_weights' do not reflect the true representativeness of your selected timesteps, the scaling factor - and therefore the absolute demand level - shifts accordingly; see the per-node 'f' diagnostic (inflow_scaling_diagnostics.csv). 'scale_in_proprotion' calculates a scaling factor by dividing 'annual_flow' with the sum of time series inflow (after it has been annualized using 'timeline_duration_in_years'). (With a representative timeset, the annual-energy match uses 'timeset_weights' as above.) 'scale_to_annual_and_peak_flow' scales the time series to match the 'annual_flow' target while transforming the time series to match the highest load with the 'peak_inflow'. (With a representative timeset, the annual-energy match uses 'timeset_weights' as above; the peak match stays unweighted.)",
        "[choice] How the inflow time series is scaled.\n"
        "- `use_original` (default): the inflow is used **as it is**.\n"
        "- `no_inflow`: the inflow is **ignored**.\n"
        "- `scale_to_annual_flow`: one factor scales the inflow to **`annual_flow`**.\n"
        "- `scale_in_proportion`: the inflow is scaled by `annual_flow` divided by its **annualised sum**.\n"
        "- `scale_to_annual_and_peak_flow`: the inflow is reshaped to match **`annual_flow` and `peak_inflow`**.\n"
        "- With `timeset_weights`, the annual match **weights** each time step by its share of the year."),
    ("node", "peak_inflow"): (
        "[MWh] per time step. The highest inflow of a time step that the scaled inflow should reach. Use the same scale and sign as `inflow` (negative for a demand). Used only with `inflow_method` = `scale_to_annual_and_peak_flow`. If you change the step length, rescale it as you rescale `inflow`. Each period reaches its own `peak_inflow`; with a solve's `new_stepduration`, `peak_inflow` is matched per original time step. Constant or period.",
        "[MWh] per time step. Highest inflow of a time step that the scaled inflow reaches.\n"
        "- **Works only** with `inflow_method` `scale_to_annual_and_peak_flow`.\n"
        "- Use the **same scale and sign** as `inflow` (negative for a demand).\n"
        "- Constant or period."),
    ("node", "penalty_down"): (
        "[CUR/MWh] Penalty cost for increasing consumption in the node (excess energy). Constant, period, time, period+time, or stochastic time.",
        "[CUR/MWh] Cost of excess energy in the node (consumption increased to balance it).\n"
        "- Constant, period, time, period+time, or stochastic time."),
    ("node", "penalty_method"): (
        "[choice] Whether this node has balance penalty (unserved-energy / over-supply slack) variables. 'regular' (default) keeps the penalty_up / penalty_down slack variables that let the node balance be violated at a cost. 'off' removes those slack variables entirely, making the node balance a hard equality (the solve becomes infeasible if the node cannot balance). Use 'off' only if certain that it will not make the model infeasible (a real solution exists) - infeasible models can be very difficult to debug. At the same time, 'off' will reduce variables and can direct infeasibilities to other, more desirable, nodes.",
        "[choice] Whether the node balance can be broken at the cost of `penalty_up` and `penalty_down`.\n"
        "- `regular` (default): the node **can** leave demand unserved or take excess energy, at a penalty.\n"
        "- `off`: the node balance is a **hard equality**, and the solve fails if it cannot balance.\n"
        "- Use `off` **only** when you are sure a solution exists: infeasible models are hard to debug."),
    ("node", "penalty_up"): (
        "[CUR/MWh] Penalty cost for decreasing consumption in the node (energy not served). Constant, period, time, period+time, or stochastic time.",
        "[CUR/MWh] Cost of energy not served in the node.\n"
        "- Constant, period, time, period+time, or stochastic time."),
    ("node", "unit_of_measure"): (
        "[text] Unit of measure of this node's amounts, e.g. m3, t, MWh_th (default MWh). A label only: FlexTool converts nothing. Flows into and out of the node, and the capacity of a unit whose output is this node (of a connection when both of its nodes have this unit), are rates in this unit per hour (MWh → MW, m3 → m3/h); storage state, storage capacity and inflow per time step are amounts (m3); annual results are per year (m3/a); prices and penalty_up/down are CUR per this unit. The per-kW costs (invest_cost, fixed_cost, net_salvage_value) of a unit whose capacity is in this unit, and the per-kWh costs of this node's storage, are per 0.001 of the rate or amount: 500 CUR per m3/h of capacity is entered as 0.5, and 20 CUR per m3 of storage as 0.02. An efficiency into or out of this node is output units per input unit (e.g. m3/MWh).",
        "[text] Unit of the node's amounts, e.g. m3, t or MWh_th.\n"
        "- It is **a label**: FlexTool converts nothing.\n"
        "- Flows and capacities at the node are **rates** in this unit per hour (MWh to MW, m3 to m3/h).\n"
        "- Prices, penalties and **per-kW costs** follow it, as the docs explain."),
    ("profile", "profile"): (
        "[-] e.g. 0.3 means 30% of capacity. Profile values, e.g. the availability of wind power (capacity factor). Constant, period, time, period+time or stochastic time.",
        "[-] Profile values as shares of capacity, e.g. 0.3 for 30%, such as the capacity factor of wind power.\n"
        "- The entities linked to the profile use it by their **`profile_method`**.\n"
        "- Constant, period, time, period+time or stochastic time."),
    ("reserve__upDown__connection__node", "increase_reserve_ratio"): (
        "[-] The reserve requirement grows by this ratio times the flow between the connection and the node, in either direction, for upward and downward reserve alike. Constant.",
        "[-] Share of the flow between the connection and the node added to the reserve requirement, e.g. 0.05.\n"
        "- The flow counts **in either direction**.\n"
        "- It counts for **upward and downward** reserve alike.\n"
        "- Constant."),
    ("reserve__upDown__connection__node", "is_enabled"): (
        "[yes/no] Whether the entity is enabled. Set to 'no' to disable without deleting the entity. Constant.",
        "[yes/no] Whether the entity is in the model.\n"
        "- `no` **leaves it out** without deleting the entity."),
    ("reserve__upDown__connection__node", "large_failure_ratio"): (
        "[-] With a large_failure method, the reserve must cover the loss of this connection's flow times this ratio. Its own reserve does not count. Constant.",
        "[-] Share of the connection's flow whose loss the reserve must cover, e.g. 1.\n"
        "- **Works only** with a `reserve_method` that has `large_failure`.\n"
        "- Its **own reserve** does not count.\n"
        "- Constant."),
    ("reserve__upDown__connection__node", "max_share"): (
        "[-] Largest share of the connection's built capacity that can be held as this reserve at this node. Constant.",
        "[-] Largest share of the connection's built capacity held as this reserve at this node, e.g. 0.1.\n"
        "- Constant."),
    ("reserve__upDown__connection__node", "reliability"): (
        "[-] The share of the reservation that is counted to reserves (sometimes reserve sources are not fully trusted). Constant.",
        "[-] Share of the reserve that counts toward the requirement, e.g. 0.9.\n"
        "- Use it for reserve sources that are **not fully trusted**.\n"
        "- Constant."),
    ("reserve__upDown__group", "increase_reserve_ratio"): (
        "[-] Only for dynamic reserve methods. The requirement grows by this ratio times the demand of the group's nodes in each step (MW, real demand). Constant.",
        "[-] Share of the group's demand added to the reserve requirement, e.g. 0.05.\n"
        "- **Works only** with a `reserve_method` that has `dynamic`.\n"
        "- It counts the **real demand** of the group's nodes in each time step.\n"
        "- Constant."),
    ("reserve__upDown__group", "penalty_reserve"): (
        "[CUR/MW per hour] Penalty for each MW of reserve shortfall (the reserve requirement of the group is soft). Constant. Default 5000 - applied to every reserve group that has no value of its own.",
        "[CUR/MW per hour] Penalty for each MW of reserve shortfall.\n"
        "- The reserve requirement is **soft** at this price.\n"
        "- **No value** means 5000.\n"
        "- Constant."),
    ("reserve__upDown__group", "reservation"): (
        "[MW] Amount of reserve to be reserved. Constant, period, time, period+time or stochastic time.",
        "[MW] Reserve requirement of the group, e.g. 100.\n"
        "- **Works only** with a `reserve_method` that has `timeseries`.\n"
        "- Constant, period, time, period+time or stochastic time."),
    ("reserve__upDown__group", "reserve_duration"): (
        "[hours] Time span over which committed reserve power must be sustainable from storage. Energy obligation = reservation_MW × reserve_duration, corrected by the reserve provider's efficiency. Only affects reserve provided by units/connections that draw on (up) or charge (down) a storage node. Absent or 0 means no storage-energy coupling. Constant.",
        "[hours] How long the reserve must be sustainable from storage.\n"
        "- The energy needed is the reserve times this duration, **corrected** by the provider's efficiency.\n"
        "- It affects only reserve of units and connections that **draw on or charge** a storage.\n"
        "- **No value** or 0 means no energy is needed.\n"
        "- Constant."),
    ("reserve__upDown__group", "reserve_method"): (
        "[choice] Choice of reserve method: no_reserve, timeseries_only, dynamic_only, large_failure_only or their combinations. Dynamic and large_failure requirements need no separate reservation.",
        "[choice] Which reserve requirements the group has.\n"
        "- `no_reserve` (default): the group has **no** reserve requirement.\n"
        "- `timeseries_only`: the requirement is **`reservation`**.\n"
        "- `dynamic_only`: the requirement **grows** with demand and flows, by the `increase_reserve_ratio` values.\n"
        "- `large_failure_only`: the requirement covers the **largest failure**, by the `large_failure_ratio` values.\n"
        "- `timeseries_and_dynamic`, `timeseries_and_large_failure`, `dynamic_and_large_failure`, `all`: the **combinations**."),
    ("reserve__upDown__unit__node", "increase_reserve_ratio"): (
        "[-] The reserve requirement grows by this ratio times the flow between the unit and the node, for upward and downward reserve alike. At an input node, the flow is what the unit draws. Constant.",
        "[-] Share of the flow between the unit and the node added to the reserve requirement, e.g. 0.05.\n"
        "- At an input node, the flow is **what the unit draws**.\n"
        "- It counts for **upward and downward** reserve alike.\n"
        "- Constant."),
    ("reserve__upDown__unit__node", "is_enabled"): (
        "[yes/no] Whether the entity is enabled. Set to 'no' to disable without deleting the entity. Constant.",
        "[yes/no] Whether the entity is in the model.\n"
        "- `no` **leaves it out** without deleting the entity."),
    ("reserve__upDown__unit__node", "large_failure_ratio"): (
        "[-] With a large_failure method, the reserve must cover the loss of this unit's flow times this ratio. Its own reserve does not count. Constant.",
        "[-] Share of the unit's flow whose loss the reserve must cover, e.g. 1.\n"
        "- **Works only** with a `reserve_method` that has `large_failure`.\n"
        "- Its **own reserve** does not count.\n"
        "- Constant."),
    ("reserve__upDown__unit__node", "max_share"): (
        "[-] Largest share of the unit's built capacity at this node that can be held as this reserve. At an input node, the capacity is the unit's full-load input there. Without a value the unit offers no reserve. Constant.",
        "[-] Largest share of the unit's built capacity at this node held as this reserve, e.g. 0.1.\n"
        "- At an input node, the capacity is the unit's **full-load input** there.\n"
        "- **No value** means the unit offers no reserve.\n"
        "- Constant."),
    ("reserve__upDown__unit__node", "reliability"): (
        "[-] The share of the reservation that is counted to reserves (sometimes reserve sources are not fully trusted). Constant.",
        "[-] Share of the reserve that counts toward the requirement, e.g. 0.9.\n"
        "- Use it for reserve sources that are **not fully trusted**.\n"
        "- Constant."),
    ("solve", "benders_in_out_weight"): (
        "[-] Benders decomposition: in-out separation stabilization weight (lambda) in f_sep = lambda*centre + (1-lambda)*f_out. 0.0 (default) = off (exact Benders); values in (0,1) turn it on, larger = more stabilization. Only used when decomposition = 'benders'. Default 0.0.",
        "[-] Stabilisation weight of the Benders in-out separation, at least 0 and below 1, e.g. 0.5.\n"
        "- 0 (default) **turns it off**, and larger values stabilise more.\n"
        "- **Works only** with `decomposition` `benders`.\n"
        "- Constant."),
    ("solve", "benders_max_iter"): (
        "[count] Benders decomposition: maximum number of outer (master/subproblem) iterations. Only used when decomposition = 'benders'. Default 50.",
        "[count] Largest number of Benders iterations, e.g. 50.\n"
        "- **Works only** with `decomposition` `benders`.\n"
        "- **No value** means 50.\n"
        "- Constant."),
    ("solve", "benders_tolerance"): (
        "[-] Benders decomposition: relative optimality-gap tolerance (best_UB - LB)/|best_UB| for convergence of the outer loop. Only used when decomposition = 'benders'. Default 0.001.",
        "[-] Relative optimality gap at which the Benders iterations stop, e.g. 0.001.\n"
        "- **Works only** with `decomposition` `benders`.\n"
        "- **No value** means 0.001.\n"
        "- Constant."),
    ("solve", "contains_solves"): (
        "[name] Array of solves - used for nested solve sequencesArray of solves - used for nested solve sequences",
        "[name] Solves nested in this solve.\n"
        "- Constant or array."),
    ("solve", "decomposition"): (
        "[choice] Decomposition scheme for this solve. 'none' (default) solves monolithically. 'benders' runs the solve through the Benders region-decomposition driver (a master trade layer coordinating per-region recourse subproblems via appended optimality cuts, producing a valid lower bound) over the groups whose group.decomposition_method is 'benders_regional' (requires at least two such region groups). The choice is per solve, so an investment solve can decompose while a later dispatch solve in the same chain stays monolithic.",
        "[choice] Decomposition of this solve.\n"
        "- `none` (default): the solve is **one problem**.\n"
        "- `benders`: a **Benders decomposition** over the groups with `decomposition_method` `benders_regional`.\n"
        "- Benders needs **at least two** such region groups.\n"
        "- The choice is **per solve**: an investment solve can decompose while a later dispatch solve does not."),
    ("solve", "dispatch_realization_method"): (
        "[choice] How a solve with stochastic_branches is solved. deterministic (default): the forecasts are ignored and the solve uses the data of the realized: yes branch, with a warning (an error without that branch). within_solve: the forecasts are solved together; a rolling solve realizes each jump with the realized: yes branch and looks ahead with the forecasts made at the end of the jump; a single solve with a realized: yes branch gets a separate realization solve. separate_dispatch: a first, stochastic solve decides the units online of _fix_in_uc units; a realization solve keeps them and dispatches the realized: yes branch over the jump and, in a rolling solve, looks ahead with the forecasts made at the end of the jump (a single solve realizes its realized periods only); needs a realized: yes branch. Without stochastic_branches, deterministic and within_solve give the same model. An investment solve (not rolling, with invest_periods or realized_invest_periods) does not read it: its forecasts are solved (invest_solve_branching_method), and separate_dispatch there is ignored with a warning.",
        "[choice] How a solve with `stochastic_branches` is solved.\n"
        "- `deterministic` (default): the forecasts are **ignored**, and the solve uses the `realized: yes` branch.\n"
        "- `within_solve`: the forecasts are **solved together**, and the `realized: yes` branch is realized.\n"
        "- `separate_dispatch`: a stochastic solve **commits** the `_fix_in_uc` units, then a realization solve dispatches.\n"
        "- An **investment solve** ignores it and follows `invest_solve_branching_method`."),
    ("solve", "invest_periods"): (
        "[name] Array of periods in which investments can be decided. With a construction lead time, the capacity comes online later.",
        "[name] Periods in which the solve can decide investments.\n"
        "- With a `construction_lead_time`, the capacity comes online **later**.\n"
        "- Array, or a 2-D map."),
    ("solve", "invest_solve_branching_method"): (
        "[choice] Investment solves only (not rolling, with invest_periods or realized_invest_periods, and stochastic_branches): which decisions all forecast branches share. The reveal period is the period where the forecasts start. operations_only (default): the investments of every period are one plan for all branches; each branch operates on its own from the reveal period on. investments_after_reveal_period: the investments up to and including the reveal period are shared; each branch invests on its own in the later periods, which cannot be realized. investments_at_reveal_period: the investments before the reveal period are shared; each branch invests on its own from the reveal period on, and those periods cannot be realized.",
        "[choice] Which investment decisions the forecast branches of an investment solve share.\n"
        "- `operations_only` (default): the investments of **every period** are one plan for all branches.\n"
        "- `investments_after_reveal_period`: the investments up to and including the **reveal period** are shared.\n"
        "- `investments_at_reveal_period`: the investments **before** the reveal period are shared.\n"
        "- The **reveal period** is the period where the forecasts start."),
    ("solve", "new_stepduration"): (
        "[hours] Creates a new `timeline` from the old for this `solve` with this timestep duration. The new timeline sums `inflow` over the time steps that form each new time step (a constant `inflow` counts once per time step it combines) and averages the other time series (e.g. `profile`) over them, weighted by their durations. The `new_stepduration` must be a whole multiple of the timeline's time steps (on a timeline with time steps of different lengths, every new time step must end where a time step of the timeline ends); FlexTool stops with an error otherwise.",
        "[hours] Time step length of this solve, made from the timeline's time steps, e.g. 24.\n"
        "- Inflow is **summed** over the combined steps, and other time series are **averaged**.\n"
        "- It must be a **whole multiple** of the timeline's time steps.\n"
        "- Constant."),
    ("solve", "period_timeset"): (
        "[name] Map of periods with associated timesets that will be included in the solve. Index: period name, value: timeset name.",
        "[name] Periods of the solve, each with its timeset.\n"
        "- Index: period name, value: timeset name."),
    ("solve", "realized_invest_periods"): (
        "[name] Array of the periods that will realize the investment decisions. If not used when the invest_periods exist. The realized_periods are used to realize invests as well",
        "[name] Periods that realize the investment decisions.\n"
        "- **No value** means the `realized_periods` that are also `invest_periods`.\n"
        "- Array, or a 2-D map."),
    ("solve", "realized_periods"): (
        "[name] Array of periods that will be realized in the solve.",
        "[name] Periods that the solve realizes.\n"
        "- Array, or a 2-D map."),
    ("solve", "reduce_system_detail_method"): (
        "[choice] System detail that this solve leaves out, to make it faster. none (default): all detail. reserves: no reserve requirements. inertia: no inertia limits. non_synchronous: no non-synchronous share limits. dc_power_flow: the lines of dc_power_flow_with_angles groups are lossless transport limited by their capacity (no angles). A combination leaves out each named part. The capacity margin is always kept.",
        "[choice] System detail that this solve leaves out, to make it faster.\n"
        "- `none` (default): the solve keeps **all detail**.\n"
        "- `reserves`: the solve has **no reserve** requirements.\n"
        "- `inertia`: the solve has **no inertia** limits.\n"
        "- `non_synchronous`: the solve has **no non-synchronous** share limits.\n"
        "- `dc_power_flow`: DC power-flow lines are **lossless transport** limited by their capacity.\n"
        "- The other members leave out **each named part**, and the capacity margin is always kept."),
    ("solve", "reduce_unit_detail_method"): (
        "[choice] Detail of units and connections that this solve leaves out, to make it faster (typically an investment solve). none (default): all detail. integers: startup_method integer and integer_fix_in_uc are solved as continuous and exclusive_mip connections behave as regular. integers_ramps: integers, and no ramp limits or ramp costs. integers_min_limits: integers, and no min_load, capacity_min_coeff floors or minimum up / down times; a min_load_efficiency unit that is more efficient at min load than at full load (efficiency_at_min_load above efficiency) then runs at its full-load efficiency. integers_ramps_min_limits: integers, no ramps and no min limits. Under the integers levels, a unit or connection whose online variables nothing in the solve still uses (no start-up cost, min_load, capacity_min_coeff floor, minimum up / down time, min_load_efficiency curve, piecewise_linear curve whose efficiency rises from its first point, constraint_online_coeff in a user constraint, reserve, inertia or ramp limit left) has none, as with startup_method no_startup; the run log names them. online: everything of integers_min_limits, and no online variables: no start-up costs, user constraints that count units online are left out whole, min_load_efficiency and piecewise_linear units run at their full-load efficiency (the same fuel at full output; at part load less or more fuel than with their curve), and ramp limits apply to the capacity. Reserves are then limited by built capacity, not online capacity, and inertia is counted from flows. online_ramps: online, and no ramp limits or ramp costs. Never adds detail.",
        "[choice] Detail of units and connections that this solve leaves out, to make it faster.\n"
        "- `none` (default): the solve keeps **all detail**.\n"
        "- `integers`: units online of `integer` methods are **continuous**, and `exclusive_mip` acts as `regular`.\n"
        "- `integers_ramps`: as `integers`, and **no ramp** limits or costs.\n"
        "- `integers_min_limits`: as `integers`, and **no minimum** loads, floors or up and down times.\n"
        "- `integers_ramps_min_limits`: as `integers`, with **no ramps** and no minimum limits.\n"
        "- `online`: as `integers_min_limits`, and **no online variables** or start-up costs.\n"
        "- `online_ramps`: as `online`, and **no ramp** limits or costs."),
    ("solve", "rolling_duration"): (
        "[hours] Optional. Duration of rolling, if not stated, assumed to be the whole timeline of the solve",
        "[hours] Length of the rolling solve.\n"
        "- **No value** means the whole timeline of the solve.\n"
        "- Constant."),
    ("solve", "rolling_solve_horizon"): (
        "[hours] Required if rolling_window solve. How long into the future the roll sees",
        "[hours] How far each roll looks ahead.\n"
        "- **Needed** with `solve_mode` `rolling_window`: no value gives one-step rolls.\n"
        "- Constant."),
    ("solve", "rolling_solve_jump"): (
        "[hours] Required if rolling_window solve. Interval between the start points of the rolls. Should be smaller than the horizon",
        "[hours] Interval between the starts of the rolls.\n"
        "- **Needed** with `solve_mode` `rolling_window`: no value gives one-step rolls.\n"
        "- Keep it **shorter** than `rolling_solve_horizon`.\n"
        "- Constant."),
    ("solve", "scaling"): (
        "[choice] Numerical scaling of this solve's LP. full (default): FlexTool rescales variables, constraints and costs and sets the solver's scaling. basic: no per-quantity rescaling. solver_only: only the solver's own scaling. off: no scaling at all. Try basic or solver_only if a solve fails numerically. The --scaling run option overrides it.",
        "[choice] Numerical scaling of the optimisation problem of this solve.\n"
        "- `full` (default): FlexTool **rescales** variables, constraints and costs, and sets the solver's scaling.\n"
        "- `basic`: **no** per-quantity rescaling.\n"
        "- `solver_only`: only the **solver's own** scaling.\n"
        "- `off`: **no** scaling at all.\n"
        "- Try `basic` or `solver_only` if a solve **fails numerically**."),
    ("solve", "solve_mode"): (
        "[choice] A single_solve or rolling_window for a set of rolling optimisation windows solved in a sequence.",
        "[choice] Whether the solve is one problem or a sequence of rolling windows.\n"
        "- `single_solve` (default): the solve is **one** problem.\n"
        "- `rolling_window`: the solve is a sequence of **rolls**, set by the `rolling_...` parameters."),
    ("solve", "solver"): (
        "[choice] Solver to use for this solve. One of polar-high's available_solvers ('highs', 'gurobi', 'cplex', 'xpress', 'copt'). HiGHS is the bundled default; commercial solvers require a separate install and license.",
        "[choice] Solver of this solve.\n"
        "- `highs` (default): the **bundled** HiGHS solver.\n"
        "- `gurobi`, `cplex`, `xpress`, `copt`: commercial solvers that need a **separate install** and license."),
    ("solve", "solver_arguments"): (
        "[text] Map of solver options (option name -> value), with the solver's own option names (e.g. presolve for HiGHS, Presolve for Gurobi). They apply to whichever solver the solve uses (solver) and are checked against FlexTool's list of that solver's options before the first solve: a name that is not one of its options is refused. They override the same option in the solver's option file (solver_config/<solver>.opt) and solver_mip_gap; the run's flags (e.g. --solver-time-limit) override them.",
        "[text] Solver options of this solve, with the solver's own names, e.g. `presolve` for HiGHS.\n"
        "- It is a map (option name -> value), checked against the **options of the solver**.\n"
        "- It **overrides** the solver's option file and `solver_mip_gap`, and the run's flags override it."),
    ("solve", "solver_mip_gap"): (
        "[-] Relative MIP optimality gap at which the solver may stop early. Normalised across solvers by polar-high. None = solver default.",
        "[-] Relative MIP gap at which the solver may stop, e.g. 0.01.\n"
        "- **No value** means the solver's default.\n"
        "- Constant."),
    ("solve", "solver_precommand"): (
        "[text] Not used: FlexTool never runs this command. Set a solver wrapper on your computer instead (see the solver documentation). Kept only so that older databases still read.",
        "[text] Not used: FlexTool never runs this command.\n"
        "- Set a **solver wrapper** on your computer instead."),
    ("solve", "stochastic_branches"): (
        "[-] Forecast branches of the solve (map: period, branch, analysis_time, realized → probability weight). Weights are normalised per start time. At most one branch per start time may be realized: yes. That branch is not a weighted forecast; it adds a realization solve over the committed time steps. Without it, the solve reports investments only.",
        "[-] Forecast branches of the solve with their probability weights.\n"
        "- The weights are **normalised** per start time.\n"
        "- At most one branch per start time is **`realized: yes`**, and it adds a realization solve.\n"
        "- Index: (map: period, branch, analysis_time, realized → probability weight)."),
    ("solve", "timeline_hole_multiplier"): (
        "[-] Multiplier applied to the inverse-step-duration term in nodeBalance_eq and storage-binding constraints across timeline gaps (holes).  Tunes how strongly state differences are penalised across discontinuities in the timeline.  Default 1.0 mirrors the .mod default and matches pre-v44 Python-convention behaviour.",
        "[-] Not used by the model: FlexTool reads it but applies it nowhere.\n"
        "- **Changing** it does not change the results.\n"
        "- Constant."),
    ("solve", "years_represented"): (
        "[years] Map to indicate how many years the period represents before the next period in the solve. Used for discounting. Can be below one (multiple periods in one year). Index: period, value: years.",
        "[years] How many years each period represents until the next period, for discounting.\n"
        "- It can be **below 1**, for several periods in one year.\n"
        "- Index: period, value: years."),
    ("storage", "age_at_model_start"): (
        "[years] Age of the existing storage capacity at the start of the model. Its end of life is lifetime_technical minus the age from the model start, rounded to a period start by end_of_life_method; with lifetime_method reinvest_automatic the existing storage capacity reaches its end of life (its age less the replacements before the model start) and is then replaced. Only for a constant number_of_existing_storages: with a per-period number_of_existing_storages the age is not used (a warning). Give age_at_model_start or build_year, not both. No value: new at the model start. Constant, 0 or more.",
        "[years] Age of the existing storage capacity at the start of the model.\n"
        "- **No value** means the capacity is new at the model start.\n"
        "- **Works only** if `number_of_existing_storages` is constant.\n"
        "- Give this **or** `build_year`, not both.\n"
        "- Constant, 0 or more."),
    ("storage", "availability"): (
        "[-] e.g. 0.9 means 90%. Availability of the flow (power) capacity in each step. A built-in storage's flow limits use availability x the flow capacity (round_trip_combined_limit: charge + discharge together at most that; the other methods: each direction), and its charge and discharge profiles are shares of it; node_is_the_storage flows through its units and connections, which have their own availability. It does not limit the energy capacity: stored energy stays stored while the storage cannot charge or discharge. It also scales the state profiles (storage__profile with profile_target state: a share of the energy capacity x availability). Constant, period, time or period+time; stochastic time for node_is_the_storage only (a built-in storage's flow capacity takes none).",
        "[-] Share of the flow capacity available in each time step, e.g. 0.9 for 90%.\n"
        "- Stored energy **stays** in the storage while it cannot charge or discharge.\n"
        "- It also **scales** the state profiles (`storage__profile`).\n"
        "- Constant, period, time or period+time, and stochastic time only for `node_is_the_storage`."),
    ("storage", "build_year"): (
        "[year] Calendar year the existing storage capacity was built: its age at the model start is model.start_year minus build_year. Needs model.start_year and must not be after it. Not with age_at_model_start. Only for a constant number_of_existing_storages: with a per-period number_of_existing_storages it is not used (a warning). Constant.",
        "[year] Year the existing storage capacity was built, e.g. 2015.\n"
        "- **Needs** `model.start_year`, and must not be after it.\n"
        "- **Works only** if `number_of_existing_storages` is constant.\n"
        "- Give this **or** `age_at_model_start`, not both.\n"
        "- Constant."),
    ("storage", "constraint_energy_capacity_coeff"): (
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient). Puts the storage capacity in service in each period on the left side of the user constraint (existing plus investments still in service minus retirements). Coefficient per MWh. Capacity in construction is not included.",
        "[unit of the constraint per MWh] Coefficient of the energy capacity in service in user constraints.\n"
        "- It **counts** existing plus invested minus retired capacity, not capacity in construction.\n"
        "- Index: constraint name, value: coefficient."),
    ("storage", "constraint_energy_cumulative_pre_built_capacity_coeff"): (
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity in service at the start of each period on the left side of the user constraint. This is existing capacity plus capacity that came online in earlier periods, minus earlier retirements. Capacity coming online in the period itself is in the invested term. Coefficient per MWh.",
        "[unit of the constraint per MWh] Coefficient of the energy capacity in service at the start of each period.\n"
        "- **Capacity coming online** in the period itself is in `constraint_energy_invested_capacity_coeff`.\n"
        "- Index: constraint name, value: coefficient."),
    ("storage", "constraint_energy_in_construction_capacity_coeff"): (
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient). Puts the storage capacity in construction in each period on the left side of the user constraint. Capacity is in construction from the period of the investment decision until it comes online. It is zero without a construction lead time. Coefficient per MWh.",
        "[unit of the constraint per MWh] Coefficient of the energy capacity in construction in user constraints.\n"
        "- It is **zero** without a `construction_lead_time`.\n"
        "- Index: constraint name, value: coefficient."),
    ("storage", "constraint_energy_invested_capacity_coeff"): (
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity that comes online in each period on the left side of the user constraint. Without a construction lead time, this is the capacity invested in that period. Coefficient per MWh.",
        "[unit of the constraint per MWh] Coefficient of the energy capacity coming online in user constraints.\n"
        "- Index: constraint name, value: coefficient."),
    ("storage", "constraint_energy_retired_capacity_coeff"): (
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient). Puts the storage capacity retired in each period on the left side of the user constraint. Coefficient per MWh.",
        "[unit of the constraint per MWh] Coefficient of the energy capacity retired in user constraints.\n"
        "- Index: constraint name, value: coefficient."),
    ("storage", "constraint_state_coeff"): (
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient) to represent the participation of the storage state in user-defined constraints. [state x coefficient] will be on the left side of the equation.",
        "[unit of the constraint per MWh] Coefficient of the storage state in user constraints.\n"
        "- Index: constraint name, value: coefficient."),
    ("storage", "construction_lead_time"): (
        "[years] Time from the investment decision until the storage capacity starts to operate. The start is rounded to the start of a period (see construction_lead_time_method). Investments whose rounded start is after the end of the solve or the model horizon are not offered, with a warning. Constant or period. Default 0.",
        "[years] Time from the investment decision until the storage capacity starts to operate.\n"
        "- `construction_lead_time_method` **rounds** the start to a period start.\n"
        "- Constant or period."),
    ("storage", "construction_lead_time_method"): (
        "[choice] How the start of operation (decision year plus construction_lead_time) is rounded to the start of a period. immediate: no lead time, the storage capacity operates from the decision period. closest_seam: the nearest period start; a tie goes to the later one. previous_seam: the period start before. next_seam: the period start after. Without a value: immediate when there is no lead time, else closest_seam.",
        "[choice] How the start of operation is rounded to the start of a period.\n"
        "- `closest_seam`: rounds to the **nearest** period start, and a tie goes to the later one.\n"
        "- `previous_seam`: rounds to the period start **before**.\n"
        "- `next_seam`: rounds to the period start **after**.\n"
        "- `immediate`: the capacity operates **from the decision period**, without a lead time.\n"
        "- **No value** means `immediate` without a `construction_lead_time`, else `closest_seam`."),
    ("storage", "cumulative_max_capacity"): (
        "[MWh] Maximum cumulative capacity (considers existing, invested and retired capacity). Constant or period. inf means no limit in that period.",
        "[MWh] Largest energy capacity in service (existing, invested and retired) in each period.\n"
        "- **Works only** with `invest_method` `cumulative_limits`.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("storage", "cumulative_min_capacity"): (
        "[MWh] Minimum cumulative capacity (considers existing, invested and retired capacity). Constant or period. 0 or -inf means no minimum in that period.",
        "[MWh] Smallest energy capacity in service (existing, invested and retired) in each period.\n"
        "- **Works only** with `invest_method` `cumulative_limits`.\n"
        "- 0 or `-inf` means **no minimum** in that period.\n"
        "- Constant or period."),
    ("storage", "discount_rate"): (
        "[-] e.g. 0.05 means 5% per year. Discount rate for investments (WACC). Reflects the financing cost and risk premium for this technology. In the same terms as the cost inputs: a real rate for inputs in real prices, a nominal rate for nominal inputs. Not the model's social_discount_rate, which weighs costs over time. Used to annualize investment costs over the payback time, sized so that the yearly payments are worth the invest cost at this rate when the capacity starts to operate: annuity = invest cost x r / (1 - (1 + r)^-payback_time) x (1 + r)^(discount_offset_investment - 1). 0 gives the straight-line annuity invest cost / payback_time. No value means 0.05. Must be 0 or above. Constant or period.",
        "[-] Interest rate (WACC) for annualising the investment costs, e.g. 0.05 for 5% per year.\n"
        "- Use a **real** rate for inputs in real prices, a **nominal** rate for nominal inputs.\n"
        "- It is **not** the model's `social_discount_rate`, which weighs costs over time.\n"
        "- Constant or period."),
    ("storage", "end_of_life_method"): (
        "[choice] How the end of life of storage capacity (start of operation plus lifetime_technical; existing storage capacity: lifetime_technical minus its age, from the model start) is rounded to a period start. closest_seam (default): the nearer start, a tie goes to the later one. next_seam: the start at or after it (operates to the end of the period its life ends in; the rounding of FlexTool 4.5 and earlier). previous_seam: the start at or before it (gone for that whole period; for capacity-adequacy studies, which must not count capacity past its life). The yearly investment cost is paid for each year in service. An end of life after the model horizon keeps the storage capacity to the end. Used with every lifetime_method (with reinvest_automatic it sets when each plant is replaced).",
        "[choice] How the end of life of the storage capacity is rounded to the start of a period.\n"
        "- `closest_seam` (default): rounds to the **nearest** period start, and a tie goes to the later one.\n"
        "- `next_seam`: rounds to the period start **at or after** it, so the capacity serves to its end.\n"
        "- `previous_seam`: rounds to the period start **at or before** it, e.g. for capacity-adequacy studies."),
    ("storage", "fixed_cost_energy"): (
        "[CUR/kWh/a] Annual fixed cost for storage. New storage capacity pays it only while it operates. Constant or period.",
        "[CUR/kWh/a] Annual fixed cost of the energy capacity.\n"
        "- New capacity **pays it only** while it operates.\n"
        "- Constant or period."),
    ("storage", "invest_cost_energy"): (
        "[CUR/kWh] Overnight investment cost of new energy capacity of the storage. It is annualized over payback_time with discount_rate; with lifetime_method reinvest_choice or no_reinvestment that annuity is spread evenly over lifetime_technical and paid for each year the storage capacity is in service (with reinvest_automatic: each replacement at the invest_cost_energy of the period it comes online, for its years in service). Construction time costs with their interest must be included here. Constant or period: the value of the period when the storage capacity is built (comes online) is used. A built-in storage's flow capacity has its own invest cost (invest_cost_flow); tie_energy_power_ratio_method, else the invest costs given, decides whether the parts are invested together.",
        "[CUR/kWh] Overnight investment cost of new energy capacity.\n"
        "- **Include** the construction-time costs and their interest.\n"
        "- It is **annualised** over `payback_time` with `discount_rate`.\n"
        "- The flow capacity has **its own** cost, `invest_cost_flow`.\n"
        "- Constant or period, and the value of the period when the capacity comes online is used."),
    ("storage", "invest_cost_flow"): (
        "[CUR/kW] Overnight investment cost of new flow capacity (built-in), on top of invest_cost_energy. With only one of the two invest costs, energy and flow are invested together; with both, separately (unless tie_energy_power_ratio_method says otherwise). Constant or period.",
        "[CUR/kW] Overnight investment cost of new flow capacity, on top of `invest_cost_energy`.\n"
        "- With **one** of the two costs, energy and flow are invested together.\n"
        "- With **both**, they are invested separately, unless `tie_energy_power_ratio_method` ties them.\n"
        "- Constant or period."),
    ("storage", "invest_forced"): (
        "[MWh] Forces exactly this much new storage capacity to come online in the period, overriding the investment optimisation (as setting invest_min and invest_max equal). Constant or period.",
        "[MWh] New energy capacity that must come online in the period.\n"
        "- The model **must build** exactly this much instead of choosing.\n"
        "- Constant or period."),
    ("storage", "invest_max_period"): (
        "[MWh] Largest allowed storage capacity coming online in each period. Existing capacity and retirements do not change it. With a construction lead time, the investment is decided earlier. Constant or period. inf means no limit in that period.",
        "[MWh] Largest new energy capacity coming online in each period.\n"
        "- **Works only** with an `invest_method` that has period limits.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("storage", "invest_max_total"): (
        "[MWh] Largest allowed total investment over all solves. Every investment decision counts, also reinvestments and investments that are no longer in service. Retirements and existing capacity do not reduce it. To limit the capacity in service, use cumulative_max_capacity. Constant.",
        "[MWh] Largest total investment over all solves.\n"
        "- **Every decision counts**, also reinvestments and capacity no longer in service.\n"
        "- **Works only** with an `invest_method` that has total limits.\n"
        "- To limit the **capacity in service**, use `cumulative_max_capacity`.\n"
        "- Constant."),
    ("storage", "invest_min_period"): (
        "[MWh] Smallest required storage capacity coming online in each period. Existing capacity and retirements do not change it. With a construction lead time, the investment is decided earlier. Constant or period. 0 or -inf means no minimum in that period.",
        "[MWh] Smallest new energy capacity coming online in each period.\n"
        "- **Works only** with an `invest_method` that has period limits.\n"
        "- 0 or `-inf` means **no minimum** in that period.\n"
        "- Constant or period."),
    ("storage", "invest_min_total"): (
        "[MWh] Smallest required total investment over all solves. Every investment decision counts, also reinvestments and investments that are no longer in service. Retirements and existing capacity do not reduce it. To limit the capacity in service, use cumulative_max_capacity. Constant.",
        "[MWh] Smallest total investment over all solves.\n"
        "- **Every decision counts**, also reinvestments and capacity no longer in service.\n"
        "- **Works only** with an `invest_method` that has total limits.\n"
        "- Constant."),
    ("storage", "life_extension_cost"): (
        "[CUR/kWh] One-off cost of keeping storage capacity in service for life_extension_years beyond the end of its lifetime_technical, paid when the extension starts: at the end of life (rounded by end_of_life_method). The model decides how much of the storage capacity still in service at its end of life to extend, at most all of it; no invest_method is needed, but the period the extension starts in must be an invest_period of the solve. The extension is priced as a plant of its own: life_extension_cost plus the net_salvage_value the capacity would have received at its end of life (given up: it stays in the plant), financed at discount_rate over life_extension_years, less the net_salvage_value received at the extended end of life, paid as a level yearly cost for each year in service, with the fixed_cost of each year. With lifetime_method reinvest_choice it competes with new capacity; with no_reinvestment it is the only way to keep the capacity after its end of life. Not with reinvest_automatic, whose capacity is replaced at its end of life (an input error). An extension is never extended again. Extended capacity can be retired when invest_method allows retirement, and counts as capacity, not as investment, in the investment limits. Give both life_extension_cost and life_extension_years, or neither. Constant or period: the value of the period the extension starts in is used.",
        "[CUR/kWh] One-off cost of keeping storage capacity in service beyond its `lifetime_technical`.\n"
        "- Give it **together with** `life_extension_years`.\n"
        "- The model **decides** how much capacity to extend.\n"
        "- The period the extension starts in must be an **invest period** of the solve.\n"
        "- It does **not work** with `lifetime_method` `reinvest_automatic`.\n"
        "- Constant or period."),
    ("storage", "life_extension_years"): (
        "[years] How long storage capacity can be kept in service beyond the end of its lifetime_technical for life_extension_cost (see there): the extended end of life is the end of life plus life_extension_years, rounded by end_of_life_method; the extension is financed over these years at discount_rate. Give both life_extension_cost and life_extension_years, or neither. Must be above 0. Constant or period: the value of the period the extension starts in is used.",
        "[years] How long storage capacity can stay in service beyond its `lifetime_technical`.\n"
        "- Give it **together with** `life_extension_cost`.\n"
        "- The value must be **above 0**.\n"
        "- Constant or period."),
    ("storage", "lifetime_method"): (
        "[choice] What happens when capacity reaches the end of its lifetime_technical. reinvest_automatic: the plant is replaced, without a model choice, by a plant at the invest costs (invest_cost_energy and a built-in storage's invest_cost_flow), discount_rate, payback_time, lifetime_technical and net_salvage_value of the period the replacement comes online, and so on to the end of the model horizon (a constant number_of_existing_storages too, free without an invest cost); each plant pays its own level yearly cost for its years in service, and retiring the capacity avoids the replacements still to come. reinvest_choice (default): the capacity retires at the end of its lifetime_technical and the model decides how much new capacity to build. no_reinvestment: the capacity retires at the end of its lifetime_technical; investment is possible only during the first technical lifetime from the model start, and the capacity is not rebuilt. The investment cost of a plant is paid as a level yearly cost of its lifetime_technical (the annuity over payback_time spread over it, its net_salvage_value netted in) for each year it is in service. Without lifetime_technical the capacity never reaches an end of life, whatever the method. A per-period number_of_existing_storages is a schedule that no method ends or replaces: the method applies to the rest.",
        "[choice] What happens when storage capacity reaches the end of its `lifetime_technical`.\n"
        "- `reinvest_choice` (default): the capacity **retires**, and the model decides how much new capacity to build.\n"
        "- `reinvest_automatic`: the capacity is **replaced** automatically, to the end of the model horizon.\n"
        "- `no_reinvestment`: the capacity retires, and investment is possible only in the **first lifetime**."),
    ("storage", "lifetime_technical"): (
        "[years] Technical lifetime: how long the storage capacity operates. It starts when the storage capacity starts to operate: with a construction lead time, after the construction. Its end is rounded to a period start by end_of_life_method; for a constant number_of_existing_storages it counts from the model start minus age_at_model_start (or model.start_year - build_year). A per-period number_of_existing_storages is a schedule that it never ends. What happens at its end depends on lifetime_method: reinvest_automatic replaces the storage capacity (to the end of the model horizon), reinvest_choice retires it, no_reinvestment retires it and allows investment only during the first technical lifetime from the model start. Without payback_time, the invest costs (invest_cost_energy and a built-in storage's invest_cost_flow) are annualized over it. Required when the storage invests or retires with a cost (an invest cost, net_salvage_value) and has no payback_time. Without it the capacity never reaches an end of life, whatever lifetime_method. Constant or period: the value of the period when the storage capacity comes online is used, for existing storage capacity that of the first period. A built-in storage's flow capacity has the same lifetime (one lifecycle for the whole storage).",
        "[years] How long the storage capacity operates.\n"
        "- `lifetime_method` says what happens **at the end** of it.\n"
        "- **No value** means the capacity never reaches an end of life.\n"
        "- Without `payback_time`, the investment costs are **annualised** over it.\n"
        "- Constant or period."),
    ("storage", "net_salvage_value"): (
        "[CUR/kWh] Net salvage value: scrap value minus decommissioning cost, negative when decommissioning costs more than the scrap is worth. A retirement of existing capacity receives it in full at the start of the retirement period (the investment in existing capacity is sunk); a per-period number_of_existing_storages is a schedule without a salvage value. The value at the end of life is a level yearly credit over the lifetime at discount_rate (with reinvest_automatic for each plant of the chain; a replacement without an invest_cost keeps it): it lowers the yearly cost of new storage capacity, existing storage capacity holds it over its service years, and a retirement gives the credits back. Constant or period: the value of the period the salvage happens in, after the last period the last value.",
        "[CUR/kWh] Scrap value minus decommissioning cost, received at retirement or at the end of life.\n"
        "- It is **negative** when decommissioning costs more than the scrap is worth.\n"
        "- Constant or period."),
    ("storage", "number_of_existing_storages"): (
        "[count] Number of existing units of the storage: the existing capacity is number_of_existing_storages x unit_size_energy. Default 0. Constant or period. A constant is the count at the model start: the storage capacity ends at the end of its life (lifetime_technical minus its age, from age_at_model_start or build_year, rounded by end_of_life_method; with lifetime_method reinvest_automatic it is then replaced). A period map is the count of each period, a schedule: lifetime and age never end it, it is never replaced and has no salvage value, and it must give every period of each solve. A built-in storage's flow capacity follows the same count.",
        "[count] Number of existing units of the storage.\n"
        "- The existing capacity is this number times **`unit_size_energy`** (and `unit_size_flow`).\n"
        "- A **period map** is a schedule: it never reaches an end of life and is never replaced.\n"
        "- Constant or period."),
    ("storage", "payback_time"): (
        "[years] Years over which the invest costs (invest_cost_energy and a built-in storage's invest_cost_flow) are annualized with discount_rate (the annuity factor): with discount_rate it sets the size of the yearly investment cost. With lifetime_method reinvest_choice or no_reinvestment the present value of the annuity (discounted at the model social_discount_rate) is spread evenly over lifetime_technical and paid for each year the capacity is in service: with discount_rate equal to social_discount_rate payback_time changes nothing (a whole number of years), below it a shorter payback_time costs more. With reinvest_automatic each plant (the first one and each replacement) is priced the same way, at the values of the period it comes online. No value: lifetime_technical. Must be above 0. Constant or period: the value of the period when the storage capacity comes online is used.",
        "[years] Years over which the investment costs are annualised with `discount_rate`.\n"
        "- **No value** means `lifetime_technical`.\n"
        "- The value must be **above 0**.\n"
        "- Constant or period."),
    ("storage", "retire_max_period"): (
        "[MWh] Largest allowed retirement of storage capacity in each period. Counts only what is retired in that period; existing capacity and investments do not change it. Constant or period. inf means no limit in that period.",
        "[MWh] Largest energy capacity retired in each period.\n"
        "- **Works only** with an `invest_method` that retires with period limits.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("storage", "retire_max_total"): (
        "[MWh] Largest allowed total retirement over all solves. Investments and existing capacity do not change it. Constant.",
        "[MWh] Largest total retirement over all solves.\n"
        "- **Works only** with an `invest_method` that retires with total limits.\n"
        "- Constant."),
    ("storage", "retire_min_period"): (
        "[MWh] Smallest required retirement of storage capacity in each period. Counts only what is retired in that period; existing capacity and investments do not change it. Constant or period. 0 or -inf means no minimum in that period.",
        "[MWh] Smallest energy capacity retired in each period.\n"
        "- **Works only** with an `invest_method` that retires with period limits.\n"
        "- 0 or `-inf` means **no minimum** in that period.\n"
        "- Constant or period."),
    ("storage", "retire_min_total"): (
        "[MWh] Smallest required total retirement over all solves. Investments and existing capacity do not change it. Constant.",
        "[MWh] Smallest total retirement over all solves.\n"
        "- **Works only** with an `invest_method` that retires with total limits.\n"
        "- Constant."),
    ("storage", "self_discharge_loss"): (
        "[-] e.g. 0.01 means 1% per hour. Loss of stored energy over time: the content shrinks by the factor 1/(1 + loss) every hour (with 0.01, by about 0.99% per hour), decaying continuously at ln(1 + loss) per hour. Constant, period, time or period+time.",
        "[-] Loss of stored energy per hour, e.g. 0.01 for 1% per hour.\n"
        "- 0.01 **removes** about 1% of the stored energy every hour.\n"
        "- Constant, period, time or period+time."),
    ("storage", "storage_binding_method"): (
        "[choice] How the storage state is kept over discontinuous timelines and from roll to roll. 'bind_within_timeblock' cycles the state within each timeblock; 'bind_within_period' cycles within each FlexTool period (blocks chain inside the period); 'bind_within_solve' cycles over the whole solve; 'bind_forward_only' (default) chains the state forward with no closure (where the solve chooses the start, the model ends at least at it). 'bind_within_solve_blended_weights', 'bind_within_period_blended_weights' and 'bind_forward_only_blended_weights' are the representative-period variants: the cycle or chain runs on the base-period chain of the chronological level, where storage_state_start, storage_state_end and use_reference_value act; in a solve whose timesets have no representative_period_weights a blended method is used as its plain variant. 'bind_intraperiod_blocks' is an aggregation method: the state is held constant within each block, the block-total flow is balanced and the blocks of a period loop. In a rolling_window solve without representative periods a cycle is closed over the rolls: a roll that starts inside the solve or period continues it from the level realised by the previous roll and ends its part at least at that level, and the roll(s) holding its end end it at the level it started from; such a solve uses bind_within_timeblock as bind_within_period and needs a continuous timeline (a period with several timeblocks is a configuration error). A rolling solve on representative periods is a configuration error, and so is bind_forward_only (also the default), bind_within_solve, bind_within_period or bind_intraperiod_blocks in a solve on representative periods (use a blended method or bind_within_timeblock). storage_start_end_method fixes the start and the end of the whole model.",
        "[choice] How the storage state is carried over the timeline and from roll to roll.\n"
        "- `bind_forward_only` (default): the state is carried **forward**, without a cycle.\n"
        "- `bind_within_timeblock`: the state **cycles** within each timeblock.\n"
        "- `bind_within_period`: the state **cycles** within each period.\n"
        "- `bind_within_solve`: the state **cycles** over the whole solve.\n"
        "- `bind_forward_only_blended_weights`: works as `bind_forward_only` on **representative periods**.\n"
        "- `bind_within_period_blended_weights`: works as `bind_within_period` on **representative periods**.\n"
        "- `bind_within_solve_blended_weights`: works as `bind_within_solve` on **representative periods**.\n"
        "- `bind_intraperiod_blocks`: the state is **constant** within each aggregated block."),
    ("storage", "storage_nested_method"): (
        "[choice] Used in nested solve sequences: how this storage follows the plan that the upper-level solve hands to the lower-level solves it contains (for the periods of its plans_to_lower_solve_periods). fix_nothing (default): not at all. fix_quantity: the lower solve's state at the end of its horizon is the upper level at that moment (interpolated inside an upper step). follow_quantity: at least the planned level; each MWh below it at a horizon end costs storage_nested_shortfall_penalty, and the level is never below the plan at the end of the model (and at each period end for storages bound over periods). fix_usage: the lower solve's net use of the storage is at most the upper solve's, counted from the start of the period (less what its earlier rolls used; an upper step that the horizon cuts counts pro rata). fix_price: the lower solve values its end state at the upper solve's price; requires storage_state_reference_price. A lower solve whose end is fixed this way starts from the upper solve's planned level where neither a realised level nor fix_start applies, and also over a realised level where the upper solve's plan restarts (fix_quantity, follow_quantity, fix_usage): at the start of a period for bind_within_period, at the start of the upper solve for bind_within_solve in a rolling solve. From a solve with representative periods, fix_quantity and follow_quantity follow the plan of a storage with a *_blended_weights storage_binding_method.",
        "[choice] How the storage in a lower solve follows the plan of the upper solve (nested solves).\n"
        "- `fix_nothing` (default): the storage does **not follow** the plan.\n"
        "- `fix_quantity`: the storage ends each horizon **at the planned level**.\n"
        "- `follow_quantity`: the storage ends **at least at** the plan, or pays `storage_nested_shortfall_penalty`.\n"
        "- `fix_usage`: the storage **uses at most** what the upper solve used.\n"
        "- `fix_price`: the end state gets the **upper solve's price** and needs `storage_state_reference_price`."),
    ("storage", "storage_solve_horizon_method"): (
        "[choice] Choice how to treat storage state at the end of time horizon of each solve. 'free' lets the model choose the end state. 'use_reference_value' forces the end state to the specific value set in 'storage_state_reference_value'. 'use_reference_price' gives the storage state a price in the objective function based on the 'storage_state_reference_price'. ",
        "[choice] How the storage state is treated at the end of each solve.\n"
        "- `free` (default): the model **chooses** the end state.\n"
        "- `use_reference_value`: the end state is **fixed** to `storage_state_reference_value`.\n"
        "- `use_reference_price`: the end state is **priced** at `storage_state_reference_price`."),
    ("storage", "storage_start_end_method"): (
        "[choice] Whether the storage state is fixed at the start and/or end of the whole model. fix_nothing (default): not fixed. fix_start, fix_end and fix_start_end use storage_state_start and storage_state_end, which must then have a value.",
        "[choice] Whether the storage state is fixed at the start and the end of the whole model.\n"
        "- `fix_nothing` (default): the state is **not fixed**.\n"
        "- `fix_start`: the state **starts** at `storage_state_start`.\n"
        "- `fix_end`: the state **ends** at `storage_state_end`.\n"
        "- `fix_start_end`: the state starts and ends at **both** values."),
    ("storage", "storage_state_end"): (
        "[-] 0-1, share of the storage capacity. Storage state at the end of the last solve, as a share of the storage capacity. Needed by fix_end and fix_start_end. Constant.",
        "[-] Storage state at the end of the last solve, as a share of the energy capacity, e.g. 0.5.\n"
        "- **Works only** with `fix_end` or `fix_start_end`.\n"
        "- Constant."),
    ("storage", "storage_state_reference_price"): (
        "[CUR/MWh] Price for the stored energy at the end of the solve horizon. Requires 'use_reference_price' in 'storage_solve_horizon_method'. Constant or period.",
        "[CUR/MWh] Price of the stored energy at the end of each solve.\n"
        "- **Works only** with `storage_solve_horizon_method` `use_reference_price`.\n"
        "- Constant or period."),
    ("storage", "storage_state_reference_value"): (
        "[-] 0-1, share of the storage capacity. Relative state of storage at then end of each solve (can be overwritten in the next solve).  Requires 'use_reference_value' in 'storage_solve_horizon_method' (without it the value is not used, note W-0319). Constant, period, time or period+time.",
        "[-] Storage state at the end of each solve, as a share of the energy capacity, e.g. 0.5.\n"
        "- **Works only** with `storage_solve_horizon_method` `use_reference_value`.\n"
        "- It is also the **baseline** of `storage_max_advance_time` and `storage_max_delay_time`.\n"
        "- Constant, period, time or period+time."),
    ("storage", "storage_state_start"): (
        "[-] 0-1, share of the storage capacity. Storage state at the start of the first solve, as a share of the storage capacity. Needed by fix_start and fix_start_end. Constant.",
        "[-] Storage state at the start of the first solve, as a share of the energy capacity, e.g. 0.5.\n"
        "- **Works only** with `fix_start` or `fix_start_end`.\n"
        "- Constant."),
    ("storage__profile", "profile_method"): (
        "[choice] Choice of profile method (upper_limit, lower_limit, fixed). Negative values also possible.\n",
        "[choice] How the profile limits the storage.\n"
        "- `upper_limit`: it is **at most** the profile.\n"
        "- `lower_limit`: it is **at least** the profile.\n"
        "- `fixed`: it **equals** the profile.\n"
        "- `none` (default): the profile sets **no limit**, and only its fees apply.\n"
        "- The profile values may be **negative**."),
    ("timeline", "timestep_duration"): (
        "[hours] Map of time steps in the timeline. Index: time step name, value: time step duration in hours.",
        "[hours] Time steps of the timeline with their durations.\n"
        "- Index: time step name, value: time step duration in hours."),
    ("timeset", "representative_period_weights"): (
        "[-] Representative-period weighting map (rank-2 nested Map: base period start timestep -> representative period start timestep -> weight).  Created by the representative-periods preprocess tool; declares how much each representative period stands in for each base period.  Its presence enables RP-aware storage-binding ('*_blended_weights'); its absence silently downgrades those methods to the non-RP behaviour.  Mutually exclusive with 'timeset_weights' on the same timeset. The forecast branches of a stochastic solve use the representative periods of their period.",
        "[-] How much each representative period stands in for each base period.\n"
        "- The representative-periods **tool** creates it.\n"
        "- It enables the **`_blended_weights`** storage binding methods.\n"
        "- It cannot be set **together with** `timeset_weights`.\n"
        "- Index: two levels (base period start timestep -> representative period start timestep -> weight)."),
    ("timeset", "timeline"): (
        "[name] The name of the timeline that the timeset uses. (String)",
        "[name] Timeline that the timeset uses.\n"
        "- Constant."),
    ("timeset", "timeset_duration"): (
        "[count of time steps] Index: name of the timestep that starts the timeset, value: duration of the block in timesteps. Defines the *selection*: which timesteps are in the solve and how many (this sets 'hours_in_solve'). Representativeness - each timestep's share of the year - is set separately by 'timeset_weights'.",
        "[count of time steps] Blocks of time steps in the solve: where each starts and how many steps it has.\n"
        "- It sets **which time steps** are in the solve.\n"
        "- `timeset_weights` sets how much each step **counts**.\n"
        "- Index: name of the timestep that starts the timeset, value: duration of the block in timesteps."),
    ("timeset", "timeset_weights"): (
        "[-] Weight of each time step (map, index time). Weights how much each step counts in costs, energy and demand scaling. Normalised per period. Forecast branches use the weights of their period. Other shapes are an error. Cannot be set on a timeset that also has representative_period_weights (error).",
        "[-] Weight of each time step in costs, energy and demand scaling.\n"
        "- The weights are **normalised** per period.\n"
        "- Forecast branches use the weights of **their period**.\n"
        "- It cannot be set **together with** `representative_period_weights`.\n"
        "- Index: time step, value: weight."),
}
