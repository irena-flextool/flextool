"""The data version 87 description layout of the connection classes (``connection``, ``connection__node``, ``connection__profile``): part of
:data:`.v87_layout.V87_DESCRIPTION_LAYOUT`, which says how the step applies it."""
from __future__ import annotations

#: ``{(class, name): (old text, laid-out text)}``; one line of source per line of the laid-out text.
LAYOUT: dict[tuple[str, str], tuple[str, str]] = {
    ("connection", "age_at_model_start"): (
        "[years] Age of the existing capacity at the start of the model. Its end of life is lifetime_technical minus the age from the model start, rounded to a period start by end_of_life_method; with lifetime_method reinvest_automatic the existing capacity reaches its end of life (its age less the replacements before the model start) and is then replaced. Only for a constant existing: with a per-period existing the age is not used (a warning). Give age_at_model_start or build_year, not both. No value: new at the model start. Constant, 0 or more.",
        "[years] Age of the existing capacity at the start of the model.\n"
        "- **No value** means the capacity is new at the model start.\n"
        "- **Works only** if `existing` is constant.\n"
        "- Give this **or** `build_year`, not both.\n"
        "- Constant, 0 or more."),
    ("connection", "availability"): (
        "[-] e.g. 0.9 means 90%. Fraction of capacity available for connection flows. Constant, period, time or period+time.",
        "[-] Share of the capacity available for the connection's flows, e.g. 0.9 for 90%.\n"
        "- Constant, period, time or period+time."),
    ("connection", "build_year"): (
        "[year] Calendar year the existing capacity was built: its age at the model start is model.start_year minus build_year. Needs model.start_year and must not be after it. Not with age_at_model_start. Only for a constant existing: with a per-period existing it is not used (a warning). Constant.",
        "[year] Year the existing capacity was built, e.g. 2015.\n"
        "- **Needs** `model.start_year`, and must not be after it.\n"
        "- **Works only** if `existing` is constant.\n"
        "- Give this **or** `age_at_model_start`, not both.\n"
        "- Constant."),
    ("connection", "constraint_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the connection's capacity in service in each period on the left side of the user constraint (existing plus investments still in service minus retirements). Coefficient per MW. Capacity in construction is not included.",
        "[unit of the constraint per MW] Coefficient of the capacity in service in user constraints.\n"
        "- It **counts** existing plus invested minus retired capacity, not capacity in construction.\n"
        "- Index: constraint name, value: coefficient."),
    ("connection", "constraint_cumulative_pre_built_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity in service at the start of each period on the left side of the user constraint. This is existing capacity plus capacity that came online in earlier periods, minus earlier retirements. Capacity coming online in the period itself is in the invested term. Coefficient per MW.",
        "[unit of the constraint per MW] Coefficient of the capacity in service at the start of each period.\n"
        "- **Capacity coming online** in the period itself is in `constraint_invested_capacity_coeff`.\n"
        "- Index: constraint name, value: coefficient."),
    ("connection", "constraint_in_construction_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity in construction in each period on the left side of the user constraint. Capacity is in construction from the period of the investment decision until it comes online. It is zero without a construction lead time. Coefficient per MW.",
        "[unit of the constraint per MW] Coefficient of the capacity in construction in user constraints.\n"
        "- It is **zero** without a `construction_lead_time`.\n"
        "- Index: constraint name, value: coefficient."),
    ("connection", "constraint_invested_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity that comes online in each period on the left side of the user constraint. Without a construction lead time, this is the capacity invested in that period. Coefficient per MW.",
        "[unit of the constraint per MW] Coefficient of the capacity coming online in user constraints.\n"
        "- Index: constraint name, value: coefficient."),
    ("connection", "constraint_online_coeff"): (
        "[unit of the constraint per unit online] A map of coefficients (Index: constraint name, value: coefficient). Puts the number of units of the connection online in each time step on the left side of the user constraint. One unit is virtual_unitsize; without it, the largest existing capacity, else 1000 MW (set virtual_unitsize when the capacity is invested). Needs online variables (a startup_method other than no_startup); a coefficient without them is an error. With startup_method linear or linear_fix_in_uc the number is continuous. For MW online, use the unit size (MW per unit) as the coefficient.",
        "[unit of the constraint per unit online] Coefficient of the number of units online in user constraints.\n"
        "- **Needs** online variables (`startup_method`), and counts both directions together.\n"
        "- One unit is **`virtual_unitsize`**: use the unit size as the coefficient for MW online.\n"
        "- Index: constraint name, value: coefficient."),
    ("connection", "constraint_retired_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity retired in each period on the left side of the user constraint. Coefficient per MW.",
        "[unit of the constraint per MW] Coefficient of the capacity retired in user constraints.\n"
        "- Index: constraint name, value: coefficient."),
    ("connection", "construction_lead_time"): (
        "[years] Time from the investment decision until the capacity starts to operate. The start is rounded to the start of a period (see construction_lead_time_method). Investments whose rounded start is after the end of the solve or the model horizon are not offered, with a warning. Constant or period. Default 0.",
        "[years] Time from the investment decision until the capacity starts to operate.\n"
        "- `construction_lead_time_method` **rounds** the start to a period start.\n"
        "- Constant or period."),
    ("connection", "construction_lead_time_method"): (
        "[choice] How the start of operation (decision year plus construction_lead_time) is rounded to the start of a period. immediate: no lead time, the capacity operates from the decision period. closest_seam: the nearest period start; a tie goes to the later one. previous_seam: the period start before. next_seam: the period start after. Without a value: immediate when there is no lead time, else closest_seam.",
        "[choice] How the start of operation is rounded to the start of a period.\n"
        "- `closest_seam`: rounds to the **nearest** period start, and a tie goes to the later one.\n"
        "- `previous_seam`: rounds to the period start **before**.\n"
        "- `next_seam`: rounds to the period start **after**.\n"
        "- `immediate`: the capacity operates **from the decision period**, without a lead time.\n"
        "- **No value** means `immediate` without a `construction_lead_time`, else `closest_seam`."),
    ("connection", "cumulative_max_capacity"): (
        "[MW] Maximum cumulative capacity (considers existing, invested and retired capacity). Constant or period. inf means no limit in that period.",
        "[MW] Largest capacity in service (existing, invested and retired) in each period.\n"
        "- **Works only** with `invest_method` `cumulative_limits`.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("connection", "cumulative_min_capacity"): (
        "[MW] Minimum cumulative capacity (considers existing, invested and retired capacity). Constant or period. 0 or -inf means no minimum in that period.",
        "[MW] Smallest capacity in service (existing, invested and retired) in each period.\n"
        "- **Works only** with `invest_method` `cumulative_limits`.\n"
        "- 0 or `-inf` means **no minimum** in that period.\n"
        "- Constant or period."),
    ("connection", "delay"): (
        "[hours] Not yet applied to connections (planned): a connection delay is ignored (the connection is modelled as if no delay were set) and the model warns about it. Model a delayed flow with a unit. Intended meaning: a time delay between the input node and the output node, either a constant time difference in hours or a map of time differences (index: time difference in hours, value: weight; the weights should sum to 1).",
        "[hours] Not applied to connections yet: the model ignores it with a warning.\n"
        "- Model a delayed flow with a **unit** and its `delay` instead.\n"
        "- Index: delay in hours, value: weight (or one constant)."),
    ("connection", "discount_rate"): (
        "[-] e.g. 0.05 means 5% per year. Discount rate for investments (WACC). Reflects the financing cost and risk premium for this technology. In the same terms as the cost inputs: a real rate for inputs in real prices, a nominal rate for nominal inputs. Not the model's social_discount_rate, which weighs costs over time. Used to annualize investment costs over the payback time, sized so that the yearly payments are worth invest_cost at this rate when the capacity starts to operate: annuity = invest_cost x r / (1 - (1 + r)^-payback_time) x (1 + r)^(discount_offset_investment - 1). 0 gives the straight-line annuity invest_cost / payback_time. No value means 0.05. Must be 0 or above. Constant or period.",
        "[-] Interest rate (WACC) for annualising the investment costs, e.g. 0.05 for 5% per year.\n"
        "- Use a **real** rate for inputs in real prices, a **nominal** rate for nominal inputs.\n"
        "- It is **not** the model's `social_discount_rate`, which weighs costs over time.\n"
        "- Constant or period."),
    ("connection", "efficiency"): (
        "[-] e.g. 0.9 means 90%. Efficiency of the connection. Constant, period, time or period+time.",
        "[-] Efficiency of the connection, e.g. 0.98.\n"
        "- `no_losses_no_variable_cost` **ignores** it, unless the nodes have different units of measure.\n"
        "- Constant, period, time or period+time."),
    ("connection", "end_of_life_method"): (
        "[choice] How the end of life of capacity (start of operation plus lifetime_technical; existing capacity: lifetime_technical minus its age, from the model start) is rounded to a period start. closest_seam (default): the nearer start, a tie goes to the later one. next_seam: the start at or after it (operates to the end of the period its life ends in; the rounding of FlexTool 4.5 and earlier). previous_seam: the start at or before it (gone for that whole period; for capacity-adequacy studies, which must not count capacity past its life). The yearly investment cost is paid for each year in service. An end of life after the model horizon keeps the capacity to the end. Used with every lifetime_method (with reinvest_automatic it sets when each plant is replaced).",
        "[choice] How the end of life of the capacity is rounded to the start of a period.\n"
        "- `closest_seam` (default): rounds to the **nearest** period start, and a tie goes to the later one.\n"
        "- `next_seam`: rounds to the period start **at or after** it, so the capacity serves to its end.\n"
        "- `previous_seam`: rounds to the period start **at or before** it, e.g. for capacity-adequacy studies."),
    ("connection", "existing"): (
        "[MW or count] Existing capacity or number of units. If virtual_unitsize is given, then existing is the number of units (capacity = existing × virtual_unitsize). Otherwise existing is the existing capacity of a single unit (typically in MW). Constant or period. A constant is the existing capacity at the model start: it ends at the end of its life (lifetime_technical minus its age, from age_at_model_start or build_year, rounded by end_of_life_method; with lifetime_method reinvest_automatic it is then replaced). A period map is the existing capacity of each period, a schedule: lifetime and age never end it, it is never replaced and has no salvage value, and it must give every period of each solve.",
        "[MW or count] Existing capacity of the connection, or the number of units with `virtual_unitsize`.\n"
        "- A **constant** ages and ends at the end of life, set by `lifetime_technical`.\n"
        "- A **period map** is a schedule: it never reaches an end of life and is never replaced.\n"
        "- Constant or period."),
    ("connection", "fixed_cost"): (
        "[CUR/kW/a] Annual fixed cost. New capacity pays it only while it operates. Constant or period.",
        "[CUR/kW/a] Annual fixed cost of the capacity.\n"
        "- New capacity **pays it only** while it operates.\n"
        "- Constant or period."),
    ("connection", "invest_cost"): (
        "[CUR/kW] Overnight investment cost of new capacity. It is annualized over payback_time with discount_rate; with lifetime_method reinvest_choice or no_reinvestment that annuity is spread evenly over lifetime_technical and paid for each year the capacity is in service (with reinvest_automatic: each replacement at the invest_cost of the period it comes online, for its years in service). Construction time costs with their interest must be included here. Constant or period: the value of the period when the capacity is built (comes online) is used.",
        "[CUR/kW] Overnight investment cost of new capacity.\n"
        "- **Include** the construction-time costs and their interest.\n"
        "- It is **annualised** over `payback_time` with `discount_rate`.\n"
        "- Constant or period, and the value of the period when the capacity comes online is used."),
    ("connection", "invest_max_period"): (
        "[MW] Largest allowed capacity coming online in each period. Existing capacity and retirements do not change it. With a construction lead time, the investment is decided earlier. Constant or period. inf means no limit in that period.",
        "[MW] Largest new capacity coming online in each period.\n"
        "- **Works only** with an `invest_method` that has period limits.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("connection", "invest_max_total"): (
        "[MW] Largest allowed total investment over all solves. Every investment decision counts, also reinvestments and investments that are no longer in service. Retirements and existing capacity do not reduce it. To limit the capacity in service, use cumulative_max_capacity. Constant.",
        "[MW] Largest total investment over all solves.\n"
        "- **Every decision counts**, also reinvestments and capacity no longer in service.\n"
        "- **Works only** with an `invest_method` that has total limits.\n"
        "- To limit the **capacity in service**, use `cumulative_max_capacity`.\n"
        "- Constant."),
    ("connection", "invest_method"): (
        "[choice] Choice of investment method: not_allowed, invest and retire indicate availability of investment and retirement. no_limit removes all limits even if there are limiting values set. period uses values set in invest/retire_max/min_period. total uses values set in invest/retire_max/min_total.",
        "[choice] Whether the connection may invest and retire, and with which limits.\n"
        "- `not_allowed` (default): the connection **cannot** invest or retire.\n"
        "- `invest_...`, `retire_...`, `invest_retire_...`: the connection may **invest**, **retire** or both.\n"
        "- `..._period`, `..._total`, `..._period_total`: the **limits** apply per period, in total or both.\n"
        "- `..._no_limit`: the connection invests or retires **without limits**.\n"
        "- `cumulative_limits`: `cumulative_min_capacity` and `cumulative_max_capacity` **bound** the capacity in service."),
    ("connection", "invest_min_period"): (
        "[MW] Smallest required capacity coming online in each period. Existing capacity and retirements do not change it. With a construction lead time, the investment is decided earlier. Constant or period. 0 or -inf means no minimum in that period.",
        "[MW] Smallest new capacity coming online in each period.\n"
        "- **Works only** with an `invest_method` that has period limits.\n"
        "- 0 or `-inf` means **no minimum** in that period.\n"
        "- Constant or period."),
    ("connection", "invest_min_total"): (
        "[MW] Smallest required total investment over all solves. Every investment decision counts, also reinvestments and investments that are no longer in service. Retirements and existing capacity do not reduce it. To limit the capacity in service, use cumulative_max_capacity. Constant.",
        "[MW] Smallest total investment over all solves.\n"
        "- **Every decision counts**, also reinvestments and capacity no longer in service.\n"
        "- **Works only** with an `invest_method` that has total limits.\n"
        "- Constant."),
    ("connection", "is_DC"): (
        "[yes/no] Whether the connection is DC. Its flow into a group with a non-synchronous limit counts as non-synchronous, in both directions. Default no.",
        "[yes/no] Whether the connection is DC.\n"
        "- Its flow into a group with a **non-synchronous limit** counts as non-synchronous, in both directions."),
    ("connection", "life_extension_cost"): (
        "[CUR/kW] One-off cost of keeping capacity in service for life_extension_years beyond the end of its lifetime_technical, paid when the extension starts: at the end of life (rounded by end_of_life_method). The model decides how much of the capacity still in service at its end of life to extend, at most all of it; no invest_method is needed, but the period the extension starts in must be an invest_period of the solve. The extension is priced as a plant of its own: life_extension_cost plus the net_salvage_value the capacity would have received at its end of life (given up: it stays in the plant), financed at discount_rate over life_extension_years, less the net_salvage_value received at the extended end of life, paid as a level yearly cost for each year in service, with the fixed_cost of each year. With lifetime_method reinvest_choice it competes with new capacity; with no_reinvestment it is the only way to keep the capacity after its end of life. Not with reinvest_automatic, whose capacity is replaced at its end of life (an input error). An extension is never extended again. Extended capacity can be retired when invest_method allows retirement, and counts as capacity, not as investment, in the investment limits. Give both life_extension_cost and life_extension_years, or neither. Constant or period: the value of the period the extension starts in is used.",
        "[CUR/kW] One-off cost of keeping capacity in service beyond its `lifetime_technical`.\n"
        "- Give it **together with** `life_extension_years`.\n"
        "- The model **decides** how much capacity to extend.\n"
        "- The period the extension starts in must be an **invest period** of the solve.\n"
        "- It does **not work** with `lifetime_method` `reinvest_automatic`.\n"
        "- Constant or period."),
    ("connection", "life_extension_years"): (
        "[years] How long capacity can be kept in service beyond the end of its lifetime_technical for life_extension_cost (see there): the extended end of life is the end of life plus life_extension_years, rounded by end_of_life_method; the extension is financed over these years at discount_rate. Give both life_extension_cost and life_extension_years, or neither. Must be above 0. Constant or period: the value of the period the extension starts in is used.",
        "[years] How long capacity can stay in service beyond its `lifetime_technical`.\n"
        "- Give it **together with** `life_extension_cost`.\n"
        "- The value must be **above 0**.\n"
        "- Constant or period."),
    ("connection", "lifetime_method"): (
        "[choice] What happens when capacity reaches the end of its lifetime_technical. reinvest_automatic: the plant is replaced, without a model choice, by a plant at the invest_cost, discount_rate, payback_time, lifetime_technical and net_salvage_value of the period the replacement comes online, and so on to the end of the model horizon (a constant existing too, free without an invest_cost); each plant pays its own level yearly cost for its years in service, and retiring the capacity avoids the replacements still to come. reinvest_choice (default): the capacity retires at the end of its lifetime_technical and the model decides how much new capacity to build. no_reinvestment: the capacity retires at the end of its lifetime_technical; investment is possible only during the first technical lifetime from the model start, and the capacity is not rebuilt. The investment cost of a plant is paid as a level yearly cost of its lifetime_technical (the annuity over payback_time spread over it, its net_salvage_value netted in) for each year it is in service. Without lifetime_technical the capacity never reaches an end of life, whatever the method. A per-period existing is a schedule that no method ends or replaces: the method applies to the rest.",
        "[choice] What happens when capacity reaches the end of its `lifetime_technical`.\n"
        "- `reinvest_choice` (default): the capacity **retires**, and the model decides how much new capacity to build.\n"
        "- `reinvest_automatic`: the capacity is **replaced** automatically, to the end of the model horizon.\n"
        "- `no_reinvestment`: the capacity retires, and investment is possible only in the **first lifetime**."),
    ("connection", "lifetime_technical"): (
        "[years] Technical lifetime: how long the capacity operates. It starts when the capacity starts to operate: with a construction lead time, after the construction. Its end is rounded to a period start by end_of_life_method; for a constant existing it counts from the model start minus age_at_model_start (or model.start_year - build_year). A per-period existing is a schedule that it never ends. What happens at its end depends on lifetime_method: reinvest_automatic replaces the capacity (to the end of the model horizon), reinvest_choice retires it, no_reinvestment retires it and allows investment only during the first technical lifetime from the model start. Without payback_time, invest_cost is annualized over it. Required when the connection invests or retires with a cost (invest_cost, net_salvage_value) and has no payback_time. Without it the capacity never reaches an end of life, whatever lifetime_method. Constant or period: the value of the period when the capacity comes online is used, for existing capacity that of the first period.",
        "[years] How long the capacity operates.\n"
        "- `lifetime_method` says what happens **at the end** of it.\n"
        "- **No value** means the capacity never reaches an end of life.\n"
        "- Without `payback_time`, the investment cost is **annualised** over it.\n"
        "- Constant or period."),
    ("connection", "net_salvage_value"): (
        "[CUR/kW] Net salvage value: scrap value minus decommissioning cost, negative when decommissioning costs more than the scrap is worth. A retirement of existing capacity receives it in full at the start of the retirement period (the investment in existing capacity is sunk); a per-period existing is a schedule without a salvage value. The value at the end of life is a level yearly credit over the lifetime at discount_rate (with reinvest_automatic for each plant of the chain; a replacement without an invest_cost keeps it): it lowers the yearly cost of new capacity, existing capacity holds it over its service years, and a retirement gives the credits back. Constant or period: the value of the period the salvage happens in, after the last period the last value.",
        "[CUR/kW] Scrap value minus decommissioning cost, received at retirement or at the end of life.\n"
        "- It is **negative** when decommissioning costs more than the scrap is worth.\n"
        "- Constant or period."),
    ("connection", "other_operational_cost"): (
        "[CUR/MWh] Other operational variable cost for trasferring over the connection. Constant, period, time or period+time.",
        "[CUR/MWh] Variable cost of the flow over the connection.\n"
        "- `no_losses_no_variable_cost` **ignores** it.\n"
        "- Constant, period, time or period+time."),
    ("connection", "payback_time"): (
        "[years] Years over which invest_cost is annualized with discount_rate (the annuity factor): with discount_rate it sets the size of the yearly investment cost. With lifetime_method reinvest_choice or no_reinvestment the present value of the annuity (discounted at the model social_discount_rate) is spread evenly over lifetime_technical and paid for each year the capacity is in service: with discount_rate equal to social_discount_rate payback_time changes nothing (a whole number of years), below it a shorter payback_time costs more. With reinvest_automatic each plant (the first one and each replacement) is priced the same way, at the values of the period it comes online. No value: lifetime_technical. Must be above 0. Constant or period: the value of the period when the capacity comes online is used.",
        "[years] Years over which the investment cost is annualised with `discount_rate`.\n"
        "- **No value** means `lifetime_technical`.\n"
        "- The value must be **above 0**.\n"
        "- Constant or period."),
    ("connection", "reactance"): (
        "[p.u.] Per-unit reactance of the transmission line. Used for DC power flow when the connection is within a nodeGroup that has transfer_method set to dc_power_flow_with_angles. The susceptance used in the flow equation is base_MVA / reactance.",
        "[p.u.] Per-unit reactance of the line for DC power flow.\n"
        "- **Works only** in a group with `transfer_method` `dc_power_flow_with_angles`.\n"
        "- The susceptance in the flow equation is `base_MVA` **divided by** the reactance.\n"
        "- Constant."),
    ("connection", "retire_max_period"): (
        "[MW] Largest allowed retirement in each period. Counts only what is retired in that period; existing capacity and investments do not change it. Constant or period. inf means no limit in that period.",
        "[MW] Largest capacity retired in each period.\n"
        "- **Works only** with an `invest_method` that retires with period limits.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("connection", "retire_max_total"): (
        "[MW] Largest allowed total retirement over all solves. Investments and existing capacity do not change it. Constant.",
        "[MW] Largest total retirement over all solves.\n"
        "- **Works only** with an `invest_method` that retires with total limits.\n"
        "- Constant."),
    ("connection", "retire_min_period"): (
        "[MW] Smallest required retirement in each period. Counts only what is retired in that period; existing capacity and investments do not change it. Constant or period. 0 or -inf means no minimum in that period.",
        "[MW] Smallest capacity retired in each period.\n"
        "- **Works only** with an `invest_method` that retires with period limits.\n"
        "- 0 or `-inf` means **no minimum** in that period.\n"
        "- Constant or period."),
    ("connection", "retire_min_total"): (
        "[MW] Smallest required total retirement over all solves. Investments and existing capacity do not change it. Constant.",
        "[MW] Smallest total retirement over all solves.\n"
        "- **Works only** with an `invest_method` that retires with total limits.\n"
        "- Constant."),
    ("connection", "startup_cost"): (
        "[CUR/MW] Cost of starting up one MW of capacity. Constant or period.",
        "[CUR/MW] Cost of bringing one MW of capacity online.\n"
        "- **Works only** if the connection has online variables (`startup_method`).\n"
        "- Constant or period."),
    ("connection", "startup_method"): (
        "[choice] Gives the connection online capacity in both directions (linear: any share; integer: whole units, a MIP; linear_fix_in_uc and integer_fix_in_uc: the same, and in a separate realization solve the online capacity over the jump (the realized periods) is kept at what the stochastic solve chose). Flows and reserves are limited by the online capacity, and startup_cost is paid per MW brought online. No minimum load or minimum up/down time. Not allowed for dc_power_flow_with_angles lines.",
        "[choice] Whether the connection has online capacity, and of which kind.\n"
        "- `no_startup` (default): the connection has **no** online capacity.\n"
        "- `linear`: **any share** of the capacity can be online.\n"
        "- `integer`: only **whole units** are online, a MIP that is slower to solve.\n"
        "- `linear_fix_in_uc`: as `linear`, and a realization solve **keeps** the online capacity of the stochastic solve.\n"
        "- `integer_fix_in_uc`: as `integer`, and a realization solve **keeps** the online capacity of the stochastic solve.\n"
        "- The online capacity **limits** the flows and reserves in both directions, with no minimum load.\n"
        "- It is **not allowed** on the lines of a `dc_power_flow_with_angles` group."),
    ("connection", "transfer_method"): (
        "[choice] Choice of transfer method. Options: regular (default), no_losses_no_variable_cost, variable_cost_only, exclusive_mip, unidirectional. 'unidirectional' restricts flow to source → sink only (single non-negative variable); 'regular'/'exclusive_mip'/'variable_cost_only' are bidirectional two-variable variants (exclusive_mip: never both directions in one step, an integer variable per step); 'no_losses_no_variable_cost' is a single signed variable with no losses and no VOM.",
        "[choice] How the connection transfers energy between its nodes.\n"
        "- `regular` (default): the flow goes **both ways**, with losses and variable cost.\n"
        "- `exclusive_mip`: as `regular`, and the flow **never** goes both ways in one step (an integer per step).\n"
        "- `variable_cost_only`: works **as `regular`**, both ways with losses and variable cost.\n"
        "- `no_losses_no_variable_cost`: **one signed flow**, without losses or variable cost, the fastest to solve.\n"
        "- `unidirectional`: the flow goes **only** from the first node to the second."),
    ("connection", "virtual_unitsize"): (
        "[MW] Size of one unit. With it, existing is the number of units. Integer startups (startup_method integer or integer_fix_in_uc) commit whole units of this size. Investments and retirements are continuous; their limits are in MW. No value: the existing capacity, or 1000 MW without it.",
        "[MW] Size of one unit: with it, `existing` is the number of units.\n"
        "- `integer` start-ups commit **whole units** of this size.\n"
        "- Investments and retirements stay **continuous**, and their limits are in MW.\n"
        "- **No value** means the existing capacity, or 1000 MW without it.\n"
        "- Constant."),
    ("connection__node", "constraint_flow_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient) to represent the participation of the flow from the connection to a node in user-defined constraints. [flow x coefficient] will be on the left side of the equation.",
        "[unit of the constraint per MW] Coefficient of the connection's flow in user constraints.\n"
        "- **Both directions** count, for every `transfer_method`.\n"
        "- Coefficients at **both ends** of the connection add up.\n"
        "- Index: constraint name, value: coefficient."),
    ("connection__profile", "profile_method"): (
        "[choice] Choice of profile method (upper_limit, lower_limit, fixed). Negative values also possible.\n",
        "[choice] How the profile limits the flow of the connection.\n"
        "- `upper_limit`: it is **at most** the profile.\n"
        "- `lower_limit`: it is **at least** the profile.\n"
        "- `fixed`: it **equals** the profile.\n"
        "- `none` (default): the profile sets **no limit**, and only its fees apply.\n"
        "- The profile values may be **negative**."),
}
