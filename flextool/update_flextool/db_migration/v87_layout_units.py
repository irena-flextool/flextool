"""The data version 87 description layout of the unit classes (``unit``, ``unit__inputNode``, ``unit__outputNode``, ``unit__node__profile``): part of
:data:`.v87_layout.V87_DESCRIPTION_LAYOUT`, which says how the step applies it."""
from __future__ import annotations

#: ``{(class, name): (old text, laid-out text)}``; one line of source per line of the laid-out text.
LAYOUT: dict[tuple[str, str], tuple[str, str]] = {
    ("unit", "age_at_model_start"): (
        "[years] Age of the existing capacity at the start of the model. Its end of life is lifetime_technical minus the age from the model start, rounded to a period start by end_of_life_method; with lifetime_method reinvest_automatic the existing capacity reaches its end of life (its age less the replacements before the model start) and is then replaced. Only for a constant existing: with a per-period existing the age is not used (a warning). Give age_at_model_start or build_year, not both. No value: new at the model start. Constant, 0 or more.",
        "[years] Age of the existing capacity at the start of the model.\n"
        "- **No value** means the capacity is new at the model start.\n"
        "- **Works only** if `existing` is constant.\n"
        "- Give this **or** `build_year`, not both.\n"
        "- Constant, 0 or more."),
    ("unit", "availability"): (
        "[-] e.g. 0.9 means 90%. Fraction of capacity available for flows from/to the unit. For a unit with online variables, availability derates its capacity, not the units online: a unit online keeps its full capacity and min_load. Constant, period, time, period+time or stochastic time.",
        "[-] Share of the capacity available for the unit's flows, e.g. 0.9 for 90%.\n"
        "- It **derates the capacity**, not the units online: a unit online keeps its full capacity and `min_load`.\n"
        "- Constant, period, time, period+time or stochastic time."),
    ("unit", "build_year"): (
        "[year] Calendar year the existing capacity was built: its age at the model start is model.start_year minus build_year. Needs model.start_year and must not be after it. Not with age_at_model_start. Only for a constant existing: with a per-period existing it is not used (a warning). Constant.",
        "[year] Year the existing capacity was built, e.g. 2015.\n"
        "- **Needs** `model.start_year`, and must not be after it.\n"
        "- **Works only** if `existing` is constant.\n"
        "- Give this **or** `age_at_model_start`, not both.\n"
        "- Constant."),
    ("unit", "constraint_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the unit's capacity in service in each period on the left side of the user constraint (existing plus investments still in service minus retirements). Coefficient per MW. Capacity in construction is not included.",
        "[unit of the constraint per MW] Coefficient of the capacity in service in user constraints.\n"
        "- It **counts** existing plus invested minus retired capacity, not capacity in construction.\n"
        "- Index: constraint name, value: coefficient."),
    ("unit", "constraint_cumulative_pre_built_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity in service at the start of each period on the left side of the user constraint. This is existing capacity plus capacity that came online in earlier periods, minus earlier retirements. Capacity coming online in the period itself is in the invested term. Coefficient per MW.",
        "[unit of the constraint per MW] Coefficient of the capacity in service at the start of each period.\n"
        "- **Capacity coming online** in the period itself is in `constraint_invested_capacity_coeff`.\n"
        "- Index: constraint name, value: coefficient."),
    ("unit", "constraint_in_construction_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity in construction in each period on the left side of the user constraint. Capacity is in construction from the period of the investment decision until it comes online. It is zero without a construction lead time. Coefficient per MW.",
        "[unit of the constraint per MW] Coefficient of the capacity in construction in user constraints.\n"
        "- It is **zero** without a `construction_lead_time`.\n"
        "- Index: constraint name, value: coefficient."),
    ("unit", "constraint_invested_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity that comes online in each period on the left side of the user constraint. Without a construction lead time, this is the capacity invested in that period. Coefficient per MW.",
        "[unit of the constraint per MW] Coefficient of the capacity coming online in user constraints.\n"
        "- Index: constraint name, value: coefficient."),
    ("unit", "constraint_online_coeff"): (
        "[unit of the constraint per unit online] A map of coefficients (Index: constraint name, value: coefficient). Puts the number of units online in each time step on the left side of the user constraint. One unit is virtual_unitsize; without it, the largest existing capacity, else 1000 MW (set virtual_unitsize when the capacity is invested). Needs online variables (a startup_method other than no_startup, or a minimum_time_method); a coefficient without them is an error. With startup_method linear or linear_fix_in_uc the number is continuous. For MW online, use the unit size (MW per unit) as the coefficient.",
        "[unit of the constraint per unit online] Coefficient of the number of units online in user constraints.\n"
        "- **Needs** online variables (`startup_method` or `minimum_time_method`).\n"
        "- One unit is **`virtual_unitsize`**: use the unit size as the coefficient for MW online.\n"
        "- Index: constraint name, value: coefficient."),
    ("unit", "constraint_retired_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity retired in each period on the left side of the user constraint. Coefficient per MW.",
        "[unit of the constraint per MW] Coefficient of the capacity retired in user constraints.\n"
        "- Index: constraint name, value: coefficient."),
    ("unit", "construction_lead_time"): (
        "[years] Time from the investment decision until the capacity starts to operate. The start is rounded to the start of a period (see construction_lead_time_method). Investments whose rounded start is after the end of the solve or the model horizon are not offered, with a warning. Constant or period. Default 0.",
        "[years] Time from the investment decision until the capacity starts to operate.\n"
        "- `construction_lead_time_method` **rounds** the start to a period start.\n"
        "- Constant or period."),
    ("unit", "construction_lead_time_method"): (
        "[choice] How the start of operation (decision year plus construction_lead_time) is rounded to the start of a period. immediate: no lead time, the capacity operates from the decision period. closest_seam: the nearest period start; a tie goes to the later one. previous_seam: the period start before. next_seam: the period start after. Without a value: immediate when there is no lead time, else closest_seam.",
        "[choice] How the start of operation is rounded to the start of a period.\n"
        "- `closest_seam`: rounds to the **nearest** period start, and a tie goes to the later one.\n"
        "- `previous_seam`: rounds to the period start **before**.\n"
        "- `next_seam`: rounds to the period start **after**.\n"
        "- `immediate`: the capacity operates **from the decision period**, without a lead time.\n"
        "- **No value** means `immediate` without a `construction_lead_time`, else `closest_seam`."),
    ("unit", "conversion_method"): (
        "[choice] How the unit converts inputs to outputs. constant_efficiency (default): output = efficiency × input. min_load_efficiency: the fuel use is a straight line from min_load (efficiency_at_min_load) to full load (efficiency); needs online variables. piecewise_linear: the fuel use follows the part-load curve piecewise_linear_efficiency; efficiency is not used. none: for a unit without inputs or without outputs (a unit with both converts as with constant_efficiency).",
        "[choice] How the unit converts its inputs to its outputs.\n"
        "- `constant_efficiency` (default): the output is **`efficiency` times** the input.\n"
        "- `min_load_efficiency`: the fuel use is a **straight line** from `min_load` to full load, with online variables.\n"
        "- `piecewise_linear`: the fuel use follows the **part-load curve** `piecewise_linear_efficiency`.\n"
        "- `none`: for a unit **without inputs** or without outputs."),
    ("unit", "cumulative_max_capacity"): (
        "[MW] Maximum cumulative capacity (considers existing, invested and retired capacity). Constant or period. inf means no limit in that period.",
        "[MW] Largest capacity in service (existing, invested and retired) in each period.\n"
        "- **Works only** with `invest_method` `cumulative_limits`.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("unit", "cumulative_min_capacity"): (
        "[MW] Minimum cumulative capacity (considers existing, invested and retired capacity). Constant or period. 0 or -inf means no minimum in that period.",
        "[MW] Smallest capacity in service (existing, invested and retired) in each period.\n"
        "- **Works only** with `invest_method` `cumulative_limits`.\n"
        "- 0 or `-inf` means **no minimum** in that period.\n"
        "- Constant or period."),
    ("unit", "delay"): (
        "[hours] A time delay between the input nodes and the output nodes. Either a constant indicating the time difference in hours or a map of time differences (index: time difference in hours, value: weight). Each weight indicates its share of the original flow and the weights should sum to 1. Requires that the time resolutions in the model are always integer multiples of these time differences.",
        "[hours] Time delay from the input nodes to the output nodes.\n"
        "- A map **spreads** the flow over several delays, and its weights should sum to 1.\n"
        "- The time steps must be **whole multiples** of the delays.\n"
        "- Index: delay in hours, value: weight (or one constant)."),
    ("unit", "discount_rate"): (
        "[-] e.g. 0.05 means 5% per year. Discount rate for investments (WACC). Reflects the financing cost and risk premium for this technology. In the same terms as the cost inputs: a real rate for inputs in real prices, a nominal rate for nominal inputs. Not the model's social_discount_rate, which weighs costs over time. Used to annualize investment costs over the payback time, sized so that the yearly payments are worth invest_cost at this rate when the capacity starts to operate: annuity = invest_cost x r / (1 - (1 + r)^-payback_time) x (1 + r)^(discount_offset_investment - 1). 0 gives the straight-line annuity invest_cost / payback_time. No value means 0.05. Must be 0 or above. Constant or period.",
        "[-] Interest rate (WACC) for annualising the investment costs, e.g. 0.05 for 5% per year.\n"
        "- Use a **real** rate for inputs in real prices, a **nominal** rate for nominal inputs.\n"
        "- It is **not** the model's `social_discount_rate`, which weighs costs over time.\n"
        "- Constant or period."),
    ("unit", "efficiency"): (
        "[-] Efficiency of the unit at full load: outputs / inputs, each flow weighted by its conversion_flow_coeff (default 1, giving plain sum of outputs / sum of inputs). May be above 1: a heat pump with COP 3 has 3; a unit whose output is measured in another unit of measure (e.g. m³ of water per MWh of electricity) uses that ratio. A min_load_efficiency unit can have different efficiency below full load (see efficiency_at_min_load). No effect on a unit without inputs or without outputs. Constant, period, time, period+time or stochastic time. Not used by a piecewise_linear unit: the point at load 1 of its piecewise_linear_efficiency is its full-load efficiency.",
        "[-] Output divided by input at full load, e.g. 0.4, or 3 for a heat pump.\n"
        "- Each flow is **weighted** by its `conversion_flow_coeff`.\n"
        "- `min_load_efficiency` units also use **`efficiency_at_min_load`**, and `piecewise_linear` units ignore it.\n"
        "- Constant, period, time, period+time or stochastic time."),
    ("unit", "efficiency_at_min_load"): (
        "[-] Output / input at minimum load, like efficiency (e.g. 0.4; may be above 1). Efficiency of a min_load_efficiency unit at its minimum load. Fuel use is a straight line from minimum load (this efficiency) to full load (efficiency). Has no effect when min_load is 0: the efficiency at zero output is not defined. No value: efficiency applies at minimum load too. Constant, period, time or period+time. Used by min_load_efficiency units only.",
        "[-] Output divided by input at minimum load, e.g. 0.3.\n"
        "- **Works only** with `conversion_method` `min_load_efficiency` and a `min_load` above 0.\n"
        "- **No value** means `efficiency` applies at minimum load too.\n"
        "- Constant, period, time or period+time."),
    ("unit", "end_of_life_method"): (
        "[choice] How the end of life of capacity (start of operation plus lifetime_technical; existing capacity: lifetime_technical minus its age, from the model start) is rounded to a period start. closest_seam (default): the nearer start, a tie goes to the later one. next_seam: the start at or after it (operates to the end of the period its life ends in; the rounding of FlexTool 4.5 and earlier). previous_seam: the start at or before it (gone for that whole period; for capacity-adequacy studies, which must not count capacity past its life). The yearly investment cost is paid for each year in service. An end of life after the model horizon keeps the capacity to the end. Used with every lifetime_method (with reinvest_automatic it sets when each plant is replaced).",
        "[choice] How the end of life of the capacity is rounded to the start of a period.\n"
        "- `closest_seam` (default): rounds to the **nearest** period start, and a tie goes to the later one.\n"
        "- `next_seam`: rounds to the period start **at or after** it, so the capacity serves to its end.\n"
        "- `previous_seam`: rounds to the period start **at or before** it, e.g. for capacity-adequacy studies."),
    ("unit", "existing"): (
        "[MW or count] Existing capacity or number of units. If virtual_unitsize is given, then existing is the number of units (capacity = existing × virtual_unitsize). Otherwise existing is the existing capacity of a single unit (typically in MW). Constant or period. A constant is the existing capacity at the model start: it ends at the end of its life (lifetime_technical minus its age, from age_at_model_start or build_year, rounded by end_of_life_method; with lifetime_method reinvest_automatic it is then replaced). A period map is the existing capacity of each period, a schedule: lifetime and age never end it, it is never replaced and has no salvage value, and it must give every period of each solve.",
        "[MW or count] Existing capacity of the unit, or the number of units with `virtual_unitsize`.\n"
        "- A **constant** ages and ends at the end of life, set by `lifetime_technical`.\n"
        "- A **period map** is a schedule: it never reaches an end of life and is never replaced.\n"
        "- Constant or period."),
    ("unit", "fixed_cost"): (
        "[CUR/kW/a] Annual fixed cost. New capacity pays it only while it operates. Constant or period.",
        "[CUR/kW/a] Annual fixed cost of the capacity.\n"
        "- New capacity **pays it only** while it operates.\n"
        "- Constant or period."),
    ("unit", "invest_cost"): (
        "[CUR/kW] Overnight investment cost of new capacity. It is annualized over payback_time with discount_rate; with lifetime_method reinvest_choice or no_reinvestment that annuity is spread evenly over lifetime_technical and paid for each year the capacity is in service (with reinvest_automatic: each replacement at the invest_cost of the period it comes online, for its years in service). Construction time costs with their interest must be included here. Constant or period: the value of the period when the capacity is built (comes online) is used.",
        "[CUR/kW] Overnight investment cost of new capacity.\n"
        "- **Include** the construction-time costs and their interest.\n"
        "- It is **annualised** over `payback_time` with `discount_rate`.\n"
        "- Constant or period, and the value of the period when the capacity comes online is used."),
    ("unit", "invest_max_period"): (
        "[MW] Largest allowed capacity coming online in each period. Existing capacity and retirements do not change it. With a construction lead time, the investment is decided earlier. Constant or period. inf means no limit in that period.",
        "[MW] Largest new capacity coming online in each period.\n"
        "- **Works only** with an `invest_method` that has period limits.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("unit", "invest_max_total"): (
        "[MW] Largest allowed total investment over all solves. Every investment decision counts, also reinvestments and investments that are no longer in service. Retirements and existing capacity do not reduce it. To limit the capacity in service, use cumulative_max_capacity. Constant.",
        "[MW] Largest total investment over all solves.\n"
        "- **Every decision counts**, also reinvestments and capacity no longer in service.\n"
        "- **Works only** with an `invest_method` that has total limits.\n"
        "- To limit the **capacity in service**, use `cumulative_max_capacity`.\n"
        "- Constant."),
    ("unit", "invest_method"): (
        "[choice] Choice of investment method: not_allowed, invest and retire indicate availability of investment and retirement. no_limit removes all limits even if there are limiting values set. period uses values set in invest/retire_max/min_period. total uses values set in invest/retire_max/min_total.",
        "[choice] Whether the unit may invest and retire, and with which limits.\n"
        "- `not_allowed` (default): the unit **cannot** invest or retire.\n"
        "- `invest_...`, `retire_...`, `invest_retire_...`: the unit may **invest**, **retire** or both.\n"
        "- `..._period`, `..._total`, `..._period_total`: the **limits** apply per period, in total or both.\n"
        "- `..._no_limit`: the unit invests or retires **without limits**.\n"
        "- `cumulative_limits`: `cumulative_min_capacity` and `cumulative_max_capacity` **bound** the capacity in service."),
    ("unit", "invest_min_period"): (
        "[MW] Smallest required capacity coming online in each period. Existing capacity and retirements do not change it. With a construction lead time, the investment is decided earlier. Constant or period. 0 or -inf means no minimum in that period.",
        "[MW] Smallest new capacity coming online in each period.\n"
        "- **Works only** with an `invest_method` that has period limits.\n"
        "- 0 or `-inf` means **no minimum** in that period.\n"
        "- Constant or period."),
    ("unit", "invest_min_total"): (
        "[MW] Smallest required total investment over all solves. Every investment decision counts, also reinvestments and investments that are no longer in service. Retirements and existing capacity do not reduce it. To limit the capacity in service, use cumulative_max_capacity. Constant.",
        "[MW] Smallest total investment over all solves.\n"
        "- **Every decision counts**, also reinvestments and capacity no longer in service.\n"
        "- **Works only** with an `invest_method` that has total limits.\n"
        "- Constant."),
    ("unit", "life_extension_cost"): (
        "[CUR/kW] One-off cost of keeping capacity in service for life_extension_years beyond the end of its lifetime_technical, paid when the extension starts: at the end of life (rounded by end_of_life_method). The model decides how much of the capacity still in service at its end of life to extend, at most all of it; no invest_method is needed, but the period the extension starts in must be an invest_period of the solve. The extension is priced as a plant of its own: life_extension_cost plus the net_salvage_value the capacity would have received at its end of life (given up: it stays in the plant), financed at discount_rate over life_extension_years, less the net_salvage_value received at the extended end of life, paid as a level yearly cost for each year in service, with the fixed_cost of each year. With lifetime_method reinvest_choice it competes with new capacity; with no_reinvestment it is the only way to keep the capacity after its end of life. Not with reinvest_automatic, whose capacity is replaced at its end of life (an input error). An extension is never extended again. Extended capacity can be retired when invest_method allows retirement, and counts as capacity, not as investment, in the investment limits. Give both life_extension_cost and life_extension_years, or neither. Constant or period: the value of the period the extension starts in is used.",
        "[CUR/kW] One-off cost of keeping capacity in service beyond its `lifetime_technical`.\n"
        "- Give it **together with** `life_extension_years`.\n"
        "- The model **decides** how much capacity to extend.\n"
        "- The period the extension starts in must be an **invest period** of the solve.\n"
        "- It does **not work** with `lifetime_method` `reinvest_automatic`.\n"
        "- Constant or period."),
    ("unit", "life_extension_years"): (
        "[years] How long capacity can be kept in service beyond the end of its lifetime_technical for life_extension_cost (see there): the extended end of life is the end of life plus life_extension_years, rounded by end_of_life_method; the extension is financed over these years at discount_rate. Give both life_extension_cost and life_extension_years, or neither. Must be above 0. Constant or period: the value of the period the extension starts in is used.",
        "[years] How long capacity can stay in service beyond its `lifetime_technical`.\n"
        "- Give it **together with** `life_extension_cost`.\n"
        "- The value must be **above 0**.\n"
        "- Constant or period."),
    ("unit", "lifetime_method"): (
        "[choice] What happens when capacity reaches the end of its lifetime_technical. reinvest_automatic: the plant is replaced, without a model choice, by a plant at the invest_cost, discount_rate, payback_time, lifetime_technical and net_salvage_value of the period the replacement comes online, and so on to the end of the model horizon (a constant existing too, free without an invest_cost); each plant pays its own level yearly cost for its years in service, and retiring the capacity avoids the replacements still to come. reinvest_choice (default): the capacity retires at the end of its lifetime_technical and the model decides how much new capacity to build. no_reinvestment: the capacity retires at the end of its lifetime_technical; investment is possible only during the first technical lifetime from the model start, and the capacity is not rebuilt. The investment cost of a plant is paid as a level yearly cost of its lifetime_technical (the annuity over payback_time spread over it, its net_salvage_value netted in) for each year it is in service. Without lifetime_technical the capacity never reaches an end of life, whatever the method. A per-period existing is a schedule that no method ends or replaces: the method applies to the rest.",
        "[choice] What happens when capacity reaches the end of its `lifetime_technical`.\n"
        "- `reinvest_choice` (default): the capacity **retires**, and the model decides how much new capacity to build.\n"
        "- `reinvest_automatic`: the capacity is **replaced** automatically, to the end of the model horizon.\n"
        "- `no_reinvestment`: the capacity retires, and investment is possible only in the **first lifetime**."),
    ("unit", "lifetime_technical"): (
        "[years] Technical lifetime: how long the capacity operates. It starts when the capacity starts to operate: with a construction lead time, after the construction. Its end is rounded to a period start by end_of_life_method; for a constant existing it counts from the model start minus age_at_model_start (or model.start_year - build_year). A per-period existing is a schedule that it never ends. What happens at its end depends on lifetime_method: reinvest_automatic replaces the capacity (to the end of the model horizon), reinvest_choice retires it, no_reinvestment retires it and allows investment only during the first technical lifetime from the model start. Without payback_time, invest_cost is annualized over it. Required when the unit invests or retires with a cost (invest_cost, net_salvage_value) and has no payback_time. Without it the capacity never reaches an end of life, whatever lifetime_method. Constant or period: the value of the period when the capacity comes online is used, for existing capacity that of the first period.",
        "[years] How long the capacity operates.\n"
        "- `lifetime_method` says what happens **at the end** of it.\n"
        "- **No value** means the capacity never reaches an end of life.\n"
        "- Without `payback_time`, the investment cost is **annualised** over it.\n"
        "- Constant or period."),
    ("unit", "min_downtime"): (
        "[hours] Minimum time the unit stays offline after a stop. Needs minimum_time_method. The look-back stops at a gap in the timeline and at the first step of a solve. Constant.",
        "[hours] Minimum time the unit stays offline after a stop.\n"
        "- **Works only** with `minimum_time_method` `min_downtime` or `both`.\n"
        "- Constant."),
    ("unit", "min_load"): (
        "[-] 0-1, share of the online capacity. Minimum load of the unit as a share of its online capacity. Applies only if the unit has online variables. No value means 0. Constant, period, time, period+time or stochastic time. For a piecewise_linear unit, min_load is separate from the first point of its curve.",
        "[-] Minimum load as a share of the online capacity, e.g. 0.4.\n"
        "- **Works only** if the unit has online variables (`startup_method` or `minimum_time_method`).\n"
        "- **No value** means 0.\n"
        "- Constant, period, time, period+time or stochastic time."),
    ("unit", "min_uptime"): (
        "[hours] Minimum time the unit stays online after a start. Needs minimum_time_method. The look-back stops at a gap in the timeline and at the first step of a solve. Constant.",
        "[hours] Minimum time the unit stays online after a start.\n"
        "- **Works only** with `minimum_time_method` `min_uptime` or `both`.\n"
        "- Constant."),
    ("unit", "minimum_time_method"): (
        "[choice] Choice between minimum up- and downtimes (none, min_downtime, min_uptime, both). Setting this to anything other than 'none' will activate online variables (at least linear) for the unit. Default: none (no minimum time constraints).",
        "[choice] Which minimum up and down times the unit has.\n"
        "- `none` (default): the unit has **no** minimum times.\n"
        "- `min_uptime`: the unit stays online at least **`min_uptime`**.\n"
        "- `min_downtime`: the unit stays offline at least **`min_downtime`**.\n"
        "- `both`: the unit has **both** minimum times.\n"
        "- Any value other than `none` gives the unit **online variables**, at least linear."),
    ("unit", "net_salvage_value"): (
        "[CUR/kW] Net salvage value: scrap value minus decommissioning cost, negative when decommissioning costs more than the scrap is worth. A retirement of existing capacity receives it in full at the start of the retirement period (the investment in existing capacity is sunk); a per-period existing is a schedule without a salvage value. The value at the end of life is a level yearly credit over the lifetime at discount_rate (with reinvest_automatic for each plant of the chain; a replacement without an invest_cost keeps it): it lowers the yearly cost of new capacity, existing capacity holds it over its service years, and a retirement gives the credits back. Constant or period: the value of the period the salvage happens in, after the last period the last value.",
        "[CUR/kW] Scrap value minus decommissioning cost, received at retirement or at the end of life.\n"
        "- It is **negative** when decommissioning costs more than the scrap is worth.\n"
        "- Constant or period."),
    ("unit", "payback_time"): (
        "[years] Years over which invest_cost is annualized with discount_rate (the annuity factor): with discount_rate it sets the size of the yearly investment cost. With lifetime_method reinvest_choice or no_reinvestment the present value of the annuity (discounted at the model social_discount_rate) is spread evenly over lifetime_technical and paid for each year the capacity is in service: with discount_rate equal to social_discount_rate payback_time changes nothing (a whole number of years), below it a shorter payback_time costs more. With reinvest_automatic each plant (the first one and each replacement) is priced the same way, at the values of the period it comes online. No value: lifetime_technical. Must be above 0. Constant or period: the value of the period when the capacity comes online is used.",
        "[years] Years over which the investment cost is annualised with `discount_rate`.\n"
        "- **No value** means `lifetime_technical`.\n"
        "- The value must be **above 0**.\n"
        "- Constant or period."),
    ("unit", "piecewise_linear_efficiency"): (
        "[-] Part-load efficiency curve of a piecewise_linear unit: a map from load share (0–1 of the unit's online capacity; of its built capacity when it has no online variables) to the efficiency at that load (output / input, each flow weighted by its conversion_flow_coeff, like efficiency; may be above 1). The last point must be at load 1 (full load). Fuel use is linear between the points. The extra input per extra output (the incremental heat rate) must not fall from one segment to the next: such a curve is an error, and the message gives the nearest curve that is accepted. When the efficiency rises from the first point to the second (the usual thermal curve), the unit burns fuel at zero output and needs online variables: a unit without startup_method gets linear start-ups (an info line says so). Below the first point the first segment is extended down to min_load; when the efficiency falls from the first point to the second (e.g. an electrolyser), the first point's efficiency applies below it instead. min_load is set separately and does not move the curve. A piecewise_linear unit does not use efficiency or efficiency_at_min_load, and its efficiency must not vary in time. One curve (map: load share → efficiency) or a curve per period (map: period → load share → efficiency).",
        "[-] Part-load efficiency curve of a `piecewise_linear` unit.\n"
        "- The **last point** must be at load share 1.\n"
        "- The extra input per extra output must **not fall** from one segment to the next.\n"
        "- A curve **rising** from its first point needs online variables: without them the unit gets linear start-ups.\n"
        "- Index: load share, value: efficiency, or a curve per period (period -> load share -> efficiency)."),
    ("unit", "retire_max_period"): (
        "[MW] Largest allowed retirement in each period. Counts only what is retired in that period; existing capacity and investments do not change it. Constant or period. inf means no limit in that period.",
        "[MW] Largest capacity retired in each period.\n"
        "- **Works only** with an `invest_method` that retires with period limits.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("unit", "retire_max_total"): (
        "[MW] Largest allowed total retirement over all solves. Investments and existing capacity do not change it. Constant.",
        "[MW] Largest total retirement over all solves.\n"
        "- **Works only** with an `invest_method` that retires with total limits.\n"
        "- Constant."),
    ("unit", "retire_min_period"): (
        "[MW] Smallest required retirement in each period. Counts only what is retired in that period; existing capacity and investments do not change it. Constant or period. 0 or -inf means no minimum in that period.",
        "[MW] Smallest capacity retired in each period.\n"
        "- **Works only** with an `invest_method` that retires with period limits.\n"
        "- 0 or `-inf` means **no minimum** in that period.\n"
        "- Constant or period."),
    ("unit", "retire_min_total"): (
        "[MW] Smallest required total retirement over all solves. Investments and existing capacity do not change it. Constant.",
        "[MW] Smallest total retirement over all solves.\n"
        "- **Works only** with an `invest_method` that retires with total limits.\n"
        "- Constant."),
    ("unit", "startup_cost"): (
        "[CUR/MW] Cost of starting up one MW of capacity. Constant or period.",
        "[CUR/MW] Cost of starting up one MW of capacity.\n"
        "- **Works only** if the unit has online variables (`startup_method` or `minimum_time_method`).\n"
        "- Constant or period."),
    ("unit", "startup_method"): (
        "[choice] Whether the unit has online variables. linear: any share of the capacity can be online. integer: whole units only (a MIP, slower to solve); several units of one entity are counted as whole units. linear_fix_in_uc and integer_fix_in_uc: the same, and in a separate realization solve (a rolling separate_dispatch solve, or a single solve with a realized: yes branch) the units online over the jump (the realized periods) are kept at what the stochastic (unit commitment) solve chose; without _fix_in_uc the realization decides them again with the realized data. Elsewhere, including a rolling within_solve solve, a member and its _fix_in_uc variant are the same. Online status links to the previous time step; that link stops at a gap in the timeline.",
        "[choice] Whether the unit has online variables, and of which kind.\n"
        "- `no_startup` (default): the unit has **no** online variables.\n"
        "- `linear`: **any share** of the capacity can be online.\n"
        "- `integer`: only **whole units** are online, a MIP that is slower to solve.\n"
        "- `linear_fix_in_uc`: as `linear`, and a realization solve **keeps** the units online that the stochastic solve chose.\n"
        "- `integer_fix_in_uc`: as `integer`, and a realization solve **keeps** the units online that the stochastic solve chose."),
    ("unit", "virtual_unitsize"): (
        "[MW] Size of one unit. With it, existing is the number of units. Integer startups (startup_method integer or integer_fix_in_uc) commit whole units of this size. Investments and retirements are continuous; their limits are in MW. No value: the existing capacity, or 1000 MW without it.",
        "[MW] Size of one unit: with it, `existing` is the number of units.\n"
        "- `integer` start-ups commit **whole units** of this size.\n"
        "- Investments and retirements stay **continuous**, and their limits are in MW.\n"
        "- **No value** means the existing capacity, or 1000 MW without it.\n"
        "- Constant."),
    ("unit__inputNode", "constraint_flow_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient) to represent the participation of the flow between unit and node in user-defined constraints. [flow x coefficient] will be on the left side of the equation.",
        "[unit of the constraint per MW] Coefficient of the flow between the unit and the node in user constraints.\n"
        "- Index: constraint name, value: coefficient."),
    ("unit__inputNode", "conversion_flow_coeff"): (
        "[-] default 1. Fuel-equivalent energy per unit of this flow. It enters the unit's conversion equation, not the node balance. Applies to simple units too. 0 takes the flow out of the capacity, ramp and minimum load limits.",
        "[-] Weight of this input flow in the unit's conversion, e.g. 2 for a fuel with twice the energy per flow unit.\n"
        "- It enters the **conversion equation**, not the node balance.\n"
        "- 0 takes the flow **out of** the capacity, ramp and minimum load limits.\n"
        "- Constant."),
    ("unit__inputNode", "inertia_constant"): (
        "[MWs/MW] Inertia constant for a synchronously connected unit to this node. Constant.",
        "[MWs/MW] Inertia constant of the unit at this node.\n"
        "- It counts in the **inertia limit** of the node's groups with `has_inertia`.\n"
        "- Constant."),
    ("unit__inputNode", "input_share_max"): (
        "[-] default 1. Largest share of the unit's full-load input energy (flow x conversion_flow_coeff) that this input may supply, relative to the unit's capacity (existing + invested - retired) times availability. 1 = this input alone can run the unit at full output (no effective limit); e.g. two inputs with 0.6 each can each supply at most 60% of the full-load input, so full output needs both. A lower-energy input is handled by its conversion_flow_coeff, not here. For a unit without outputs: fraction of the unit's capacity available to this input. Not applied to inputs with conversion_flow_coeff = 0.",
        "[-] Largest share of the unit's full-load input energy that this input may supply, e.g. 0.6.\n"
        "- 1 lets this input **alone** run the unit at full output.\n"
        "- Input energy is the flow times **`conversion_flow_coeff`**.\n"
        "- For a unit **without outputs**, it is the share of the capacity available to this input.\n"
        "- Constant."),
    ("unit__inputNode", "input_share_min"): (
        "[-] default 0. While the unit is running, the smallest share of the unit's current input energy (flow x conversion_flow_coeff) that this input must supply. 0 = no minimum. The shares of a unit's inputs may not sum above 1, and a share may not exceed the input's input_share_max. Setting it on every input with shares summing to 1 fixes the blend. Not applied to inputs with conversion_flow_coeff = 0.",
        "[-] Smallest share of the unit's current input energy that this input must supply, e.g. 0.2.\n"
        "- The shares of a unit's inputs must **not sum above 1**, and 1 fixes the blend.\n"
        "- It must not be above the input's **`input_share_max`**.\n"
        "- Constant."),
    ("unit__inputNode", "is_non_synchronous"): (
        "[yes/no] Chooses whether the unit is synchronously connected to this node.",
        "[yes/no] Has no effect on an input.\n"
        "- Set it on the unit's output (`unit__outputNode`) to count the flow as **non-synchronous**."),
    ("unit__inputNode", "other_operational_cost"): (
        "[CUR/MWh] Other operational variable cost for energy flows. Constant, period, time, period+time or stochastic time.",
        "[CUR/MWh] Variable cost of the flow between the unit and the node.\n"
        "- Constant, period, time, period+time or stochastic time."),
    ("unit__inputNode", "ramp_cost"): (
        "[CUR/MW] Cost per MW of change in the step-average flow, up or down, between a time step and the step before it. Charged per change, independent of step length. Needs ramp_method ramp_cost or both. Constant. On a constant_efficiency unit with one input and one output, an input-side ramp cost prices the change of the unit's output flow.",
        "[CUR/MW] Cost of each MW of change in the flow from the previous time step, up or down.\n"
        "- **Works only** with `ramp_method` `ramp_cost` or `both`.\n"
        "- It is charged **per change**, whatever the step length.\n"
        "- Constant."),
    ("unit__inputNode", "ramp_method"): (
        "[choice] Choice of ramp method. ramp_limit limits the ramp speed. ramp_cost charges every change in the flow between consecutive time steps. both adds the limit as well.",
        "[choice] How changes of the flow between time steps are limited or priced.\n"
        "- `none` (default): the flow changes **freely**.\n"
        "- `ramp_limit`: `ramp_speed_up` and `ramp_speed_down` **limit** the change.\n"
        "- `ramp_cost`: each change **costs** `ramp_cost`.\n"
        "- `both`: the change is **limited and priced**."),
    ("unit__inputNode", "ramp_speed_down"): (
        "[share of capacity per minute] Largest decrease of the flow between two time steps. No limit across a gap in the timeline. Constant.",
        "[share of capacity per minute] Largest decrease of the flow between two time steps, e.g. 0.01.\n"
        "- **Works only** with `ramp_method` `ramp_limit` or `both`.\n"
        "- There is **no limit** across a gap in the timeline.\n"
        "- Constant."),
    ("unit__inputNode", "ramp_speed_up"): (
        "[share of capacity per minute] Largest increase of the flow between two time steps. No limit across a gap in the timeline. Constant.",
        "[share of capacity per minute] Largest increase of the flow between two time steps, e.g. 0.01.\n"
        "- **Works only** with `ramp_method` `ramp_limit` or `both`.\n"
        "- There is **no limit** across a gap in the timeline.\n"
        "- Constant."),
    ("unit__inputNode", "startup_energy"): (
        "[MWh per MW started] Energy taken from this input node per MW of capacity started up (start-ups x unit size). Used with startup_input_method startup_and_input or startup_only. Constant or period.",
        "[MWh per MW started] Energy taken from this input node per MW of capacity started up.\n"
        "- **Works only** with `startup_input_method` `startup_and_input` or `startup_only`.\n"
        "- Constant or period."),
    ("unit__inputNode", "startup_input_method"): (
        "[choice] What the input arc supplies. just_input (default): the normal input flow. startup_and_input: the normal input flow, and each start-up of the unit also takes startup_energy x MW started from this node. startup_only: only the start-up energy; the arc has no flow and takes no part in the conversion, the capacity, input shares or ramps. The start-up input can be fuel (oil to start a coal unit), heat (from the tank of a CSP plant) or electricity. Needs online variables (a startup_method other than no_startup, or a minimum_time_method). The start-up input is priced as the node's commodity, counts in CO2 prices and caps and is dropped with the start-ups by reduce_unit_detail_method online. It is not part of constraint_flow_coeff, flow groups or the capacity margin.",
        "[choice] What the input supplies: the normal input, the start-up energy or both.\n"
        "- `just_input` (default): the input supplies the **normal input flow**.\n"
        "- `startup_and_input`: the input supplies the normal flow, and **each start-up** takes `startup_energy` too.\n"
        "- `startup_only`: the input supplies **only** the start-up energy, and it has no flow of its own.\n"
        "- A start-up input **needs** online variables (`startup_method` or `minimum_time_method`)."),
    ("unit__node__profile", "profile_method"): (
        "[choice] Choice of profile method (upper_limit, lower_limit, fixed). Negative values also possible.\n",
        "[choice] How the profile limits the flow between the unit and the node.\n"
        "- `upper_limit` (default): it is **at most** the profile.\n"
        "- `lower_limit`: it is **at least** the profile.\n"
        "- `fixed`: it **equals** the profile.\n"
        "- `none`: the profile sets **no limit**, and only its fees apply.\n"
        "- The profile values may be **negative**."),
    ("unit__outputNode", "capacity_max_coeff"): (
        "[-] default 1. Fraction of the unit's capacity (existing + invested - retired) available to this edge's upper cap (maxToSink / maxFromSource / ramp). 0 is a zero cap; to remove the edge from the capacity constraints altogether use conversion_flow_coeff = 0. For extraction CHP set to 1.0 on each output so each can reach full capacity when the other drops.",
        "[-] Share of the unit's capacity that this output may use, e.g. 0.8.\n"
        "- 0 is a **zero cap**: use `conversion_flow_coeff` 0 to take the output out of the capacity limits.\n"
        "- For **extraction CHP**, 1 on each output lets each reach full capacity when the other drops.\n"
        "- Constant."),
    ("unit__outputNode", "capacity_min_coeff"): (
        "[-] default 0. Optional extra floor on this output of a unit with several outputs: while the unit is online, this output must be at least capacity_min_coeff x min_load x the online capacity. The unit's minimum load (min_load) applies once, to the sum of its outputs, and is not scaled by this coefficient. 0 = no separate floor on this output. Range 0..1.",
        "[-] Extra floor on this output of a unit with several outputs, as a share of its minimum load, e.g. 0.5.\n"
        "- While the unit is online, the output is at least **this times `min_load`** times the online capacity.\n"
        "- **No effect** on a unit with one output.\n"
        "- Constant."),
    ("unit__outputNode", "constraint_flow_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient) to represent the participation of the flow between unit and node in user-defined constraints. [flow x coefficient] will be on the left side of the equation.",
        "[unit of the constraint per MW] Coefficient of the flow between the unit and the node in user constraints.\n"
        "- Index: constraint name, value: coefficient."),
    ("unit__outputNode", "conversion_flow_coeff"): (
        "[-] default 1. Fuel-equivalent energy per unit of this flow. It enters the unit's conversion equation, not the node balance. Applies to simple units too. 0 takes the flow out of the capacity, ramp and minimum load limits.",
        "[-] Weight of this output flow in the unit's conversion, e.g. 1.2 for an output that takes more fuel per MWh.\n"
        "- It enters the **conversion equation**, not the node balance.\n"
        "- 0 takes the flow **out of** the capacity, ramp and minimum load limits.\n"
        "- Constant."),
    ("unit__outputNode", "inertia_constant"): (
        "[MWs/MW] Inertia constant for a synchronously connected unit to this node. Constant.",
        "[MWs/MW] Inertia constant of the unit at this node.\n"
        "- It counts in the **inertia limit** of the node's groups with `has_inertia`.\n"
        "- Constant."),
    ("unit__outputNode", "is_non_synchronous"): (
        "[yes/no] Chooses whether the unit is synchronously connected to this node.",
        "[yes/no] Whether the unit's flow at this node counts as non-synchronous generation.\n"
        "- It counts in the **non-synchronous limit** of the node's groups."),
    ("unit__outputNode", "other_operational_cost"): (
        "[CUR/MWh] Other operational variable cost for energy flows. Constant, period, time, period+time or stochastic time.",
        "[CUR/MWh] Variable cost of the flow between the unit and the node.\n"
        "- Constant, period, time, period+time or stochastic time."),
    ("unit__outputNode", "ramp_cost"): (
        "[CUR/MW] Cost per MW of change in the step-average flow, up or down, between a time step and the step before it. Charged per change, independent of step length. Needs ramp_method ramp_cost or both. Constant. On a constant_efficiency unit with one input and one output, an input-side ramp cost prices the change of the unit's output flow.",
        "[CUR/MW] Cost of each MW of change in the flow from the previous time step, up or down.\n"
        "- **Works only** with `ramp_method` `ramp_cost` or `both`.\n"
        "- It is charged **per change**, whatever the step length.\n"
        "- Constant."),
    ("unit__outputNode", "ramp_method"): (
        "[choice] Choice of ramp method. ramp_limit limits the ramp speed. ramp_cost charges every change in the flow between consecutive time steps. both adds the limit as well.",
        "[choice] How changes of the flow between time steps are limited or priced.\n"
        "- `none` (default): the flow changes **freely**.\n"
        "- `ramp_limit`: `ramp_speed_up` and `ramp_speed_down` **limit** the change.\n"
        "- `ramp_cost`: each change **costs** `ramp_cost`.\n"
        "- `both`: the change is **limited and priced**."),
    ("unit__outputNode", "ramp_speed_down"): (
        "[share of capacity per minute] Largest decrease of the flow between two time steps. No limit across a gap in the timeline. Constant.",
        "[share of capacity per minute] Largest decrease of the flow between two time steps, e.g. 0.01.\n"
        "- **Works only** with `ramp_method` `ramp_limit` or `both`.\n"
        "- There is **no limit** across a gap in the timeline.\n"
        "- Constant."),
    ("unit__outputNode", "ramp_speed_up"): (
        "[share of capacity per minute] Largest increase of the flow between two time steps. No limit across a gap in the timeline. Constant.",
        "[share of capacity per minute] Largest increase of the flow between two time steps, e.g. 0.01.\n"
        "- **Works only** with `ramp_method` `ramp_limit` or `both`.\n"
        "- There is **no limit** across a gap in the timeline.\n"
        "- Constant."),
}
