"""The descriptions that data version 87 lays out (FlexTool 4.8.0): a summary line, then bullet lines and paragraphs
separated by blank lines (``tests/docs/test_description_layout.py``).  Each one replaces, at the end of the step, the
text FlexTool 4.7 shipped as the steps 85 and 86 leave it, by text alone: a description the user edited is kept.  The
texts that steps 85 to 87 write whole are laid out where they are written."""
from __future__ import annotations

#: ``{(class, name): (old text, laid-out text)}``; one line of source per line of the laid-out text.
V87_DESCRIPTION_LAYOUT: dict[tuple[str, str], tuple[str, str]] = {
    ("commodity", "price_ladder_cumulative"): (
        "[CUR/MWh; MWh] Stepped supply curve for price_method='price_ladder_cumulative'.  2d map with rows 'tier,price,quantity' — one row per tier, giving the tier's unit price and its cumulative quantity cap.  1-based integer tier index.  quantity=inf marks an unbounded tail tier.  Period-agnostic — the cap is a single total across the full model horizon.",
        "[CUR/MWh; MWh] Stepped supply curve for price_method='price_ladder_cumulative'.\n"
        "\n"
        "2d map with rows 'tier,price,quantity' — one row per tier, giving the tier's unit price and its cumulative quantity cap.\n"
        "\n"
        "- 1-based integer tier index.\n"
        "- quantity=inf marks an unbounded tail tier.\n"
        "\n"
        "Period-agnostic — the cap is a single total across the full model horizon."),
    ("commodity", "price_method"): (
        "[choice] How the commodity's price enters the LP.  'price' = scalar or time-series price x flow (current behaviour); 'price_ladder_annual' = stepped supply curve with a per-year quantity cap per tier; 'price_ladder_cumulative' = stepped supply curve with a total-model quantity cap per tier (handoff-carried across rolling solves).",
        "[choice] How the commodity's price enters the LP.\n"
        "\n"
        "- price: scalar or time-series price x flow (current behaviour).\n"
        "- price_ladder_annual: stepped supply curve with a per-year quantity cap per tier.\n"
        "- price_ladder_cumulative: stepped supply curve with a total-model quantity cap per tier (handoff-carried across rolling solves)."),
    ("commodity", "unitsize"): (
        "[MWh] Per-commodity scaling coefficient applied to the v_trade tier variable when the commodity uses the price-ladder feature (gated by commodity.price_method = price_ladder_annual or price_ladder_cumulative).  When set, v_trade is expressed in user-MWh divided by this value; pick the unitsize so the largest tier quantity sits at O(10) in the scaled LP.  The coefficient multiplies v_trade in the commodity_ladder_balance LHS, the per-tier cap LHS, and the per-tier objective term.  When absent (the default), the price-ladder consumer substitutes 1.0 internally so v_trade is in user-MWh (identity scaling).  Ignored entirely when commodity.price_method is not a price_ladder_* value.",
        "[MWh] Per-commodity scaling coefficient applied to the v_trade tier variable when the commodity uses the price-ladder feature (gated by commodity.price_method = price_ladder_annual or price_ladder_cumulative).\n"
        "\n"
        "When set, v_trade is expressed in user-MWh divided by this value; pick the unitsize so the largest tier quantity sits at O(10) in the scaled LP. The coefficient multiplies v_trade in the commodity_ladder_balance LHS, the per-tier cap LHS, and the per-tier objective term.\n"
        "\n"
        "When absent (the default), the price-ladder consumer substitutes 1.0 internally so v_trade is in user-MWh (identity scaling). Ignored entirely when commodity.price_method is not a price_ladder_* value."),
    ("connection", "age_at_model_start"): (
        "[years] Age of the existing capacity at the start of the model. Its end of life is lifetime_technical minus the age from the model start, rounded to a period start by end_of_life_method; with lifetime_method reinvest_automatic the existing capacity reaches its end of life (its age less the replacements before the model start) and is then replaced. Only for a constant existing: with a per-period existing the age is not used (a warning). Give age_at_model_start or build_year, not both. No value: new at the model start. Constant, 0 or more.",
        "[years] Age of the existing capacity at the start of the model. No value: new at the model start.\n"
        "\n"
        "Its end of life is lifetime_technical minus the age from the model start, rounded to a period start by end_of_life_method.\n"
        "\n"
        "With lifetime_method reinvest_automatic the existing capacity reaches its end of life (its age less the replacements before the model start) and is then replaced.\n"
        "\n"
        "Only for a constant existing: with a per-period existing the age is not used (a warning). Give age_at_model_start or build_year, not both.\n"
        "\n"
        "Constant, 0 or more."),
    ("connection", "constraint_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the connection's capacity in service in each period on the left side of the user constraint (existing plus investments still in service minus retirements). Coefficient per MW. Capacity in construction is not included.",
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the connection's capacity in service in each period on the left side of the user constraint.\n"
        "\n"
        "Capacity in service is existing plus investments still in service minus retirements. Capacity in construction is not included. Coefficient per MW."),
    ("connection", "constraint_cumulative_pre_built_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity in service at the start of each period on the left side of the user constraint. This is existing capacity plus capacity that came online in earlier periods, minus earlier retirements. Capacity coming online in the period itself is in the invested term. Coefficient per MW.",
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity in service at the start of each period on the left side of the user constraint.\n"
        "\n"
        "This is existing capacity plus capacity that came online in earlier periods, minus earlier retirements. Capacity coming online in the period itself is in the invested term. Coefficient per MW."),
    ("connection", "constraint_in_construction_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity in construction in each period on the left side of the user constraint. Capacity is in construction from the period of the investment decision until it comes online. It is zero without a construction lead time. Coefficient per MW.",
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity in construction in each period on the left side of the user constraint.\n"
        "\n"
        "Capacity is in construction from the period of the investment decision until it comes online. It is zero without a construction lead time. Coefficient per MW."),
    ("connection", "constraint_online_coeff"): (
        "[unit of the constraint per unit online] A map of coefficients (Index: constraint name, value: coefficient). Puts the number of units of the connection online in each time step on the left side of the user constraint. One unit is virtual_unitsize; without it, the largest existing capacity, else 1000 MW (set virtual_unitsize when the capacity is invested). Needs online variables (a startup_method other than no_startup); a coefficient without them is an error. With startup_method linear or linear_fix_in_uc the number is continuous. For MW online, use the unit size (MW per unit) as the coefficient.",
        "[unit of the constraint per unit online] A map of coefficients (Index: constraint name, value: coefficient). Puts the number of units of the connection online in each time step on the left side of the user constraint.\n"
        "\n"
        "One unit is virtual_unitsize; without it, the largest existing capacity, else 1000 MW (set virtual_unitsize when the capacity is invested).\n"
        "\n"
        "Needs online variables (a startup_method other than no_startup); a coefficient without them is an error. With startup_method linear or linear_fix_in_uc the number is continuous. For MW online, use the unit size (MW per unit) as the coefficient."),
    ("connection", "construction_lead_time"): (
        "[years] Time from the investment decision until the capacity starts to operate. The start is rounded to the start of a period (see construction_lead_time_method). Investments whose rounded start is after the end of the solve or the model horizon are not offered, with a warning. Constant or period. Default 0.",
        "[years] Time from the investment decision until the capacity starts to operate.\n"
        "\n"
        "The start is rounded to the start of a period (see construction_lead_time_method). Investments whose rounded start is after the end of the solve or the model horizon are not offered, with a warning.\n"
        "\n"
        "Constant or period. Default 0."),
    ("connection", "construction_lead_time_method"): (
        "[choice] How the start of operation (decision year plus construction_lead_time) is rounded to the start of a period. immediate: no lead time, the capacity operates from the decision period. closest_seam: the nearest period start; a tie goes to the later one. previous_seam: the period start before. next_seam: the period start after. Without a value: immediate when there is no lead time, else closest_seam.",
        "[choice] How the start of operation (decision year plus construction_lead_time) is rounded to the start of a period.\n"
        "\n"
        "- immediate: no lead time, the capacity operates from the decision period.\n"
        "- closest_seam: the nearest period start; a tie goes to the later one.\n"
        "- previous_seam: the period start before.\n"
        "- next_seam: the period start after.\n"
        "\n"
        "Without a value: immediate when there is no lead time, else closest_seam."),
    ("connection", "delay"): (
        "[hours] Not yet applied to connections (planned): a connection delay is ignored (the connection is modelled as if no delay were set) and the model warns about it. Model a delayed flow with a unit. Intended meaning: a time delay between the input node and the output node, either a constant time difference in hours or a map of time differences (index: time difference in hours, value: weight; the weights should sum to 1).",
        "[hours] Not yet applied to connections (planned): a connection delay is ignored (the connection is modelled as if no delay were set) and the model warns about it. Model a delayed flow with a unit.\n"
        "\n"
        "Intended meaning: a time delay between the input node and the output node, either a constant time difference in hours or a map of time differences (index: time difference in hours, value: weight; the weights should sum to 1)."),
    ("connection", "discount_rate"): (
        "[-] e.g. 0.05 means 5% per year. Discount rate for investments (WACC). Reflects the financing cost and risk premium for this technology. In the same terms as the cost inputs: a real rate for inputs in real prices, a nominal rate for nominal inputs. Not the model's social_discount_rate, which weighs costs over time. Used to annualize investment costs over the payback time, sized so that the yearly payments are worth invest_cost at this rate when the capacity starts to operate: annuity = invest_cost x r / (1 - (1 + r)^-payback_time) x (1 + r)^(discount_offset_investment - 1). 0 gives the straight-line annuity invest_cost / payback_time. No value means 0.05. Must be 0 or above. Constant or period.",
        "[-] e.g. 0.05 means 5% per year. Discount rate for investments (WACC). Reflects the financing cost and risk premium for this technology.\n"
        "\n"
        "In the same terms as the cost inputs: a real rate for inputs in real prices, a nominal rate for nominal inputs. Not the model's social_discount_rate, which weighs costs over time.\n"
        "\n"
        "Used to annualize investment costs over the payback time, sized so that the yearly payments are worth invest_cost at this rate when the capacity starts to operate: annuity = invest_cost x r / (1 - (1 + r)^-payback_time) x (1 + r)^(discount_offset_investment - 1). 0 gives the straight-line annuity invest_cost / payback_time.\n"
        "\n"
        "No value means 0.05. Must be 0 or above. Constant or period."),
    ("connection", "end_of_life_method"): (
        "[choice] How the end of life of capacity (start of operation plus lifetime_technical; existing capacity: lifetime_technical minus its age, from the model start) is rounded to a period start. closest_seam (default): the nearer start, a tie goes to the later one. next_seam: the start at or after it (operates to the end of the period its life ends in; the rounding of FlexTool 4.5 and earlier). previous_seam: the start at or before it (gone for that whole period; for capacity-adequacy studies, which must not count capacity past its life). The yearly investment cost is paid for each year in service. An end of life after the model horizon keeps the capacity to the end. Used with every lifetime_method (with reinvest_automatic it sets when each plant is replaced).",
        "[choice] How the end of life of capacity (start of operation plus lifetime_technical; existing capacity: lifetime_technical minus its age, from the model start) is rounded to a period start.\n"
        "\n"
        "- closest_seam (default): the nearer start, a tie goes to the later one.\n"
        "- next_seam: the start at or after it (operates to the end of the period its life ends in; the rounding of FlexTool 4.5 and earlier).\n"
        "- previous_seam: the start at or before it (gone for that whole period; for capacity-adequacy studies, which must not count capacity past its life).\n"
        "\n"
        "The yearly investment cost is paid for each year in service. An end of life after the model horizon keeps the capacity to the end. Used with every lifetime_method (with reinvest_automatic it sets when each plant is replaced)."),
    ("connection", "existing"): (
        "[MW or count] Existing capacity or number of units. If virtual_unitsize is given, then existing is the number of units (capacity = existing × virtual_unitsize). Otherwise existing is the existing capacity of a single unit (typically in MW). Constant or period. A constant is the existing capacity at the model start: it ends at the end of its life (lifetime_technical minus its age, from age_at_model_start or build_year, rounded by end_of_life_method; with lifetime_method reinvest_automatic it is then replaced). A period map is the existing capacity of each period, a schedule: lifetime and age never end it, it is never replaced and has no salvage value, and it must give every period of each solve.",
        "[MW or count] Existing capacity or number of units.\n"
        "\n"
        "- With virtual_unitsize: existing is the number of units (capacity = existing × virtual_unitsize).\n"
        "- Otherwise: existing is the existing capacity of a single unit (typically in MW).\n"
        "\n"
        "Constant or period.\n"
        "\n"
        "- A constant: the existing capacity at the model start; it ends at the end of its life (lifetime_technical minus its age, from age_at_model_start or build_year, rounded by end_of_life_method; with lifetime_method reinvest_automatic it is then replaced).\n"
        "- A period map: the existing capacity of each period, a schedule; lifetime and age never end it, it is never replaced and has no salvage value, and it must give every period of each solve."),
    ("connection", "invest_cost"): (
        "[CUR/kW] Overnight investment cost of new capacity. It is annualized over payback_time with discount_rate; with lifetime_method reinvest_choice or no_reinvestment that annuity is spread evenly over lifetime_technical and paid for each year the capacity is in service (with reinvest_automatic: each replacement at the invest_cost of the period it comes online, for its years in service). Construction time costs with their interest must be included here. Constant or period: the value of the period when the capacity is built (comes online) is used.",
        "[CUR/kW] Overnight investment cost of new capacity. Construction time costs with their interest must be included here.\n"
        "\n"
        "It is annualized over payback_time with discount_rate.\n"
        "\n"
        "- lifetime_method reinvest_choice or no_reinvestment: that annuity is spread evenly over lifetime_technical and paid for each year the capacity is in service.\n"
        "- reinvest_automatic: each replacement at the invest_cost of the period it comes online, for its years in service.\n"
        "\n"
        "Constant or period: the value of the period when the capacity is built (comes online) is used."),
    ("connection", "life_extension_cost"): (
        "[CUR/kW] One-off cost of keeping capacity in service for life_extension_years beyond the end of its lifetime_technical, paid when the extension starts: at the end of life (rounded by end_of_life_method). The model decides how much of the capacity still in service at its end of life to extend, at most all of it; no invest_method is needed, but the period the extension starts in must be an invest_period of the solve. The extension is priced as a plant of its own: life_extension_cost plus the net_salvage_value the capacity would have received at its end of life (given up: it stays in the plant), financed at discount_rate over life_extension_years, less the net_salvage_value received at the extended end of life, paid as a level yearly cost for each year in service, with the fixed_cost of each year. With lifetime_method reinvest_choice it competes with new capacity; with no_reinvestment it is the only way to keep the capacity after its end of life. Not with reinvest_automatic, whose capacity is replaced at its end of life (an input error). An extension is never extended again. Extended capacity can be retired when invest_method allows retirement, and counts as capacity, not as investment, in the investment limits. Give both life_extension_cost and life_extension_years, or neither. Constant or period: the value of the period the extension starts in is used.",
        "[CUR/kW] One-off cost of keeping capacity in service for life_extension_years beyond the end of its lifetime_technical, paid when the extension starts: at the end of life (rounded by end_of_life_method).\n"
        "\n"
        "The model decides how much of the capacity still in service at its end of life to extend, at most all of it; no invest_method is needed, but the period the extension starts in must be an invest_period of the solve.\n"
        "\n"
        "The extension is priced as a plant of its own: life_extension_cost plus the net_salvage_value the capacity would have received at its end of life (given up: it stays in the plant), financed at discount_rate over life_extension_years, less the net_salvage_value received at the extended end of life, paid as a level yearly cost for each year in service, with the fixed_cost of each year.\n"
        "\n"
        "- lifetime_method reinvest_choice: it competes with new capacity.\n"
        "- no_reinvestment: it is the only way to keep the capacity after its end of life.\n"
        "- Not with reinvest_automatic, whose capacity is replaced at its end of life (an input error).\n"
        "\n"
        "An extension is never extended again. Extended capacity can be retired when invest_method allows retirement, and counts as capacity, not as investment, in the investment limits. Give both life_extension_cost and life_extension_years, or neither.\n"
        "\n"
        "Constant or period: the value of the period the extension starts in is used."),
    ("connection", "life_extension_years"): (
        "[years] How long capacity can be kept in service beyond the end of its lifetime_technical for life_extension_cost (see there): the extended end of life is the end of life plus life_extension_years, rounded by end_of_life_method; the extension is financed over these years at discount_rate. Give both life_extension_cost and life_extension_years, or neither. Must be above 0. Constant or period: the value of the period the extension starts in is used.",
        "[years] How long capacity can be kept in service beyond the end of its lifetime_technical for life_extension_cost (see there).\n"
        "\n"
        "The extended end of life is the end of life plus life_extension_years, rounded by end_of_life_method; the extension is financed over these years at discount_rate. Give both life_extension_cost and life_extension_years, or neither. Must be above 0.\n"
        "\n"
        "Constant or period: the value of the period the extension starts in is used."),
    ("connection", "lifetime_method"): (
        "[choice] What happens when capacity reaches the end of its lifetime_technical. reinvest_automatic: the plant is replaced, without a model choice, by a plant at the invest_cost, discount_rate, payback_time, lifetime_technical and net_salvage_value of the period the replacement comes online, and so on to the end of the model horizon (a constant existing too, free without an invest_cost); each plant pays its own level yearly cost for its years in service, and retiring the capacity avoids the replacements still to come. reinvest_choice (default): the capacity retires at the end of its lifetime_technical and the model decides how much new capacity to build. no_reinvestment: the capacity retires at the end of its lifetime_technical; investment is possible only during the first technical lifetime from the model start, and the capacity is not rebuilt. The investment cost of a plant is paid as a level yearly cost of its lifetime_technical (the annuity over payback_time spread over it, its net_salvage_value netted in) for each year it is in service. Without lifetime_technical the capacity never reaches an end of life, whatever the method. A per-period existing is a schedule that no method ends or replaces: the method applies to the rest.",
        "[choice] What happens when capacity reaches the end of its lifetime_technical.\n"
        "\n"
        "- reinvest_automatic: the plant is replaced, without a model choice, by a plant at the invest_cost, discount_rate, payback_time, lifetime_technical and net_salvage_value of the period the replacement comes online, and so on to the end of the model horizon (a constant existing too, free without an invest_cost); each plant pays its own level yearly cost for its years in service, and retiring the capacity avoids the replacements still to come.\n"
        "- reinvest_choice (default): the capacity retires at the end of its lifetime_technical and the model decides how much new capacity to build.\n"
        "- no_reinvestment: the capacity retires at the end of its lifetime_technical; investment is possible only during the first technical lifetime from the model start, and the capacity is not rebuilt.\n"
        "\n"
        "The investment cost of a plant is paid as a level yearly cost of its lifetime_technical (the annuity over payback_time spread over it, its net_salvage_value netted in) for each year it is in service.\n"
        "\n"
        "Without lifetime_technical the capacity never reaches an end of life, whatever the method. A per-period existing is a schedule that no method ends or replaces: the method applies to the rest."),
    ("connection", "lifetime_technical"): (
        "[years] Technical lifetime: how long the capacity operates. It starts when the capacity starts to operate: with a construction lead time, after the construction. Its end is rounded to a period start by end_of_life_method; for a constant existing it counts from the model start minus age_at_model_start (or model.start_year - build_year). A per-period existing is a schedule that it never ends. What happens at its end depends on lifetime_method: reinvest_automatic replaces the capacity (to the end of the model horizon), reinvest_choice retires it, no_reinvestment retires it and allows investment only during the first technical lifetime from the model start. Without payback_time, invest_cost is annualized over it. Required when the connection invests or retires with a cost (invest_cost, net_salvage_value) and has no payback_time. Without it the capacity never reaches an end of life, whatever lifetime_method. Constant or period: the value of the period when the capacity comes online is used, for existing capacity that of the first period.",
        "[years] Technical lifetime: how long the capacity operates. It starts when the capacity starts to operate: with a construction lead time, after the construction.\n"
        "\n"
        "Its end is rounded to a period start by end_of_life_method; for a constant existing it counts from the model start minus age_at_model_start (or model.start_year - build_year). A per-period existing is a schedule that it never ends. What happens at its end depends on lifetime_method:\n"
        "\n"
        "- reinvest_automatic: replaces the capacity (to the end of the model horizon).\n"
        "- reinvest_choice: retires it.\n"
        "- no_reinvestment: retires it and allows investment only during the first technical lifetime from the model start.\n"
        "\n"
        "Without payback_time, invest_cost is annualized over it. Required when the connection invests or retires with a cost (invest_cost, net_salvage_value) and has no payback_time. Without it the capacity never reaches an end of life, whatever lifetime_method.\n"
        "\n"
        "Constant or period: the value of the period when the capacity comes online is used, for existing capacity that of the first period."),
    ("connection", "net_salvage_value"): (
        "[CUR/kW] Net salvage value: scrap value minus decommissioning cost, negative when decommissioning costs more than the scrap is worth. A retirement of existing capacity receives it in full at the start of the retirement period (the investment in existing capacity is sunk); a per-period existing is a schedule without a salvage value. The value at the end of life is a level yearly credit over the lifetime at discount_rate (with reinvest_automatic for each plant of the chain; a replacement without an invest_cost keeps it): it lowers the yearly cost of new capacity, existing capacity holds it over its service years, and a retirement gives the credits back. Constant or period: the value of the period the salvage happens in, after the last period the last value.",
        "[CUR/kW] Net salvage value: scrap value minus decommissioning cost, negative when decommissioning costs more than the scrap is worth.\n"
        "\n"
        "- Retirement of existing capacity: receives it in full at the start of the retirement period (the investment in existing capacity is sunk).\n"
        "- A per-period existing is a schedule without a salvage value.\n"
        "- End of life: the value is a level yearly credit over the lifetime at discount_rate (with reinvest_automatic for each plant of the chain; a replacement without an invest_cost keeps it); it lowers the yearly cost of new capacity, existing capacity holds it over its service years, and a retirement gives the credits back.\n"
        "\n"
        "Constant or period: the value of the period the salvage happens in, after the last period the last value."),
    ("connection", "payback_time"): (
        "[years] Years over which invest_cost is annualized with discount_rate (the annuity factor): with discount_rate it sets the size of the yearly investment cost. With lifetime_method reinvest_choice or no_reinvestment the present value of the annuity (discounted at the model social_discount_rate) is spread evenly over lifetime_technical and paid for each year the capacity is in service: with discount_rate equal to social_discount_rate payback_time changes nothing (a whole number of years), below it a shorter payback_time costs more. With reinvest_automatic each plant (the first one and each replacement) is priced the same way, at the values of the period it comes online. No value: lifetime_technical. Must be above 0. Constant or period: the value of the period when the capacity comes online is used.",
        "[years] Years over which invest_cost is annualized with discount_rate (the annuity factor).\n"
        "\n"
        "With discount_rate it sets the size of the yearly investment cost. No value: lifetime_technical. Must be above 0.\n"
        "\n"
        "- lifetime_method reinvest_choice or no_reinvestment: the present value of the annuity (discounted at the model social_discount_rate) is spread evenly over lifetime_technical and paid for each year the capacity is in service; with discount_rate equal to social_discount_rate payback_time changes nothing (a whole number of years), below it a shorter payback_time costs more.\n"
        "- reinvest_automatic: each plant (the first one and each replacement) is priced the same way, at the values of the period it comes online.\n"
        "\n"
        "Constant or period: the value of the period when the capacity comes online is used."),
    ("connection", "startup_method"): (
        "[choice] Gives the connection online capacity in both directions (linear: any share; integer: whole units, a MIP; linear_fix_in_uc and integer_fix_in_uc: the same, and in a separate realization solve the online capacity over the jump (the realized periods) is kept at what the stochastic solve chose). Flows and reserves are limited by the online capacity, and startup_cost is paid per MW brought online. No minimum load or minimum up/down time. Not allowed for dc_power_flow_with_angles lines.",
        "[choice] Gives the connection online capacity in both directions.\n"
        "\n"
        "- linear: any share.\n"
        "- integer: whole units, a MIP.\n"
        "- linear_fix_in_uc and integer_fix_in_uc: the same, and in a separate realization solve the online capacity over the jump (the realized periods) is kept at what the stochastic solve chose.\n"
        "\n"
        "Flows and reserves are limited by the online capacity, and startup_cost is paid per MW brought online. No minimum load or minimum up/down time. Not allowed for dc_power_flow_with_angles lines."),
    ("connection", "transfer_method"): (
        "[choice] Choice of transfer method. Options: regular (default), no_losses_no_variable_cost, variable_cost_only, exclusive_mip, unidirectional. 'unidirectional' restricts flow to source → sink only (single non-negative variable); 'regular'/'exclusive_mip'/'variable_cost_only' are bidirectional two-variable variants (exclusive_mip: never both directions in one step, an integer variable per step); 'no_losses_no_variable_cost' is a single signed variable with no losses and no VOM.",
        "[choice] Choice of transfer method.\n"
        "\n"
        "- regular (default): bidirectional, two variables.\n"
        "- exclusive_mip: bidirectional, two variables; never both directions in one step (an integer variable per step).\n"
        "- variable_cost_only: bidirectional, two variables.\n"
        "- no_losses_no_variable_cost: a single signed variable with no losses and no VOM.\n"
        "- unidirectional: restricts flow to source → sink only (single non-negative variable)."),
    ("connection__profile", "profile_method"): (
        "[choice] Choice of profile method (upper_limit, lower_limit, fixed). Negative values also possible.\n",
        "[choice] Choice of profile method (upper_limit, lower_limit, fixed). Negative values also possible."),
    ("constraint", "constant"): (
        "[the constraint's own unit] Right-hand side of the user constraint. A period map gives each period its own value; it must cover every period of the solve. Constant or period. inf (sense less_than) or -inf (greater_than) means no constraint in that period.",
        "[the constraint's own unit] Right-hand side of the user constraint.\n"
        "\n"
        "- A period map gives each period its own value; it must cover every period of the solve.\n"
        "- inf (sense less_than) or -inf (greater_than) means no constraint in that period (window).\n"
        "\n"
        "Constant or period; with constraint_period_method window_total also time or period+time (the value at each window's first step)."),
    ("constraint", "constraint_period_method"): (
        "[choice] How the user constraint is applied in time. per_timestep (default): a row for every time step (a constraint with only capacity terms has one row per period). period_total: one row per period over the sum of the time steps, each step's terms times its duration and weight, annualised (divided by the period's share of a year): flows count in MWh per year and units online in unit-hours per year; capacity terms and their existing capacity are multiplied by the hours of the year, and constant is per year. A state coefficient is not allowed. In a rolling solve the row is written only in a roll that realizes the whole period; otherwise the solve leaves it out with a warning. Constant.",
        "[choice] How the user constraint is applied in time.\n"
        "\n"
        "- per_timestep (default): a row for every time step (a constraint with only capacity terms has one row per period).\n"
        "- period_total: one row per period over the sum of the time steps, each step's terms times its duration and weight, annualised (divided by the period's share of a year): flows count in MWh per year and units online in unit-hours per year; capacity terms and their existing capacity are multiplied by the hours of the year, and constant is per year. A state coefficient is not allowed. In a rolling solve the row is written only in a roll that realizes the whole period; otherwise the solve leaves it out with a warning.\n"
        "- window_total: one row per window of constraint_window hours over the window's total, each step's terms times its duration (plain hours, not annualised): flows in MWh and units online in unit-hours; capacity terms and their existing capacity are multiplied by the window's hours, and constant is per window (a time series gives each window the value at its first step). A state coefficient is not allowed.\n"
        "\n"
        "Constant."),
    ("flowGroup", "flow_aggregator"): (
        "[choice] Choice of flow-aggregation method for this flowGroup: 'none' (used for flow limits only, no aggregated output), 'dispatch_plots_only' (used as an aggregated flowGroup within 'print_dispatch' group of nodes - do not include one flow in multiple flow aggregators to avoid double counting), 'standalone_aggregator_only' (just make time series available for manual output processing / simple plots), 'both'.",
        "[choice] Choice of flow-aggregation method for this flowGroup.\n"
        "\n"
        "- none: used for flow limits only, no aggregated output.\n"
        "- dispatch_plots_only: used as an aggregated flowGroup within 'print_dispatch' group of nodes (do not include one flow in multiple flow aggregators to avoid double counting).\n"
        "- standalone_aggregator_only: just make time series available for manual output processing / simple plots.\n"
        "- both: both of the above."),
    ("flowGroup", "max_instant_flow"): (
        "[MW] Maximum instantenous flow for the aggregated flow of all group members. Constant, period, time or period+time. inf means no limit in that period or time step. With a solve's new_stepduration, a solve step that combines inf time steps with finite ones has no limit for the whole solve step (a warning says so).",
        "[MW] Maximum instantaneous flow for the aggregated flow of all group members.\n"
        "\n"
        "inf means no limit in that period or time step. With a solve's new_stepduration, a solve step that combines inf time steps with finite ones has no limit for the whole solve step (a warning says so).\n"
        "\n"
        "Constant, period, time or period+time."),
    ("flowGroup", "min_instant_flow"): (
        "[MW] Minimum instantenous flow for the aggregated flow of all group members. Constant, period, time or period+time. -inf means no limit in that period or time step. With a solve's new_stepduration, a solve step that combines -inf time steps with finite ones has no limit for the whole solve step (a warning says so).",
        "[MW] Minimum instantaneous flow for the aggregated flow of all group members.\n"
        "\n"
        "With a solve's new_stepduration, a solve step that combines -inf time steps with finite ones has no limit for the whole solve step (a warning says so).\n"
        "\n"
        "Constant, period, time or period+time. -inf means no limit in that period or time step."),
    ("group", "candidate_precapacity_to_avoid_big_m"): (
        "[MW] Small pre-existing capacity assigned to investment candidate connections in DC power flow groups that have zero existing capacity. This avoids the need for big-M / MIP constraints by ensuring the angle constraint is always active. Default 0.1 MW. The value should be small enough to not affect results but large enough for numerical stability.",
        "[MW] Small pre-existing capacity assigned to investment candidate connections in DC power flow groups that have zero existing capacity. Default 0.1 MW.\n"
        "\n"
        "This avoids the need for big-M / MIP constraints by ensuring the angle constraint is always active. The value should be small enough to not affect results but large enough for numerical stability."),
    ("group", "capacity_margin_method"): (
        "[choice] Whether the group needs a capacity margin in investment solves, and how the margin is given. none (default): no margin. absolute: capacity_margin_absolute MW. relative_of_peak_demand: capacity_margin_relative times the group's peak demand in the period. At every time step of an investment period, the capacity of the group's firm units (capacity x availability x capacity_max_coeff) and VRE units (capacity x profile x availability) must cover the group's demand plus the margin. Units fed from a storage node, connections and the units consuming from the group count by their actual flow, so exports add to the requirement; connections and lossy units inside the group are left out (their losses are not required). Units fed from fuel or commodity nodes count at capacity: the fuel is assumed to last.",
        "[choice] Whether the group needs a capacity margin in investment solves, and how the margin is given.\n"
        "\n"
        "- none (default): no margin.\n"
        "- absolute: capacity_margin_absolute MW.\n"
        "- relative_of_peak_demand: capacity_margin_relative times the group's peak demand in the period.\n"
        "\n"
        "At every time step of an investment period, the capacity of the group's firm units (capacity x availability x capacity_max_coeff) and VRE units (capacity x profile x availability) must cover the group's demand plus the margin.\n"
        "\n"
        "- Units fed from a storage node, connections and the units consuming from the group count by their actual flow, so exports add to the requirement.\n"
        "- Connections and lossy units inside the group are left out (their losses are not required).\n"
        "- Units fed from fuel or commodity nodes count at capacity: the fuel is assumed to last."),
    ("group", "capacity_margin_relative"): (
        "[-] e.g. 0.15 means 15%. Capacity margin as a share of the group's peak demand: the largest sum of the demand of the group's nodes over the period's full time series (before representative periods and new_stepduration). Used only with capacity_margin_method relative_of_peak_demand. No value means 0. Constant or period. -inf means no capacity-margin requirement in that period.",
        "[-] e.g. 0.15 means 15%. Capacity margin as a share of the group's peak demand.\n"
        "\n"
        "The peak demand is the largest sum of the demand of the group's nodes over the period's full time series (before representative periods and new_stepduration). Used only with capacity_margin_method relative_of_peak_demand. No value means 0.\n"
        "\n"
        "Constant or period. -inf means no capacity-margin requirement in that period."),
    ("group", "inertia_limit"): (
        "[MWs] Minimum synchronous inertia in the group. Used only when has_inertia is yes. No value (or 0) means no requirement. Constant, period, time or period+time. A time map must give a value for every time step of the solve (a missing time step is an error). Over a coarse time step the row uses the step mean. -inf also means no requirement in that period or time step. With a solve's new_stepduration, a solve step that combines -inf time steps with finite ones has no requirement for the whole solve step (a warning says so).",
        "[MWs] Minimum synchronous inertia in the group. Used only when has_inertia is yes. No value (or 0) means no requirement.\n"
        "\n"
        "Constant, period, time or period+time. A time map must give a value for every time step of the solve (a missing time step is an error). Over a coarse time step the row uses the step mean.\n"
        "\n"
        "A -inf value also means no requirement in that period or time step. With a solve's new_stepduration, a solve step that combines -inf time steps with finite ones has no requirement for the whole solve step (a warning says so)."),
    ("group", "invest_method"): (
        "[choice] How the group limits investment and retirement of its members. not_active: the group sets no limits. invest / retire / invest_retire: which decisions the limits apply to. _period uses the …_period limits, _total the …_total limits, _period_total both. no_limit: no limits even if values are set. cumulative_limits: uses the cumulative capacity limits.",
        "[choice] How the group limits investment and retirement of its members.\n"
        "\n"
        "- not_active: the group sets no limits.\n"
        "- invest / retire / invest_retire: which decisions the limits apply to; the suffix _period uses the …_period limits, _total the …_total limits, _period_total both.\n"
        "- no_limit: no limits even if values are set.\n"
        "- cumulative_limits: uses the cumulative capacity limits."),
    ("group", "new_stepduration"): (
        "[hours] Balances the energy of the group's nodes once per step of this length instead of every time step, e.g. daily hydrogen next to hourly electricity. Within the step, energy can move freely between time steps, and a storage node has one state per step. A unit or connection whose nodes are all in such groups also uses the longer step: it has one flow, units online and reserve per step, so the model gets smaller. Its limits, and rows that combine only such units and connections, apply to their average over the step, and ramp limits apply between steps. Units and connections with a node outside these groups keep the solve's time step, and so do those with a delay (an info line names them). Listing units or connections has no effect. Must be a multiple of the solve's step.",
        "[hours] Balances the energy of the group's nodes once per step of this length instead of every time step, e.g. daily hydrogen next to hourly electricity.\n"
        "\n"
        "Within the step, energy can move freely between time steps, and a storage node has one state per step.\n"
        "\n"
        "A unit or connection whose nodes are all in such groups also uses the longer step: it has one flow, units online and reserve per step, so the model gets smaller. Its limits, and rows that combine only such units and connections, apply to their average over the step, and ramp limits apply between steps.\n"
        "\n"
        "Units and connections with a node outside these groups keep the solve's time step, and so do those with a delay (an info line names them). Listing units or connections has no effect. Must be a multiple of the solve's step."),
    ("group", "non_synchronous_limit"): (
        "[-] e.g. 0.8 means 80%. Largest share of non-synchronous supply in the group, measured against the real demand. Flows between the group's nodes do not count. Used only when has_non_synchronous is yes; no value means 0. Constant, period, time or period+time. A time map must give a value for every time step of the solve (a missing time step is an error). Over a coarse time step the row uses the step mean. inf means no limit in that period or time step. With a solve's new_stepduration, a solve step that combines inf time steps with finite ones has no limit for the whole solve step (a warning says so).",
        "[-] e.g. 0.8 means 80%. Largest share of non-synchronous supply in the group, measured against the real demand. Flows between the group's nodes do not count.\n"
        "\n"
        "Used only when has_non_synchronous is yes; no value means 0. inf means no limit in that period or time step.\n"
        "\n"
        "A time map must give a value for every time step of the solve (a missing time step is an error). Over a coarse time step the row uses the step mean. With a solve's new_stepduration, a solve step that combines inf time steps with finite ones has no limit for the whole solve step (a warning says so).\n"
        "\n"
        "Constant, period, time or period+time."),
    ("group", "print_dispatch"): (
        "[yes/no] Combines unit/connection flows, flowGroup aggregated flows, and other balance elements (slack, demand, internal_losses, etc.) into a set of timeseries and a preconfigured plot per group. Also gives the group's ramp envelope (ramp_envelope_t: how much the flows at its member nodes could still change toward the next step, next to the net-load ramp) and its Ramp envelope and Ramp frequency plots.",
        "[yes/no] Combines unit/connection flows, flowGroup aggregated flows, and other balance elements (slack, demand, internal_losses, etc.) into a set of timeseries and a preconfigured plot per group.\n"
        "\n"
        "Also gives the group's ramp envelope (ramp_envelope_t: how much the flows at its member nodes could still change toward the next step, next to the net-load ramp) and its Ramp envelope and Ramp frequency plots."),
    ("group", "transfer_method"): (
        "[choice] Override transfer_method for all connections within this nodeGroup. Options: use_connection_transfer_methods (default, no override), no_losses_no_variable_cost, regular, exclusive_mip, variable_cost_only, unidirectional, dc_power_flow_with_angles. Setting 'unidirectional' gates every member connection to one-way flow (source → sink only). Setting 'dc_power_flow_with_angles' uses B-theta DC power flow (requires reactance on connections).",
        "[choice] Override transfer_method for all connections within this nodeGroup.\n"
        "\n"
        "- use_connection_transfer_methods (default): no override.\n"
        "- no_losses_no_variable_cost, regular, exclusive_mip, variable_cost_only: used by every member connection.\n"
        "- unidirectional: gates every member connection to one-way flow (source → sink only).\n"
        "- dc_power_flow_with_angles: uses B-theta DC power flow (requires reactance on connections)."),
    ("group", "use_for_representative_periods"): (
        "[yes/no] A flag whether this group of nodes is an aggregation unit for net-load representative-period selection. When 'yes', the representative-periods preprocessor aggregates the member nodes' net load (demand minus available VRE) into a single regional signal used for clustering; when 'no' (default) the group is ignored by that selection. If no group carries the flag, the selection falls back to per-node net-load signals.",
        "[yes/no] A flag whether this group of nodes is an aggregation unit for net-load representative-period selection.\n"
        "\n"
        "- yes: the representative-periods preprocessor aggregates the member nodes' net load (demand minus available VRE) into a single regional signal used for clustering.\n"
        "- no (default): the group is ignored by that selection.\n"
        "\n"
        "If no group carries the flag, the selection falls back to per-node net-load signals."),
    ("model", "discount_offset_investment"): (
        "[years] Where in each year the yearly investment payments and the yearly salvage credits fall, counted from the start of the year, between 0 and 1: 0 (default) the start, 1 the end. The loan over payback_time is sized so that, at the entity's discount_rate, its payments are worth invest_cost when the capacity starts to operate, at any offset; the salvage credits are sized the same way. The offset moves the payments and credits that social_discount_rate weighs. No effect when both rates are 0. Constant.",
        "[years] Where in each year the yearly investment payments and the yearly salvage credits fall, counted from the start of the year, between 0 and 1.\n"
        "\n"
        "- 0 (default): the start.\n"
        "- 1: the end.\n"
        "\n"
        "The loan over payback_time is sized so that, at the entity's discount_rate, its payments are worth invest_cost when the capacity starts to operate, at any offset; the salvage credits are sized the same way. The offset moves the payments and credits that social_discount_rate weighs. No effect when both rates are 0.\n"
        "\n"
        "Constant."),
    ("model", "max_flow_for_unconstrained_variables"): (
        "[MW] Upper bound for capacities and flows that have no other limit: how much capacity an entity with `invest_method` `invest_no_limit` or `invest_retire_no_limit` (or `cumulative_limits` without `cumulative_max_capacity`) can add on top of its `existing` capacity, and the flow on a unit's input or output whose `conversion_flow_coeff` is 0. The value is used as given; with several model entities the largest value is used. Keep it large enough not to limit the real solution and small enough to avoid numerical problems. Default 1,000,000.",
        "[MW] Upper bound for capacities and flows that have no other limit. Default 1,000,000.\n"
        "\n"
        "- How much capacity an entity with invest_method invest_no_limit or invest_retire_no_limit (or cumulative_limits without cumulative_max_capacity) can add on top of its existing capacity.\n"
        "- The flow on a unit's input or output whose conversion_flow_coeff is 0.\n"
        "\n"
        "The value is used as given; with several model entities the largest value is used. Keep it large enough not to limit the real solution and small enough to avoid numerical problems."),
    ("model", "social_discount_rate"): (
        "[-] e.g. 0.03 means 3% per year. The model's time discount rate: a cost or income is weighed by 1 / (1 + social_discount_rate)^t, with t the years from the start of the run to the moment it falls (its year plus discount_offset_investment or discount_offset_operations). Give it in the same terms as the cost inputs. 0 (default): no time preference; a cost in a later period weighs the same as now (with real-price inputs, inflation is already in the prices). Above 0: later costs and incomes weigh less (the planner's preference for now over later); with nominal inputs, use the combined rate (1 + inflation) x (1 + social rate) - 1. Not the discount_rate of a unit, connection or node: that is the investor's rate (WACC), which turns invest_cost into yearly payments. Constant.",
        "[-] e.g. 0.03 means 3% per year. The model's time discount rate: a cost or income is weighed by 1 / (1 + social_discount_rate)^t.\n"
        "\n"
        "Here t is the years from the start of the run to the moment it falls (its year plus discount_offset_investment or discount_offset_operations). Give it in the same terms as the cost inputs.\n"
        "\n"
        "- 0 (default): no time preference; a cost in a later period weighs the same as now (with real-price inputs, inflation is already in the prices).\n"
        "- Above 0: later costs and incomes weigh less (the planner's preference for now over later); with nominal inputs, use the combined rate (1 + inflation) x (1 + social rate) - 1.\n"
        "\n"
        "Not the discount_rate of a unit, connection or node: that is the investor's rate (WACC), which turns invest_cost into yearly payments.\n"
        "\n"
        "Constant."),
    ("node", "energy_margin_adder"): (
        "[MWh] per time step of the timeline. Extra demand (negative inflow) added to every time step of the investment solve, when `energy_margin_method` = `inflow_adder`. The value is not a total that is divided over the steps: each time step gets the full value. On a timeline of 24 h time steps, a margin of 10 MW needs a value of 240. When the investment solve uses `new_stepduration`, a solve step gets the sum of the values of the time steps it combines (a constant or period value counts once per time step). Dispatch solves are not affected. 0 = off. Constant, period or period+time.",
        "[MWh] per time step of the timeline. Extra demand (negative inflow) added to every time step of the investment solve, when energy_margin_method = inflow_adder. 0 = off.\n"
        "\n"
        "The value is not a total that is divided over the steps: each time step gets the full value. On a timeline of 24 h time steps, a margin of 10 MW needs a value of 240. When the investment solve uses new_stepduration, a solve step gets the sum of the values of the time steps it combines (a constant or period value counts once per time step). Dispatch solves are not affected.\n"
        "\n"
        "Constant, period or period+time."),
    ("node", "energy_margin_method"): (
        "[choice] How the node's investment-stage energy margin is applied. 'none' (default) = off, no scaling. 'inflow_multiplier' multiplies this node's inflow by 'energy_margin_multiplier' in the solve that carries investment periods only (dispatch solves are unaffected). 'inflow_adder' instead adds 'energy_margin_adder' MWh of extra demand (negative inflow) to each time step of that same investment solve. Both offset representative-period VRE optimism that would otherwise cause underinvestment.",
        "[choice] How the node's investment-stage energy margin is applied.\n"
        "\n"
        "- none (default): off, no scaling.\n"
        "- inflow_multiplier: multiplies this node's inflow by energy_margin_multiplier in the solve that carries investment periods only (dispatch solves are unaffected).\n"
        "- inflow_adder: instead adds energy_margin_adder MWh of extra demand (negative inflow) to each time step of that same investment solve.\n"
        "\n"
        "Both offset representative-period VRE optimism that would otherwise cause underinvestment."),
    ("node", "energy_margin_multiplier"): (
        "[-] e.g. 1.1 means 10% more demand. Multiplier applied to this node's inflow in the investment solve only, when energy_margin_method = 'inflow_multiplier'. Offsets representative-period VRE optimism (rep-period average VRE availability exceeds the annual average). 1 = off. e.g. 1.1 builds ~10% more capacity to serve the true annual demand under the true (lower) annual VRE. Constant.",
        "[-] e.g. 1.1 means 10% more demand. Multiplier applied to this node's inflow in the investment solve only, when energy_margin_method = 'inflow_multiplier'. 1 = off.\n"
        "\n"
        "Offsets representative-period VRE optimism (rep-period average VRE availability exceeds the annual average). e.g. 1.1 builds ~10% more capacity to serve the true annual demand under the true (lower) annual VRE.\n"
        "\n"
        "Constant."),
    ("node", "inflow"): (
        "[MWh] per time step. Energy flowing into the node in each time step (negative is outflow, e.g. demand). The value is the energy of the whole step, not a rate: on 1 h steps it equals the average MW, and on 3 h steps it is 3 × the average MW. When the step length of your data changes, rescale the values yourself, e.g. sum hourly values to get 3 h steps, or halve MW values for 0.5 h steps. FlexTool does not convert them, and time-series values whose time names are not on the timeline are ignored. FlexTool sums the values for you only when a solve's `new_stepduration` coarsens the timeline, and when a group's `new_stepduration` balances the node per coarse step. A constant value is used as the same energy in every step. Constant, time or stochastic time.",
        "[MWh] per time step. Energy flowing into the node in each time step (negative is outflow, e.g. demand).\n"
        "\n"
        "The value is the energy of the whole step, not a rate: on 1 h steps it equals the average MW, and on 3 h steps it is 3 × the average MW. A constant value is used as the same energy in every step.\n"
        "\n"
        "When the step length of your data changes, rescale the values yourself, e.g. sum hourly values to get 3 h steps, or halve MW values for 0.5 h steps. FlexTool does not convert them, and time-series values whose time names are not on the timeline are ignored.\n"
        "\n"
        "FlexTool sums the values for you only when a solve's new_stepduration coarsens the timeline, and when a group's new_stepduration balances the node per coarse step.\n"
        "\n"
        "Constant, time or stochastic time."),
    ("node", "inflow_method"): (
        "[choice] Choice how to treat inflow time series. Empty defaults to 'use_original', which does not scale the time series. 'no_inflow' ignores the inflow time series. 'scale_to_annual_flow' scales the inflow time series by a single factor (shape preserved) so its annual energy equals 'annual_flow'. The annualisation uses each timestep's share of the year: for a full or evenly sampled timeline this is 8760/'hours_in_solve' (every step weighted equally); for a representative timeset with 'timeset_weights', each timestep is weighted by its declared share of the year, so a biased sample of timesteps still annualises correctly. The same weighting is used for energy reporting and operating-cost accounting, so the energy the model is scaled to serve, reports, and costs all coincide. If 'timeset_weights' do not reflect the true representativeness of your selected timesteps, the scaling factor - and therefore the absolute demand level - shifts accordingly; see the per-node 'f' diagnostic (inflow_scaling_diagnostics.csv). 'scale_in_proprotion' calculates a scaling factor by dividing 'annual_flow' with the sum of time series inflow (after it has been annualized using 'timeline_duration_in_years'). (With a representative timeset, the annual-energy match uses 'timeset_weights' as above.) 'scale_to_annual_and_peak_flow' scales the time series to match the 'annual_flow' target while transforming the time series to match the highest load with the 'peak_inflow'. (With a representative timeset, the annual-energy match uses 'timeset_weights' as above; the peak match stays unweighted.)",
        "[choice] Choice how to treat inflow time series. Empty defaults to use_original.\n"
        "\n"
        "- use_original (default when empty): does not scale the time series.\n"
        "- no_inflow: ignores the inflow time series.\n"
        "- scale_to_annual_flow: scales the inflow time series by a single factor (shape preserved) so its annual energy equals annual_flow.\n"
        "- scale_in_proportion: calculates a scaling factor by dividing annual_flow with the sum of time series inflow (after it has been annualized using timeline_duration_in_years); with a representative timeset, the annual-energy match uses timeset_weights as below.\n"
        "- scale_to_annual_and_peak_flow: scales the time series to match the annual_flow target while transforming the time series to match the highest load with the peak_inflow; with a representative timeset, the annual-energy match uses timeset_weights as below, and the peak match stays unweighted.\n"
        "\n"
        "The annualisation uses each timestep's share of the year: for a full or evenly sampled timeline this is 8760/hours_in_solve (every step weighted equally); for a representative timeset with timeset_weights, each timestep is weighted by its declared share of the year, so a biased sample of timesteps still annualises correctly. The same weighting is used for energy reporting and operating-cost accounting, so the energy the model is scaled to serve, reports, and costs all coincide.\n"
        "\n"
        "If timeset_weights do not reflect the true representativeness of your selected timesteps, the scaling factor (and therefore the absolute demand level) shifts accordingly; see the per-node 'f' diagnostic (inflow_scaling_diagnostics.csv)."),
    ("node", "peak_inflow"): (
        "[MWh] per time step. The highest inflow of a time step that the scaled inflow should reach. Use the same scale and sign as `inflow` (negative for a demand). Used only with `inflow_method` = `scale_to_annual_and_peak_flow`. If you change the step length, rescale it as you rescale `inflow`. Each period reaches its own `peak_inflow`; with a solve's `new_stepduration`, `peak_inflow` is matched per original time step. Constant or period.",
        "[MWh] per time step. The highest inflow of a time step that the scaled inflow should reach. Used only with inflow_method = scale_to_annual_and_peak_flow.\n"
        "\n"
        "Use the same scale and sign as inflow (negative for a demand). If you change the step length, rescale it as you rescale inflow. Each period reaches its own peak_inflow; with a solve's new_stepduration, peak_inflow is matched per original time step.\n"
        "\n"
        "Constant or period."),
    ("node", "penalty_method"): (
        "[choice] Whether this node has balance penalty (unserved-energy / over-supply slack) variables. 'regular' (default) keeps the penalty_up / penalty_down slack variables that let the node balance be violated at a cost. 'off' removes those slack variables entirely, making the node balance a hard equality (the solve becomes infeasible if the node cannot balance). Use 'off' only if certain that it will not make the model infeasible (a real solution exists) - infeasible models can be very difficult to debug. At the same time, 'off' will reduce variables and can direct infeasibilities to other, more desirable, nodes.",
        "[choice] Whether this node has balance penalty (unserved-energy / over-supply slack) variables.\n"
        "\n"
        "- regular (default): keeps the penalty_up / penalty_down slack variables that let the node balance be violated at a cost.\n"
        "- off: removes those slack variables entirely, making the node balance a hard equality (the solve becomes infeasible if the node cannot balance).\n"
        "\n"
        "Use off only if certain that it will not make the model infeasible (a real solution exists); infeasible models can be very difficult to debug. At the same time, off will reduce variables and can direct infeasibilities to other, more desirable, nodes."),
    ("node", "unit_of_measure"): (
        "[text] Unit of measure of this node's amounts, e.g. m3, t, MWh_th (default MWh). A label only: FlexTool converts nothing. Flows into and out of the node, and the capacity of a unit whose output is this node (of a connection when both of its nodes have this unit), are rates in this unit per hour (MWh → MW, m3 → m3/h); storage state, storage capacity and inflow per time step are amounts (m3); annual results are per year (m3/a); prices and penalty_up/down are CUR per this unit. The per-kW costs (invest_cost, fixed_cost, net_salvage_value) of a unit whose capacity is in this unit, and the per-kWh costs of this node's storage, are per 0.001 of the rate or amount: 500 CUR per m3/h of capacity is entered as 0.5, and 20 CUR per m3 of storage as 0.02. An efficiency into or out of this node is output units per input unit (e.g. m3/MWh).",
        "[text] Unit of measure of this node's amounts, e.g. m3, t, MWh_th (default MWh). A label only: FlexTool converts nothing.\n"
        "\n"
        "- Flows into and out of the node, and the capacity of a unit whose output is this node (of a connection when both of its nodes have this unit), are rates in this unit per hour (MWh → MW, m3 → m3/h).\n"
        "- Storage state, storage capacity and inflow per time step are amounts (m3).\n"
        "- Annual results are per year (m3/a).\n"
        "- Prices and penalty_up/down are CUR per this unit.\n"
        "- The per-kW costs (invest_cost, fixed_cost, net_salvage_value) of a unit whose capacity is in this unit, and the per-kWh costs of this node's storage, are per 0.001 of the rate or amount: 500 CUR per m3/h of capacity is entered as 0.5, and 20 CUR per m3 of storage as 0.02.\n"
        "- An efficiency into or out of this node is output units per input unit (e.g. m3/MWh)."),
    ("reserve__upDown__group", "reserve_duration"): (
        "[hours] Time span over which committed reserve power must be sustainable from storage. Energy obligation = reservation_MW × reserve_duration, corrected by the reserve provider's efficiency. Only affects reserve provided by units/connections that draw on (up) or charge (down) a storage node. Absent or 0 means no storage-energy coupling. Constant.",
        "[hours] Time span over which committed reserve power must be sustainable from storage.\n"
        "\n"
        "Energy obligation = reservation_MW × reserve_duration, corrected by the reserve provider's efficiency. Only affects reserve provided by units/connections that draw on (up) or charge (down) a storage node. Absent or 0 means no storage-energy coupling.\n"
        "\n"
        "Constant."),
    ("solve", "decomposition"): (
        "[choice] Decomposition scheme for this solve. 'none' (default) solves monolithically. 'benders' runs the solve through the Benders region-decomposition driver (a master trade layer coordinating per-region recourse subproblems via appended optimality cuts, producing a valid lower bound) over the groups whose group.decomposition_method is 'benders_regional' (requires at least two such region groups). The choice is per solve, so an investment solve can decompose while a later dispatch solve in the same chain stays monolithic.",
        "[choice] Decomposition scheme for this solve.\n"
        "\n"
        "- none (default): solves monolithically.\n"
        "- benders: runs the solve through the Benders region-decomposition driver (a master trade layer coordinating per-region recourse subproblems via appended optimality cuts, producing a valid lower bound) over the groups whose group.decomposition_method is benders_regional (requires at least two such region groups).\n"
        "\n"
        "The choice is per solve, so an investment solve can decompose while a later dispatch solve in the same chain stays monolithic."),
    ("solve", "dispatch_realization_method"): (
        "[choice] How a solve with stochastic_branches is solved. deterministic (default): the forecasts are ignored and the solve uses the data of the realized: yes branch, with a warning (an error without that branch). within_solve: the forecasts are solved together; a rolling solve realizes each jump with the realized: yes branch and looks ahead with the forecasts made at the end of the jump; a single solve with a realized: yes branch gets a separate realization solve. separate_dispatch: a first, stochastic solve decides the units online of _fix_in_uc units; a realization solve keeps them and dispatches the realized: yes branch over the jump and, in a rolling solve, looks ahead with the forecasts made at the end of the jump (a single solve realizes its realized periods only); needs a realized: yes branch. Without stochastic_branches, deterministic and within_solve give the same model. An investment solve (not rolling, with invest_periods or realized_invest_periods) does not read it: its forecasts are solved (invest_solve_branching_method), and separate_dispatch there is ignored with a warning.",
        "[choice] How a solve with stochastic_branches is solved.\n"
        "\n"
        "- deterministic (default): the forecasts are ignored and the solve uses the data of the realized: yes branch, with a warning (an error without that branch).\n"
        "- within_solve: the forecasts are solved together; a rolling solve realizes each jump with the realized: yes branch and looks ahead with the forecasts made at the end of the jump; a single solve with a realized: yes branch gets a separate realization solve.\n"
        "- separate_dispatch: a first, stochastic solve decides the units online of _fix_in_uc units; a realization solve keeps them and dispatches the realized: yes branch over the jump and, in a rolling solve, looks ahead with the forecasts made at the end of the jump (a single solve realizes its realized periods only); needs a realized: yes branch.\n"
        "\n"
        "Without stochastic_branches, deterministic and within_solve give the same model. An investment solve (not rolling, with invest_periods or realized_invest_periods) does not read it: its forecasts are solved (invest_solve_branching_method), and separate_dispatch there is ignored with a warning."),
    ("solve", "invest_solve_branching_method"): (
        "[choice] Investment solves only (not rolling, with invest_periods or realized_invest_periods, and stochastic_branches): which decisions all forecast branches share. The reveal period is the period where the forecasts start. operations_only (default): the investments of every period are one plan for all branches; each branch operates on its own from the reveal period on. investments_after_reveal_period: the investments up to and including the reveal period are shared; each branch invests on its own in the later periods, which cannot be realized. investments_at_reveal_period: the investments before the reveal period are shared; each branch invests on its own from the reveal period on, and those periods cannot be realized.",
        "[choice] Investment solves only (not rolling, with invest_periods or realized_invest_periods, and stochastic_branches): which decisions all forecast branches share.\n"
        "\n"
        "The reveal period is the period where the forecasts start.\n"
        "\n"
        "- operations_only (default): the investments of every period are one plan for all branches; each branch operates on its own from the reveal period on.\n"
        "- investments_after_reveal_period: the investments up to and including the reveal period are shared; each branch invests on its own in the later periods, which cannot be realized.\n"
        "- investments_at_reveal_period: the investments before the reveal period are shared; each branch invests on its own from the reveal period on, and those periods cannot be realized."),
    ("solve", "new_stepduration"): (
        "[hours] Creates a new `timeline` from the old for this `solve` with this timestep duration. The new timeline sums `inflow` over the time steps that form each new time step (a constant `inflow` counts once per time step it combines) and averages the other time series (e.g. `profile`) over them, weighted by their durations. The `new_stepduration` must be a whole multiple of the timeline's time steps (on a timeline with time steps of different lengths, every new time step must end where a time step of the timeline ends); FlexTool stops with an error otherwise.",
        "[hours] Creates a new timeline from the old for this solve with this timestep duration.\n"
        "\n"
        "The new timeline sums inflow over the time steps that form each new time step (a constant inflow counts once per time step it combines) and averages the other time series (e.g. profile) over them, weighted by their durations.\n"
        "\n"
        "The new_stepduration must be a whole multiple of the timeline's time steps (on a timeline with time steps of different lengths, every new time step must end where a time step of the timeline ends); FlexTool stops with an error otherwise."),
    ("solve", "reduce_system_detail_method"): (
        "[choice] System detail that this solve leaves out, to make it faster. none (default): all detail. reserves: no reserve requirements. inertia: no inertia limits. non_synchronous: no non-synchronous share limits. dc_power_flow: the lines of dc_power_flow_with_angles groups are lossless transport limited by their capacity (no angles). A combination leaves out each named part. The capacity margin is always kept.",
        "[choice] System detail that this solve leaves out, to make it faster.\n"
        "\n"
        "- none (default): all detail.\n"
        "- reserves: no reserve requirements.\n"
        "- inertia: no inertia limits.\n"
        "- non_synchronous: no non-synchronous share limits.\n"
        "- dc_power_flow: the lines of dc_power_flow_with_angles groups are lossless transport limited by their capacity (no angles).\n"
        "\n"
        "A combination leaves out each named part. The capacity margin is always kept."),
    ("solve", "reduce_unit_detail_method"): (
        "[choice] Detail of units and connections that this solve leaves out, to make it faster (typically an investment solve). none (default): all detail. integers: startup_method integer and integer_fix_in_uc are solved as continuous and exclusive_mip connections behave as regular. integers_ramps: integers, and no ramp limits or ramp costs. integers_min_limits: integers, and no min_load, capacity_min_coeff floors or minimum up / down times; a min_load_efficiency unit that is more efficient at min load than at full load (efficiency_at_min_load above efficiency) then runs at its full-load efficiency. integers_ramps_min_limits: integers, no ramps and no min limits. Under the integers levels, a unit or connection whose online variables nothing in the solve still uses (no start-up cost, min_load, capacity_min_coeff floor, minimum up / down time, min_load_efficiency curve, piecewise_linear curve whose efficiency rises from its first point, constraint_online_coeff in a user constraint, reserve, inertia or ramp limit left) has none, as with startup_method no_startup; the run log names them. online: everything of integers_min_limits, and no online variables: no start-up costs, user constraints that count units online are left out whole, min_load_efficiency and piecewise_linear units run at their full-load efficiency (the same fuel at full output; at part load less or more fuel than with their curve), and ramp limits apply to the capacity. Reserves are then limited by built capacity, not online capacity, and inertia is counted from flows. online_ramps: online, and no ramp limits or ramp costs. Never adds detail.",
        "[choice] Detail of units and connections that this solve leaves out, to make it faster (typically an investment solve). Never adds detail.\n"
        "\n"
        "- none (default): all detail.\n"
        "- integers: startup_method integer and integer_fix_in_uc are solved as continuous and exclusive_mip connections behave as regular.\n"
        "- integers_ramps: integers, and no ramp limits or ramp costs.\n"
        "- integers_min_limits: integers, and no min_load, capacity_min_coeff floors or minimum up / down times; a min_load_efficiency unit that is more efficient at min load than at full load (efficiency_at_min_load above efficiency) then runs at its full-load efficiency.\n"
        "- integers_ramps_min_limits: integers, no ramps and no min limits.\n"
        "- online: everything of integers_min_limits, and no online variables: no start-up costs, user constraints that count units online are left out whole, min_load_efficiency and piecewise_linear units run at their full-load efficiency (the same fuel at full output; at part load less or more fuel than with their curve), and ramp limits apply to the capacity. Reserves are then limited by built capacity, not online capacity, and inertia is counted from flows.\n"
        "- online_ramps: online, and no ramp limits or ramp costs.\n"
        "\n"
        "Under the integers levels, a unit or connection whose online variables nothing in the solve still uses (no start-up cost, min_load, capacity_min_coeff floor, minimum up / down time, min_load_efficiency curve, piecewise_linear curve whose efficiency rises from its first point, constraint_online_coeff in a user constraint, reserve, inertia or ramp limit left) has none, as with startup_method no_startup; the run log names them."),
    ("solve", "scaling"): (
        "[choice] Numerical scaling of this solve's LP. full (default): FlexTool rescales variables, constraints and costs and sets the solver's scaling. basic: no per-quantity rescaling. solver_only: only the solver's own scaling. off: no scaling at all. Try basic or solver_only if a solve fails numerically. The --scaling run option overrides it.",
        "[choice] Numerical scaling of this solve's LP.\n"
        "\n"
        "- full (default): FlexTool rescales variables, constraints and costs and sets the solver's scaling.\n"
        "- basic: no per-quantity rescaling.\n"
        "- solver_only: only the solver's own scaling.\n"
        "- off: no scaling at all.\n"
        "\n"
        "Try basic or solver_only if a solve fails numerically. The --scaling run option overrides it."),
    ("solve", "solver_arguments"): (
        "[text] Map of solver options (option name -> value), with the solver's own option names (e.g. presolve for HiGHS, Presolve for Gurobi). They apply to whichever solver the solve uses (solver) and are checked against FlexTool's list of that solver's options before the first solve: a name that is not one of its options is refused. They override the same option in the solver's option file (solver_config/<solver>.opt) and solver_mip_gap; the run's flags (e.g. --solver-time-limit) override them.",
        "[text] Map of solver options (option name -> value), with the solver's own option names (e.g. presolve for HiGHS, Presolve for Gurobi).\n"
        "\n"
        "They apply to whichever solver the solve uses (solver) and are checked against FlexTool's list of that solver's options before the first solve: a name that is not one of its options is refused.\n"
        "\n"
        "They override the same option in the solver's option file (solver_config/<solver>.opt) and solver_mip_gap; the run's flags (e.g. --solver-time-limit) override them."),
    ("solve", "stochastic_branches"): (
        "[-] Forecast branches of the solve (map: period, branch, analysis_time, realized → probability weight). Weights are normalised per start time. At most one branch per start time may be realized: yes. That branch is not a weighted forecast; it adds a realization solve over the committed time steps. Without it, the solve reports investments only.",
        "[-] Forecast branches of the solve (map: period, branch, analysis_time, realized → probability weight). Weights are normalised per start time.\n"
        "\n"
        "At most one branch per start time may be realized: yes. That branch is not a weighted forecast; it adds a realization solve over the committed time steps. Without it, the solve reports investments only."),
    ("solve", "timeline_hole_multiplier"): (
        "[-] Multiplier applied to the inverse-step-duration term in nodeBalance_eq and storage-binding constraints across timeline gaps (holes).  Tunes how strongly state differences are penalised across discontinuities in the timeline.  Default 1.0 mirrors the .mod default and matches pre-v44 Python-convention behaviour.",
        "[-] Multiplier applied to the inverse-step-duration term in nodeBalance_eq and storage-binding constraints across timeline gaps (holes).\n"
        "\n"
        "Tunes how strongly state differences are penalised across discontinuities in the timeline. Default 1.0 mirrors the .mod default and matches pre-v44 Python-convention behaviour."),
    ("storage", "age_at_model_start"): (
        "[years] Age of the existing storage capacity at the start of the model. Its end of life is lifetime_technical minus the age from the model start, rounded to a period start by end_of_life_method; with lifetime_method reinvest_automatic the existing storage capacity reaches its end of life (its age less the replacements before the model start) and is then replaced. Only for a constant number_of_existing_storages: with a per-period number_of_existing_storages the age is not used (a warning). Give age_at_model_start or build_year, not both. No value: new at the model start. Constant, 0 or more.",
        "[years] Age of the existing storage capacity at the start of the model. No value: new at the model start.\n"
        "\n"
        "Its end of life is lifetime_technical minus the age from the model start, rounded to a period start by end_of_life_method.\n"
        "\n"
        "With lifetime_method reinvest_automatic the existing storage capacity reaches its end of life (its age less the replacements before the model start) and is then replaced.\n"
        "\n"
        "Only for a constant number_of_existing_storages: with a per-period number_of_existing_storages the age is not used (a warning). Give age_at_model_start or build_year, not both.\n"
        "\n"
        "Constant, 0 or more."),
    ("storage", "availability"): (
        "[-] e.g. 0.9 means 90%. Availability of the flow (power) capacity in each step. A built-in storage's flow limits use availability x the flow capacity (round_trip_combined_limit: charge + discharge together at most that; the other methods: each direction), and its charge and discharge profiles are shares of it; node_is_the_storage flows through its units and connections, which have their own availability. It does not limit the energy capacity: stored energy stays stored while the storage cannot charge or discharge. It also scales the state profiles (storage__profile with profile_target state: a share of the energy capacity x availability). Constant, period, time or period+time; stochastic time for node_is_the_storage only (a built-in storage's flow capacity takes none).",
        "[-] e.g. 0.9 means 90%. Availability of the flow (power) capacity in each step.\n"
        "\n"
        "- Built-in storage: its flow limits use availability x the flow capacity (round_trip_combined_limit: charge + discharge together at most that; the other methods: each direction), and its charge and discharge profiles are shares of it.\n"
        "- node_is_the_storage: flows through its units and connections, which have their own availability.\n"
        "- State profiles: it also scales them (storage__profile with profile_target state: a share of the energy capacity x availability).\n"
        "\n"
        "It does not limit the energy capacity: stored energy stays stored while the storage cannot charge or discharge.\n"
        "\n"
        "Constant, period, time or period+time; stochastic time for node_is_the_storage only (a built-in storage's flow capacity takes none)."),
    ("storage", "build_year"): (
        "[year] Calendar year the existing storage capacity was built: its age at the model start is model.start_year minus build_year. Needs model.start_year and must not be after it. Not with age_at_model_start. Only for a constant number_of_existing_storages: with a per-period number_of_existing_storages it is not used (a warning). Constant.",
        "[year] Calendar year the existing storage capacity was built: its age at the model start is model.start_year minus build_year.\n"
        "\n"
        "- Needs model.start_year and must not be after it.\n"
        "- Not with age_at_model_start.\n"
        "- Only for a constant number_of_existing_storages: with a per-period number_of_existing_storages it is not used (a warning).\n"
        "\n"
        "Constant."),
    ("storage", "constraint_energy_capacity_coeff"): (
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient). Puts the storage capacity in service in each period on the left side of the user constraint (existing plus investments still in service minus retirements). Coefficient per MWh. Capacity in construction is not included.",
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient). Puts the storage capacity in service in each period on the left side of the user constraint.\n"
        "\n"
        "The capacity in service is existing plus investments still in service minus retirements. Capacity in construction is not included. Coefficient per MWh."),
    ("storage", "constraint_energy_cumulative_pre_built_capacity_coeff"): (
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity in service at the start of each period on the left side of the user constraint. This is existing capacity plus capacity that came online in earlier periods, minus earlier retirements. Capacity coming online in the period itself is in the invested term. Coefficient per MWh.",
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity in service at the start of each period on the left side of the user constraint.\n"
        "\n"
        "This is existing capacity plus capacity that came online in earlier periods, minus earlier retirements. Capacity coming online in the period itself is in the invested term. Coefficient per MWh."),
    ("storage", "constraint_energy_in_construction_capacity_coeff"): (
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient). Puts the storage capacity in construction in each period on the left side of the user constraint. Capacity is in construction from the period of the investment decision until it comes online. It is zero without a construction lead time. Coefficient per MWh.",
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient). Puts the storage capacity in construction in each period on the left side of the user constraint.\n"
        "\n"
        "Capacity is in construction from the period of the investment decision until it comes online. It is zero without a construction lead time. Coefficient per MWh."),
    ("storage", "constraint_energy_invested_capacity_coeff"): (
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity that comes online in each period on the left side of the user constraint. Without a construction lead time, this is the capacity invested in that period. Coefficient per MWh.",
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity that comes online in each period on the left side of the user constraint.\n"
        "\n"
        "Without a construction lead time, this is the capacity invested in that period. Coefficient per MWh."),
    ("storage", "constraint_state_coeff"): (
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient) to represent the participation of the storage state in user-defined constraints. [state x coefficient] will be on the left side of the equation.",
        "[unit of the constraint per MWh] A map of coefficients (Index: constraint name, value: coefficient) to represent the participation of the storage state in user-defined constraints.\n"
        "\n"
        "[state x coefficient] will be on the left side of the equation."),
    ("storage", "construction_lead_time"): (
        "[years] Time from the investment decision until the storage capacity starts to operate. The start is rounded to the start of a period (see construction_lead_time_method). Investments whose rounded start is after the end of the solve or the model horizon are not offered, with a warning. Constant or period. Default 0.",
        "[years] Time from the investment decision until the storage capacity starts to operate.\n"
        "\n"
        "The start is rounded to the start of a period (see construction_lead_time_method). Investments whose rounded start is after the end of the solve or the model horizon are not offered, with a warning.\n"
        "\n"
        "Constant or period. Default 0."),
    ("storage", "construction_lead_time_method"): (
        "[choice] How the start of operation (decision year plus construction_lead_time) is rounded to the start of a period. immediate: no lead time, the storage capacity operates from the decision period. closest_seam: the nearest period start; a tie goes to the later one. previous_seam: the period start before. next_seam: the period start after. Without a value: immediate when there is no lead time, else closest_seam.",
        "[choice] How the start of operation (decision year plus construction_lead_time) is rounded to the start of a period.\n"
        "\n"
        "- immediate: no lead time, the storage capacity operates from the decision period.\n"
        "- closest_seam: the nearest period start; a tie goes to the later one.\n"
        "- previous_seam: the period start before.\n"
        "- next_seam: the period start after.\n"
        "\n"
        "Without a value: immediate when there is no lead time, else closest_seam."),
    ("storage", "cumulative_min_capacity"): (
        "[MWh] Minimum cumulative capacity (considers existing, invested and retired capacity). Constant or period. 0 or -inf means no minimum in that period.",
        "[MWh] Minimum cumulative capacity (considers existing, invested and retired capacity).\n"
        "\n"
        "0 or -inf means no minimum in that period. Constant or period."),
    ("storage", "discount_rate"): (
        "[-] e.g. 0.05 means 5% per year. Discount rate for investments (WACC). Reflects the financing cost and risk premium for this technology. In the same terms as the cost inputs: a real rate for inputs in real prices, a nominal rate for nominal inputs. Not the model's social_discount_rate, which weighs costs over time. Used to annualize investment costs over the payback time, sized so that the yearly payments are worth the invest cost at this rate when the capacity starts to operate: annuity = invest cost x r / (1 - (1 + r)^-payback_time) x (1 + r)^(discount_offset_investment - 1). 0 gives the straight-line annuity invest cost / payback_time. No value means 0.05. Must be 0 or above. Constant or period.",
        "[-] e.g. 0.05 means 5% per year. Discount rate for investments (WACC). Reflects the financing cost and risk premium for this technology.\n"
        "\n"
        "In the same terms as the cost inputs: a real rate for inputs in real prices, a nominal rate for nominal inputs. Not the model's social_discount_rate, which weighs costs over time.\n"
        "\n"
        "Used to annualize investment costs over the payback time, sized so that the yearly payments are worth the invest cost at this rate when the capacity starts to operate: annuity = invest cost x r / (1 - (1 + r)^-payback_time) x (1 + r)^(discount_offset_investment - 1). 0 gives the straight-line annuity invest cost / payback_time.\n"
        "\n"
        "No value means 0.05. Must be 0 or above. Constant or period."),
    ("storage", "end_of_life_method"): (
        "[choice] How the end of life of storage capacity (start of operation plus lifetime_technical; existing storage capacity: lifetime_technical minus its age, from the model start) is rounded to a period start. closest_seam (default): the nearer start, a tie goes to the later one. next_seam: the start at or after it (operates to the end of the period its life ends in; the rounding of FlexTool 4.5 and earlier). previous_seam: the start at or before it (gone for that whole period; for capacity-adequacy studies, which must not count capacity past its life). The yearly investment cost is paid for each year in service. An end of life after the model horizon keeps the storage capacity to the end. Used with every lifetime_method (with reinvest_automatic it sets when each plant is replaced).",
        "[choice] How the end of life of storage capacity (start of operation plus lifetime_technical; existing storage capacity: lifetime_technical minus its age, from the model start) is rounded to a period start.\n"
        "\n"
        "- closest_seam (default): the nearer start, a tie goes to the later one.\n"
        "- next_seam: the start at or after it (operates to the end of the period its life ends in; the rounding of FlexTool 4.5 and earlier).\n"
        "- previous_seam: the start at or before it (gone for that whole period; for capacity-adequacy studies, which must not count capacity past its life).\n"
        "\n"
        "The yearly investment cost is paid for each year in service. An end of life after the model horizon keeps the storage capacity to the end. Used with every lifetime_method (with reinvest_automatic it sets when each plant is replaced)."),
    ("storage", "invest_cost_energy"): (
        "[CUR/kWh] Overnight investment cost of new energy capacity of the storage. It is annualized over payback_time with discount_rate; with lifetime_method reinvest_choice or no_reinvestment that annuity is spread evenly over lifetime_technical and paid for each year the storage capacity is in service (with reinvest_automatic: each replacement at the invest_cost_energy of the period it comes online, for its years in service). Construction time costs with their interest must be included here. Constant or period: the value of the period when the storage capacity is built (comes online) is used. A built-in storage's flow capacity has its own invest cost (invest_cost_flow); tie_energy_power_ratio_method, else the invest costs given, decides whether the parts are invested together.",
        "[CUR/kWh] Overnight investment cost of new energy capacity of the storage. Construction time costs with their interest must be included here.\n"
        "\n"
        "It is annualized over payback_time with discount_rate.\n"
        "\n"
        "- lifetime_method reinvest_choice or no_reinvestment: that annuity is spread evenly over lifetime_technical and paid for each year the storage capacity is in service.\n"
        "- reinvest_automatic: each replacement at the invest_cost_energy of the period it comes online, for its years in service.\n"
        "\n"
        "A built-in storage's flow capacity has its own invest cost (invest_cost_flow); tie_energy_power_ratio_method, else the invest costs given, decides whether the parts are invested together.\n"
        "\n"
        "Constant or period: the value of the period when the storage capacity is built (comes online) is used."),
    ("storage", "invest_cost_flow"): (
        "[CUR/kW] Overnight investment cost of new flow capacity (built-in), on top of invest_cost_energy. With only one of the two invest costs, energy and flow are invested together; with both, separately (unless tie_energy_power_ratio_method says otherwise). Constant or period.",
        "[CUR/kW] Overnight investment cost of new flow capacity (built-in), on top of invest_cost_energy.\n"
        "\n"
        "With only one of the two invest costs, energy and flow are invested together; with both, separately (unless tie_energy_power_ratio_method says otherwise).\n"
        "\n"
        "Constant or period."),
    ("storage", "invest_max_period"): (
        "[MWh] Largest allowed storage capacity coming online in each period. Existing capacity and retirements do not change it. With a construction lead time, the investment is decided earlier. Constant or period. inf means no limit in that period.",
        "[MWh] Largest allowed storage capacity coming online in each period.\n"
        "\n"
        "Existing capacity and retirements do not change it. With a construction lead time, the investment is decided earlier. inf means no limit in that period.\n"
        "\n"
        "Constant or period."),
    ("storage", "invest_max_total"): (
        "[MWh] Largest allowed total investment over all solves. Every investment decision counts, also reinvestments and investments that are no longer in service. Retirements and existing capacity do not reduce it. To limit the capacity in service, use cumulative_max_capacity. Constant.",
        "[MWh] Largest allowed total investment over all solves.\n"
        "\n"
        "Every investment decision counts, also reinvestments and investments that are no longer in service. Retirements and existing capacity do not reduce it. To limit the capacity in service, use cumulative_max_capacity.\n"
        "\n"
        "Constant."),
    ("storage", "invest_min_period"): (
        "[MWh] Smallest required storage capacity coming online in each period. Existing capacity and retirements do not change it. With a construction lead time, the investment is decided earlier. Constant or period. 0 or -inf means no minimum in that period.",
        "[MWh] Smallest required storage capacity coming online in each period.\n"
        "\n"
        "Existing capacity and retirements do not change it. With a construction lead time, the investment is decided earlier.\n"
        "\n"
        "Constant or period. 0 or -inf means no minimum in that period."),
    ("storage", "invest_min_total"): (
        "[MWh] Smallest required total investment over all solves. Every investment decision counts, also reinvestments and investments that are no longer in service. Retirements and existing capacity do not reduce it. To limit the capacity in service, use cumulative_max_capacity. Constant.",
        "[MWh] Smallest required total investment over all solves.\n"
        "\n"
        "Every investment decision counts, also reinvestments and investments that are no longer in service. Retirements and existing capacity do not reduce it. To limit the capacity in service, use cumulative_max_capacity.\n"
        "\n"
        "Constant."),
    ("storage", "life_extension_cost"): (
        "[CUR/kWh] One-off cost of keeping storage capacity in service for life_extension_years beyond the end of its lifetime_technical, paid when the extension starts: at the end of life (rounded by end_of_life_method). The model decides how much of the storage capacity still in service at its end of life to extend, at most all of it; no invest_method is needed, but the period the extension starts in must be an invest_period of the solve. The extension is priced as a plant of its own: life_extension_cost plus the net_salvage_value the capacity would have received at its end of life (given up: it stays in the plant), financed at discount_rate over life_extension_years, less the net_salvage_value received at the extended end of life, paid as a level yearly cost for each year in service, with the fixed_cost of each year. With lifetime_method reinvest_choice it competes with new capacity; with no_reinvestment it is the only way to keep the capacity after its end of life. Not with reinvest_automatic, whose capacity is replaced at its end of life (an input error). An extension is never extended again. Extended capacity can be retired when invest_method allows retirement, and counts as capacity, not as investment, in the investment limits. Give both life_extension_cost and life_extension_years, or neither. Constant or period: the value of the period the extension starts in is used.",
        "[CUR/kWh] One-off cost of keeping storage capacity in service for life_extension_years beyond the end of its lifetime_technical, paid when the extension starts: at the end of life (rounded by end_of_life_method).\n"
        "\n"
        "The model decides how much of the storage capacity still in service at its end of life to extend, at most all of it; no invest_method is needed, but the period the extension starts in must be an invest_period of the solve.\n"
        "\n"
        "The extension is priced as a plant of its own: life_extension_cost plus the net_salvage_value the capacity would have received at its end of life (given up: it stays in the plant), financed at discount_rate over life_extension_years, less the net_salvage_value received at the extended end of life, paid as a level yearly cost for each year in service, with the fixed_cost of each year.\n"
        "\n"
        "- lifetime_method reinvest_choice: it competes with new capacity.\n"
        "- no_reinvestment: it is the only way to keep the capacity after its end of life.\n"
        "- Not with reinvest_automatic, whose capacity is replaced at its end of life (an input error).\n"
        "\n"
        "An extension is never extended again. Extended capacity can be retired when invest_method allows retirement, and counts as capacity, not as investment, in the investment limits. Give both life_extension_cost and life_extension_years, or neither.\n"
        "\n"
        "Constant or period: the value of the period the extension starts in is used."),
    ("storage", "life_extension_years"): (
        "[years] How long storage capacity can be kept in service beyond the end of its lifetime_technical for life_extension_cost (see there): the extended end of life is the end of life plus life_extension_years, rounded by end_of_life_method; the extension is financed over these years at discount_rate. Give both life_extension_cost and life_extension_years, or neither. Must be above 0. Constant or period: the value of the period the extension starts in is used.",
        "[years] How long storage capacity can be kept in service beyond the end of its lifetime_technical for life_extension_cost (see there).\n"
        "\n"
        "The extended end of life is the end of life plus life_extension_years, rounded by end_of_life_method; the extension is financed over these years at discount_rate. Give both life_extension_cost and life_extension_years, or neither. Must be above 0.\n"
        "\n"
        "Constant or period: the value of the period the extension starts in is used."),
    ("storage", "lifetime_method"): (
        "[choice] What happens when capacity reaches the end of its lifetime_technical. reinvest_automatic: the plant is replaced, without a model choice, by a plant at the invest costs (invest_cost_energy and a built-in storage's invest_cost_flow), discount_rate, payback_time, lifetime_technical and net_salvage_value of the period the replacement comes online, and so on to the end of the model horizon (a constant number_of_existing_storages too, free without an invest cost); each plant pays its own level yearly cost for its years in service, and retiring the capacity avoids the replacements still to come. reinvest_choice (default): the capacity retires at the end of its lifetime_technical and the model decides how much new capacity to build. no_reinvestment: the capacity retires at the end of its lifetime_technical; investment is possible only during the first technical lifetime from the model start, and the capacity is not rebuilt. The investment cost of a plant is paid as a level yearly cost of its lifetime_technical (the annuity over payback_time spread over it, its net_salvage_value netted in) for each year it is in service. Without lifetime_technical the capacity never reaches an end of life, whatever the method. A per-period number_of_existing_storages is a schedule that no method ends or replaces: the method applies to the rest.",
        "[choice] What happens when capacity reaches the end of its lifetime_technical.\n"
        "\n"
        "- reinvest_automatic: the plant is replaced, without a model choice, by a plant at the invest costs (invest_cost_energy and a built-in storage's invest_cost_flow), discount_rate, payback_time, lifetime_technical and net_salvage_value of the period the replacement comes online, and so on to the end of the model horizon (a constant number_of_existing_storages too, free without an invest cost); each plant pays its own level yearly cost for its years in service, and retiring the capacity avoids the replacements still to come.\n"
        "- reinvest_choice (default): the capacity retires at the end of its lifetime_technical and the model decides how much new capacity to build.\n"
        "- no_reinvestment: the capacity retires at the end of its lifetime_technical; investment is possible only during the first technical lifetime from the model start, and the capacity is not rebuilt.\n"
        "\n"
        "The investment cost of a plant is paid as a level yearly cost of its lifetime_technical (the annuity over payback_time spread over it, its net_salvage_value netted in) for each year it is in service.\n"
        "\n"
        "Without lifetime_technical the capacity never reaches an end of life, whatever the method. A per-period number_of_existing_storages is a schedule that no method ends or replaces: the method applies to the rest."),
    ("storage", "lifetime_technical"): (
        "[years] Technical lifetime: how long the storage capacity operates. It starts when the storage capacity starts to operate: with a construction lead time, after the construction. Its end is rounded to a period start by end_of_life_method; for a constant number_of_existing_storages it counts from the model start minus age_at_model_start (or model.start_year - build_year). A per-period number_of_existing_storages is a schedule that it never ends. What happens at its end depends on lifetime_method: reinvest_automatic replaces the storage capacity (to the end of the model horizon), reinvest_choice retires it, no_reinvestment retires it and allows investment only during the first technical lifetime from the model start. Without payback_time, the invest costs (invest_cost_energy and a built-in storage's invest_cost_flow) are annualized over it. Required when the storage invests or retires with a cost (an invest cost, net_salvage_value) and has no payback_time. Without it the capacity never reaches an end of life, whatever lifetime_method. Constant or period: the value of the period when the storage capacity comes online is used, for existing storage capacity that of the first period. A built-in storage's flow capacity has the same lifetime (one lifecycle for the whole storage).",
        "[years] Technical lifetime: how long the storage capacity operates. It starts when the storage capacity starts to operate: with a construction lead time, after the construction.\n"
        "\n"
        "Its end is rounded to a period start by end_of_life_method; for a constant number_of_existing_storages it counts from the model start minus age_at_model_start (or model.start_year - build_year). A per-period number_of_existing_storages is a schedule that it never ends. What happens at its end depends on lifetime_method:\n"
        "\n"
        "- reinvest_automatic: replaces the storage capacity (to the end of the model horizon).\n"
        "- reinvest_choice: retires it.\n"
        "- no_reinvestment: retires it and allows investment only during the first technical lifetime from the model start.\n"
        "\n"
        "Without payback_time, the invest costs (invest_cost_energy and a built-in storage's invest_cost_flow) are annualized over it. Required when the storage invests or retires with a cost (an invest cost, net_salvage_value) and has no payback_time. Without it the capacity never reaches an end of life, whatever lifetime_method. A built-in storage's flow capacity has the same lifetime (one lifecycle for the whole storage).\n"
        "\n"
        "Constant or period: the value of the period when the storage capacity comes online is used, for existing storage capacity that of the first period."),
    ("storage", "net_salvage_value"): (
        "[CUR/kWh] Net salvage value: scrap value minus decommissioning cost, negative when decommissioning costs more than the scrap is worth. A retirement of existing capacity receives it in full at the start of the retirement period (the investment in existing capacity is sunk); a per-period number_of_existing_storages is a schedule without a salvage value. The value at the end of life is a level yearly credit over the lifetime at discount_rate (with reinvest_automatic for each plant of the chain; a replacement without an invest_cost keeps it): it lowers the yearly cost of new storage capacity, existing storage capacity holds it over its service years, and a retirement gives the credits back. Constant or period: the value of the period the salvage happens in, after the last period the last value.",
        "[CUR/kWh] Net salvage value: scrap value minus decommissioning cost, negative when decommissioning costs more than the scrap is worth.\n"
        "\n"
        "- Retirement of existing capacity: receives it in full at the start of the retirement period (the investment in existing capacity is sunk).\n"
        "- A per-period number_of_existing_storages is a schedule without a salvage value.\n"
        "- End of life: the value is a level yearly credit over the lifetime at discount_rate (with reinvest_automatic for each plant of the chain; a replacement without an invest_cost keeps it); it lowers the yearly cost of new storage capacity, existing storage capacity holds it over its service years, and a retirement gives the credits back.\n"
        "\n"
        "Constant or period: the value of the period the salvage happens in, after the last period the last value."),
    ("storage", "number_of_existing_storages"): (
        "[count] Number of existing units of the storage: the existing capacity is number_of_existing_storages x unit_size_energy. Default 0. Constant or period. A constant is the count at the model start: the storage capacity ends at the end of its life (lifetime_technical minus its age, from age_at_model_start or build_year, rounded by end_of_life_method; with lifetime_method reinvest_automatic it is then replaced). A period map is the count of each period, a schedule: lifetime and age never end it, it is never replaced and has no salvage value, and it must give every period of each solve. A built-in storage's flow capacity follows the same count.",
        "[count] Number of existing units of the storage: the existing capacity is number_of_existing_storages x unit_size_energy. Default 0.\n"
        "\n"
        "- A constant is the count at the model start: the storage capacity ends at the end of its life (lifetime_technical minus its age, from age_at_model_start or build_year, rounded by end_of_life_method; with lifetime_method reinvest_automatic it is then replaced).\n"
        "- A period map is the count of each period, a schedule: lifetime and age never end it, it is never replaced and has no salvage value, and it must give every period of each solve.\n"
        "\n"
        "A built-in storage's flow capacity follows the same count.\n"
        "\n"
        "Constant or period."),
    ("storage", "payback_time"): (
        "[years] Years over which the invest costs (invest_cost_energy and a built-in storage's invest_cost_flow) are annualized with discount_rate (the annuity factor): with discount_rate it sets the size of the yearly investment cost. With lifetime_method reinvest_choice or no_reinvestment the present value of the annuity (discounted at the model social_discount_rate) is spread evenly over lifetime_technical and paid for each year the capacity is in service: with discount_rate equal to social_discount_rate payback_time changes nothing (a whole number of years), below it a shorter payback_time costs more. With reinvest_automatic each plant (the first one and each replacement) is priced the same way, at the values of the period it comes online. No value: lifetime_technical. Must be above 0. Constant or period: the value of the period when the storage capacity comes online is used.",
        "[years] Years over which the invest costs (invest_cost_energy and a built-in storage's invest_cost_flow) are annualized with discount_rate (the annuity factor).\n"
        "\n"
        "With discount_rate it sets the size of the yearly investment cost. No value: lifetime_technical. Must be above 0.\n"
        "\n"
        "- lifetime_method reinvest_choice or no_reinvestment: the present value of the annuity (discounted at the model social_discount_rate) is spread evenly over lifetime_technical and paid for each year the capacity is in service; with discount_rate equal to social_discount_rate payback_time changes nothing (a whole number of years), below it a shorter payback_time costs more.\n"
        "- reinvest_automatic: each plant (the first one and each replacement) is priced the same way, at the values of the period it comes online.\n"
        "\n"
        "Constant or period: the value of the period when the storage capacity comes online is used."),
    ("storage", "retire_min_period"): (
        "[MWh] Smallest required retirement of storage capacity in each period. Counts only what is retired in that period; existing capacity and investments do not change it. Constant or period. 0 or -inf means no minimum in that period.",
        "[MWh] Smallest required retirement of storage capacity in each period.\n"
        "\n"
        "Counts only what is retired in that period; existing capacity and investments do not change it.\n"
        "\n"
        "Constant or period. 0 or -inf means no minimum in that period."),
    ("storage", "self_discharge_loss"): (
        "[-] e.g. 0.01 means 1% per hour. Loss of stored energy over time: the content shrinks by the factor 1/(1 + loss) every hour (with 0.01, by about 0.99% per hour), decaying continuously at ln(1 + loss) per hour. Constant, period, time or period+time.",
        "[-] e.g. 0.01 means 1% per hour. Loss of stored energy over time.\n"
        "\n"
        "The content shrinks by the factor 1/(1 + loss) every hour (with 0.01, by about 0.99% per hour), decaying continuously at ln(1 + loss) per hour.\n"
        "\n"
        "Constant, period, time or period+time."),
    ("storage", "storage_binding_method"): (
        "[choice] How the storage state is kept over discontinuous timelines and from roll to roll. 'bind_within_timeblock' cycles the state within each timeblock; 'bind_within_period' cycles within each FlexTool period (blocks chain inside the period); 'bind_within_solve' cycles over the whole solve; 'bind_forward_only' (default) chains the state forward with no closure (where the solve chooses the start, the model ends at least at it). 'bind_within_solve_blended_weights', 'bind_within_period_blended_weights' and 'bind_forward_only_blended_weights' are the representative-period variants: the cycle or chain runs on the base-period chain of the chronological level, where storage_state_start, storage_state_end and use_reference_value act; in a solve whose timesets have no representative_period_weights a blended method is used as its plain variant. 'bind_intraperiod_blocks' is an aggregation method: the state is held constant within each block, the block-total flow is balanced and the blocks of a period loop. In a rolling_window solve without representative periods a cycle is closed over the rolls: a roll that starts inside the solve or period continues it from the level realised by the previous roll and ends its part at least at that level, and the roll(s) holding its end end it at the level it started from; such a solve uses bind_within_timeblock as bind_within_period and needs a continuous timeline (a period with several timeblocks is a configuration error). A rolling solve on representative periods is a configuration error, and so is bind_forward_only (also the default), bind_within_solve, bind_within_period or bind_intraperiod_blocks in a solve on representative periods (use a blended method or bind_within_timeblock). storage_start_end_method fixes the start and the end of the whole model.",
        "[choice] How the storage state is kept over discontinuous timelines and from roll to roll.\n"
        "\n"
        "- bind_within_timeblock: cycles the state within each timeblock.\n"
        "- bind_within_period: cycles within each FlexTool period (blocks chain inside the period).\n"
        "- bind_within_solve: cycles over the whole solve.\n"
        "- bind_forward_only (default): chains the state forward with no closure (where the solve chooses the start, the model ends at least at it).\n"
        "- bind_within_solve_blended_weights, bind_within_period_blended_weights and bind_forward_only_blended_weights: the representative-period variants; the cycle or chain runs on the base-period chain of the chronological level, where storage_state_start, storage_state_end and use_reference_value act; in a solve whose timesets have no representative_period_weights a blended method is used as its plain variant.\n"
        "- bind_intraperiod_blocks: an aggregation method; the state is held constant within each block, the block-total flow is balanced and the blocks of a period loop.\n"
        "\n"
        "In a rolling_window solve without representative periods a cycle is closed over the rolls: a roll that starts inside the solve or period continues it from the level realised by the previous roll and ends its part at least at that level, and the roll(s) holding its end end it at the level it started from; such a solve uses bind_within_timeblock as bind_within_period and needs a continuous timeline (a period with several timeblocks is a configuration error).\n"
        "\n"
        "A rolling solve on representative periods is a configuration error, and so is bind_forward_only (also the default), bind_within_solve, bind_within_period or bind_intraperiod_blocks in a solve on representative periods (use a blended method or bind_within_timeblock).\n"
        "\n"
        "storage_start_end_method fixes the start and the end of the whole model."),
    ("storage", "storage_nested_method"): (
        "[choice] Used in nested solve sequences: how this storage follows the plan that the upper-level solve hands to the lower-level solves it contains (for the periods of its plans_to_lower_solve_periods). fix_nothing (default): not at all. fix_quantity: the lower solve's state at the end of its horizon is the upper level at that moment (interpolated inside an upper step). follow_quantity: at least the planned level; each MWh below it at a horizon end costs storage_nested_shortfall_penalty, and the level is never below the plan at the end of the model (and at each period end for storages bound over periods). fix_usage: the lower solve's net use of the storage is at most the upper solve's, counted from the start of the period (less what its earlier rolls used; an upper step that the horizon cuts counts pro rata). fix_price: the lower solve values its end state at the upper solve's price; requires storage_state_reference_price. A lower solve whose end is fixed this way starts from the upper solve's planned level where neither a realised level nor fix_start applies, and also over a realised level where the upper solve's plan restarts (fix_quantity, follow_quantity, fix_usage): at the start of a period for bind_within_period, at the start of the upper solve for bind_within_solve in a rolling solve. From a solve with representative periods, fix_quantity and follow_quantity follow the plan of a storage with a *_blended_weights storage_binding_method.",
        "[choice] Used in nested solve sequences: how this storage follows the plan that the upper-level solve hands to the lower-level solves it contains (for the periods of its plans_to_lower_solve_periods).\n"
        "\n"
        "- fix_nothing (default): not at all.\n"
        "- fix_quantity: the lower solve's state at the end of its horizon is the upper level at that moment (interpolated inside an upper step).\n"
        "- follow_quantity: at least the planned level; each MWh below it at a horizon end costs storage_nested_shortfall_penalty, and the level is never below the plan at the end of the model (and at each period end for storages bound over periods).\n"
        "- fix_usage: the lower solve's net use of the storage is at most the upper solve's, counted from the start of the period (less what its earlier rolls used; an upper step that the horizon cuts counts pro rata).\n"
        "- fix_price: the lower solve values its end state at the upper solve's price; requires storage_state_reference_price.\n"
        "\n"
        "A lower solve whose end is fixed this way starts from the upper solve's planned level where neither a realised level nor fix_start applies, and also over a realised level where the upper solve's plan restarts (fix_quantity, follow_quantity, fix_usage): at the start of a period for bind_within_period, at the start of the upper solve for bind_within_solve in a rolling solve.\n"
        "\n"
        "From a solve with representative periods, fix_quantity and follow_quantity follow the plan of a storage with a *_blended_weights storage_binding_method."),
    ("storage", "storage_solve_horizon_method"): (
        "[choice] Choice how to treat storage state at the end of time horizon of each solve. 'free' lets the model choose the end state. 'use_reference_value' forces the end state to the specific value set in 'storage_state_reference_value'. 'use_reference_price' gives the storage state a price in the objective function based on the 'storage_state_reference_price'. ",
        "[choice] Choice how to treat storage state at the end of time horizon of each solve.\n"
        "\n"
        "- free: lets the model choose the end state.\n"
        "- use_reference_value: forces the end state to the specific value set in storage_state_reference_value.\n"
        "- use_reference_price: gives the storage state a price in the objective function based on the storage_state_reference_price."),
    ("storage", "storage_start_end_method"): (
        "[choice] Whether the storage state is fixed at the start and/or end of the whole model. fix_nothing (default): not fixed. fix_start, fix_end and fix_start_end use storage_state_start and storage_state_end, which must then have a value.",
        "[choice] Whether the storage state is fixed at the start and/or end of the whole model.\n"
        "\n"
        "- fix_nothing (default): not fixed.\n"
        "- fix_start, fix_end and fix_start_end: use storage_state_start and storage_state_end, which must then have a value."),
    ("storage", "storage_state_reference_value"): (
        "[-] 0-1, share of the storage capacity. Relative state of storage at then end of each solve (can be overwritten in the next solve).  Requires 'use_reference_value' in 'storage_solve_horizon_method' (without it the value is not used, note W-0319). Constant, period, time or period+time.",
        "[-] 0-1, share of the storage capacity. Relative state of storage at the end of each solve (can be overwritten in the next solve).\n"
        "\n"
        "Requires use_reference_value in storage_solve_horizon_method (without it the value is not used, note W-0319), except that it is also the baseline of storage_max_advance_time and storage_max_delay_time (constant or period there).\n"
        "\n"
        "Constant, period, time or period+time."),
    ("storage__profile", "profile_method"): (
        "[choice] Choice of profile method (upper_limit, lower_limit, fixed). Negative values also possible.\n",
        "[choice] Choice of profile method (upper_limit, lower_limit, fixed). Negative values also possible."),
    ("timeset", "representative_period_weights"): (
        "[-] Representative-period weighting map (rank-2 nested Map: base period start timestep -> representative period start timestep -> weight).  Created by the representative-periods preprocess tool; declares how much each representative period stands in for each base period.  Its presence enables RP-aware storage-binding ('*_blended_weights'); its absence silently downgrades those methods to the non-RP behaviour.  Mutually exclusive with 'timeset_weights' on the same timeset. The forecast branches of a stochastic solve use the representative periods of their period.",
        "[-] Representative-period weighting map (rank-2 nested Map: base period start timestep -> representative period start timestep -> weight). Declares how much each representative period stands in for each base period.\n"
        "\n"
        "Created by the representative-periods preprocess tool. Its presence enables RP-aware storage-binding ('*_blended_weights'); its absence silently downgrades those methods to the non-RP behaviour. Mutually exclusive with 'timeset_weights' on the same timeset. The forecast branches of a stochastic solve use the representative periods of their period."),
    ("timeset", "timeset_duration"): (
        "[count of time steps] Index: name of the timestep that starts the timeset, value: duration of the block in timesteps. Defines the *selection*: which timesteps are in the solve and how many (this sets 'hours_in_solve'). Representativeness - each timestep's share of the year - is set separately by 'timeset_weights'.",
        "[count of time steps] Index: name of the timestep that starts the timeset, value: duration of the block in timesteps.\n"
        "\n"
        "Defines the selection: which timesteps are in the solve and how many (this sets 'hours_in_solve'). Representativeness (each timestep's share of the year) is set separately by 'timeset_weights'."),
    ("unit", "age_at_model_start"): (
        "[years] Age of the existing capacity at the start of the model. Its end of life is lifetime_technical minus the age from the model start, rounded to a period start by end_of_life_method; with lifetime_method reinvest_automatic the existing capacity reaches its end of life (its age less the replacements before the model start) and is then replaced. Only for a constant existing: with a per-period existing the age is not used (a warning). Give age_at_model_start or build_year, not both. No value: new at the model start. Constant, 0 or more.",
        "[years] Age of the existing capacity at the start of the model. No value: new at the model start.\n"
        "\n"
        "Its end of life is lifetime_technical minus the age from the model start, rounded to a period start by end_of_life_method.\n"
        "\n"
        "With lifetime_method reinvest_automatic the existing capacity reaches its end of life (its age less the replacements before the model start) and is then replaced.\n"
        "\n"
        "Only for a constant existing: with a per-period existing the age is not used (a warning). Give age_at_model_start or build_year, not both.\n"
        "\n"
        "Constant, 0 or more."),
    ("unit", "constraint_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the unit's capacity in service in each period on the left side of the user constraint (existing plus investments still in service minus retirements). Coefficient per MW. Capacity in construction is not included.",
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the unit's capacity in service in each period on the left side of the user constraint.\n"
        "\n"
        "Capacity in service is existing plus investments still in service minus retirements. Capacity in construction is not included. Coefficient per MW."),
    ("unit", "constraint_cumulative_pre_built_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity in service at the start of each period on the left side of the user constraint. This is existing capacity plus capacity that came online in earlier periods, minus earlier retirements. Capacity coming online in the period itself is in the invested term. Coefficient per MW.",
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity in service at the start of each period on the left side of the user constraint.\n"
        "\n"
        "This is existing capacity plus capacity that came online in earlier periods, minus earlier retirements. Capacity coming online in the period itself is in the invested term. Coefficient per MW."),
    ("unit", "constraint_in_construction_capacity_coeff"): (
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity in construction in each period on the left side of the user constraint. Capacity is in construction from the period of the investment decision until it comes online. It is zero without a construction lead time. Coefficient per MW.",
        "[unit of the constraint per MW] A map of coefficients (Index: constraint name, value: coefficient). Puts the capacity in construction in each period on the left side of the user constraint.\n"
        "\n"
        "Capacity is in construction from the period of the investment decision until it comes online. It is zero without a construction lead time. Coefficient per MW."),
    ("unit", "constraint_online_coeff"): (
        "[unit of the constraint per unit online] A map of coefficients (Index: constraint name, value: coefficient). Puts the number of units online in each time step on the left side of the user constraint. One unit is virtual_unitsize; without it, the largest existing capacity, else 1000 MW (set virtual_unitsize when the capacity is invested). Needs online variables (a startup_method other than no_startup, or a minimum_time_method); a coefficient without them is an error. With startup_method linear or linear_fix_in_uc the number is continuous. For MW online, use the unit size (MW per unit) as the coefficient.",
        "[unit of the constraint per unit online] A map of coefficients (Index: constraint name, value: coefficient). Puts the number of units online in each time step on the left side of the user constraint.\n"
        "\n"
        "One unit is virtual_unitsize; without it, the largest existing capacity, else 1000 MW (set virtual_unitsize when the capacity is invested).\n"
        "\n"
        "Needs online variables (a startup_method other than no_startup, or a minimum_time_method); a coefficient without them is an error. With startup_method linear or linear_fix_in_uc the number is continuous. For MW online, use the unit size (MW per unit) as the coefficient."),
    ("unit", "construction_lead_time"): (
        "[years] Time from the investment decision until the capacity starts to operate. The start is rounded to the start of a period (see construction_lead_time_method). Investments whose rounded start is after the end of the solve or the model horizon are not offered, with a warning. Constant or period. Default 0.",
        "[years] Time from the investment decision until the capacity starts to operate.\n"
        "\n"
        "The start is rounded to the start of a period (see construction_lead_time_method). Investments whose rounded start is after the end of the solve or the model horizon are not offered, with a warning.\n"
        "\n"
        "Constant or period. Default 0."),
    ("unit", "construction_lead_time_method"): (
        "[choice] How the start of operation (decision year plus construction_lead_time) is rounded to the start of a period. immediate: no lead time, the capacity operates from the decision period. closest_seam: the nearest period start; a tie goes to the later one. previous_seam: the period start before. next_seam: the period start after. Without a value: immediate when there is no lead time, else closest_seam.",
        "[choice] How the start of operation (decision year plus construction_lead_time) is rounded to the start of a period.\n"
        "\n"
        "- immediate: no lead time, the capacity operates from the decision period.\n"
        "- closest_seam: the nearest period start; a tie goes to the later one.\n"
        "- previous_seam: the period start before.\n"
        "- next_seam: the period start after.\n"
        "\n"
        "Without a value: immediate when there is no lead time, else closest_seam."),
    ("unit", "conversion_method"): (
        "[choice] How the unit converts inputs to outputs. constant_efficiency (default): output = efficiency × input. min_load_efficiency: the fuel use is a straight line from min_load (efficiency_at_min_load) to full load (efficiency); needs online variables. piecewise_linear: the fuel use follows the part-load curve piecewise_linear_efficiency; efficiency is not used. none: for a unit without inputs or without outputs (a unit with both converts as with constant_efficiency).",
        "[choice] How the unit converts inputs to outputs.\n"
        "\n"
        "- constant_efficiency (default): output = efficiency × input.\n"
        "- min_load_efficiency: the fuel use is a straight line from min_load (efficiency_at_min_load) to full load (efficiency); needs online variables.\n"
        "- piecewise_linear: the fuel use follows the part-load curve piecewise_linear_efficiency; efficiency is not used.\n"
        "- none: for a unit without inputs or without outputs (a unit with both converts as with constant_efficiency)."),
    ("unit", "delay"): (
        "[hours] A time delay between the input nodes and the output nodes. Either a constant indicating the time difference in hours or a map of time differences (index: time difference in hours, value: weight). Each weight indicates its share of the original flow and the weights should sum to 1. Requires that the time resolutions in the model are always integer multiples of these time differences.",
        "[hours] A time delay between the input nodes and the output nodes.\n"
        "\n"
        "- Either a constant indicating the time difference in hours.\n"
        "- Or a map of time differences (index: time difference in hours, value: weight). Each weight indicates its share of the original flow and the weights should sum to 1.\n"
        "\n"
        "Requires that the time resolutions in the model are always integer multiples of these time differences."),
    ("unit", "discount_rate"): (
        "[-] e.g. 0.05 means 5% per year. Discount rate for investments (WACC). Reflects the financing cost and risk premium for this technology. In the same terms as the cost inputs: a real rate for inputs in real prices, a nominal rate for nominal inputs. Not the model's social_discount_rate, which weighs costs over time. Used to annualize investment costs over the payback time, sized so that the yearly payments are worth invest_cost at this rate when the capacity starts to operate: annuity = invest_cost x r / (1 - (1 + r)^-payback_time) x (1 + r)^(discount_offset_investment - 1). 0 gives the straight-line annuity invest_cost / payback_time. No value means 0.05. Must be 0 or above. Constant or period.",
        "[-] e.g. 0.05 means 5% per year. Discount rate for investments (WACC). Reflects the financing cost and risk premium for this technology.\n"
        "\n"
        "In the same terms as the cost inputs: a real rate for inputs in real prices, a nominal rate for nominal inputs. Not the model's social_discount_rate, which weighs costs over time.\n"
        "\n"
        "Used to annualize investment costs over the payback time, sized so that the yearly payments are worth invest_cost at this rate when the capacity starts to operate: annuity = invest_cost x r / (1 - (1 + r)^-payback_time) x (1 + r)^(discount_offset_investment - 1). 0 gives the straight-line annuity invest_cost / payback_time.\n"
        "\n"
        "No value means 0.05. Must be 0 or above. Constant or period."),
    ("unit", "efficiency"): (
        "[-] Efficiency of the unit at full load: outputs / inputs, each flow weighted by its conversion_flow_coeff (default 1, giving plain sum of outputs / sum of inputs). May be above 1: a heat pump with COP 3 has 3; a unit whose output is measured in another unit of measure (e.g. m³ of water per MWh of electricity) uses that ratio. A min_load_efficiency unit can have different efficiency below full load (see efficiency_at_min_load). No effect on a unit without inputs or without outputs. Constant, period, time, period+time or stochastic time. Not used by a piecewise_linear unit: the point at load 1 of its piecewise_linear_efficiency is its full-load efficiency.",
        "[-] Efficiency of the unit at full load: outputs / inputs, each flow weighted by its conversion_flow_coeff (default 1, giving plain sum of outputs / sum of inputs).\n"
        "\n"
        "May be above 1: a heat pump with COP 3 has 3; a unit whose output is measured in another unit of measure (e.g. m³ of water per MWh of electricity) uses that ratio.\n"
        "\n"
        "- min_load_efficiency unit: can have different efficiency below full load (see efficiency_at_min_load).\n"
        "- piecewise_linear unit: not used; the point at load 1 of its piecewise_linear_efficiency is its full-load efficiency.\n"
        "- Unit without inputs or without outputs: no effect.\n"
        "\n"
        "Constant, period, time, period+time or stochastic time."),
    ("unit", "efficiency_at_min_load"): (
        "[-] Output / input at minimum load, like efficiency (e.g. 0.4; may be above 1). Efficiency of a min_load_efficiency unit at its minimum load. Fuel use is a straight line from minimum load (this efficiency) to full load (efficiency). Has no effect when min_load is 0: the efficiency at zero output is not defined. No value: efficiency applies at minimum load too. Constant, period, time or period+time. Used by min_load_efficiency units only.",
        "[-] Output / input at minimum load, like efficiency (e.g. 0.4; may be above 1). Efficiency of a min_load_efficiency unit at its minimum load.\n"
        "\n"
        "Fuel use is a straight line from minimum load (this efficiency) to full load (efficiency). Has no effect when min_load is 0: the efficiency at zero output is not defined. No value: efficiency applies at minimum load too. Used by min_load_efficiency units only.\n"
        "\n"
        "Constant, period, time or period+time."),
    ("unit", "end_of_life_method"): (
        "[choice] How the end of life of capacity (start of operation plus lifetime_technical; existing capacity: lifetime_technical minus its age, from the model start) is rounded to a period start. closest_seam (default): the nearer start, a tie goes to the later one. next_seam: the start at or after it (operates to the end of the period its life ends in; the rounding of FlexTool 4.5 and earlier). previous_seam: the start at or before it (gone for that whole period; for capacity-adequacy studies, which must not count capacity past its life). The yearly investment cost is paid for each year in service. An end of life after the model horizon keeps the capacity to the end. Used with every lifetime_method (with reinvest_automatic it sets when each plant is replaced).",
        "[choice] How the end of life of capacity (start of operation plus lifetime_technical; existing capacity: lifetime_technical minus its age, from the model start) is rounded to a period start.\n"
        "\n"
        "- closest_seam (default): the nearer start, a tie goes to the later one.\n"
        "- next_seam: the start at or after it (operates to the end of the period its life ends in; the rounding of FlexTool 4.5 and earlier).\n"
        "- previous_seam: the start at or before it (gone for that whole period; for capacity-adequacy studies, which must not count capacity past its life).\n"
        "\n"
        "The yearly investment cost is paid for each year in service. An end of life after the model horizon keeps the capacity to the end. Used with every lifetime_method (with reinvest_automatic it sets when each plant is replaced)."),
    ("unit", "existing"): (
        "[MW or count] Existing capacity or number of units. If virtual_unitsize is given, then existing is the number of units (capacity = existing × virtual_unitsize). Otherwise existing is the existing capacity of a single unit (typically in MW). Constant or period. A constant is the existing capacity at the model start: it ends at the end of its life (lifetime_technical minus its age, from age_at_model_start or build_year, rounded by end_of_life_method; with lifetime_method reinvest_automatic it is then replaced). A period map is the existing capacity of each period, a schedule: lifetime and age never end it, it is never replaced and has no salvage value, and it must give every period of each solve.",
        "[MW or count] Existing capacity or number of units.\n"
        "\n"
        "- With virtual_unitsize: existing is the number of units (capacity = existing × virtual_unitsize).\n"
        "- Otherwise: existing is the existing capacity of a single unit (typically in MW).\n"
        "\n"
        "Constant or period.\n"
        "\n"
        "- A constant: the existing capacity at the model start; it ends at the end of its life (lifetime_technical minus its age, from age_at_model_start or build_year, rounded by end_of_life_method; with lifetime_method reinvest_automatic it is then replaced).\n"
        "- A period map: the existing capacity of each period, a schedule; lifetime and age never end it, it is never replaced and has no salvage value, and it must give every period of each solve."),
    ("unit", "invest_cost"): (
        "[CUR/kW] Overnight investment cost of new capacity. It is annualized over payback_time with discount_rate; with lifetime_method reinvest_choice or no_reinvestment that annuity is spread evenly over lifetime_technical and paid for each year the capacity is in service (with reinvest_automatic: each replacement at the invest_cost of the period it comes online, for its years in service). Construction time costs with their interest must be included here. Constant or period: the value of the period when the capacity is built (comes online) is used.",
        "[CUR/kW] Overnight investment cost of new capacity. Construction time costs with their interest must be included here.\n"
        "\n"
        "It is annualized over payback_time with discount_rate.\n"
        "\n"
        "- lifetime_method reinvest_choice or no_reinvestment: that annuity is spread evenly over lifetime_technical and paid for each year the capacity is in service.\n"
        "- reinvest_automatic: each replacement at the invest_cost of the period it comes online, for its years in service.\n"
        "\n"
        "Constant or period: the value of the period when the capacity is built (comes online) is used."),
    ("unit", "life_extension_cost"): (
        "[CUR/kW] One-off cost of keeping capacity in service for life_extension_years beyond the end of its lifetime_technical, paid when the extension starts: at the end of life (rounded by end_of_life_method). The model decides how much of the capacity still in service at its end of life to extend, at most all of it; no invest_method is needed, but the period the extension starts in must be an invest_period of the solve. The extension is priced as a plant of its own: life_extension_cost plus the net_salvage_value the capacity would have received at its end of life (given up: it stays in the plant), financed at discount_rate over life_extension_years, less the net_salvage_value received at the extended end of life, paid as a level yearly cost for each year in service, with the fixed_cost of each year. With lifetime_method reinvest_choice it competes with new capacity; with no_reinvestment it is the only way to keep the capacity after its end of life. Not with reinvest_automatic, whose capacity is replaced at its end of life (an input error). An extension is never extended again. Extended capacity can be retired when invest_method allows retirement, and counts as capacity, not as investment, in the investment limits. Give both life_extension_cost and life_extension_years, or neither. Constant or period: the value of the period the extension starts in is used.",
        "[CUR/kW] One-off cost of keeping capacity in service for life_extension_years beyond the end of its lifetime_technical, paid when the extension starts: at the end of life (rounded by end_of_life_method).\n"
        "\n"
        "The model decides how much of the capacity still in service at its end of life to extend, at most all of it; no invest_method is needed, but the period the extension starts in must be an invest_period of the solve.\n"
        "\n"
        "The extension is priced as a plant of its own: life_extension_cost plus the net_salvage_value the capacity would have received at its end of life (given up: it stays in the plant), financed at discount_rate over life_extension_years, less the net_salvage_value received at the extended end of life, paid as a level yearly cost for each year in service, with the fixed_cost of each year.\n"
        "\n"
        "- lifetime_method reinvest_choice: it competes with new capacity.\n"
        "- no_reinvestment: it is the only way to keep the capacity after its end of life.\n"
        "- Not with reinvest_automatic, whose capacity is replaced at its end of life (an input error).\n"
        "\n"
        "An extension is never extended again. Extended capacity can be retired when invest_method allows retirement, and counts as capacity, not as investment, in the investment limits. Give both life_extension_cost and life_extension_years, or neither.\n"
        "\n"
        "Constant or period: the value of the period the extension starts in is used."),
    ("unit", "life_extension_years"): (
        "[years] How long capacity can be kept in service beyond the end of its lifetime_technical for life_extension_cost (see there): the extended end of life is the end of life plus life_extension_years, rounded by end_of_life_method; the extension is financed over these years at discount_rate. Give both life_extension_cost and life_extension_years, or neither. Must be above 0. Constant or period: the value of the period the extension starts in is used.",
        "[years] How long capacity can be kept in service beyond the end of its lifetime_technical for life_extension_cost (see there).\n"
        "\n"
        "The extended end of life is the end of life plus life_extension_years, rounded by end_of_life_method; the extension is financed over these years at discount_rate. Give both life_extension_cost and life_extension_years, or neither. Must be above 0.\n"
        "\n"
        "Constant or period: the value of the period the extension starts in is used."),
    ("unit", "lifetime_method"): (
        "[choice] What happens when capacity reaches the end of its lifetime_technical. reinvest_automatic: the plant is replaced, without a model choice, by a plant at the invest_cost, discount_rate, payback_time, lifetime_technical and net_salvage_value of the period the replacement comes online, and so on to the end of the model horizon (a constant existing too, free without an invest_cost); each plant pays its own level yearly cost for its years in service, and retiring the capacity avoids the replacements still to come. reinvest_choice (default): the capacity retires at the end of its lifetime_technical and the model decides how much new capacity to build. no_reinvestment: the capacity retires at the end of its lifetime_technical; investment is possible only during the first technical lifetime from the model start, and the capacity is not rebuilt. The investment cost of a plant is paid as a level yearly cost of its lifetime_technical (the annuity over payback_time spread over it, its net_salvage_value netted in) for each year it is in service. Without lifetime_technical the capacity never reaches an end of life, whatever the method. A per-period existing is a schedule that no method ends or replaces: the method applies to the rest.",
        "[choice] What happens when capacity reaches the end of its lifetime_technical.\n"
        "\n"
        "- reinvest_automatic: the plant is replaced, without a model choice, by a plant at the invest_cost, discount_rate, payback_time, lifetime_technical and net_salvage_value of the period the replacement comes online, and so on to the end of the model horizon (a constant existing too, free without an invest_cost); each plant pays its own level yearly cost for its years in service, and retiring the capacity avoids the replacements still to come.\n"
        "- reinvest_choice (default): the capacity retires at the end of its lifetime_technical and the model decides how much new capacity to build.\n"
        "- no_reinvestment: the capacity retires at the end of its lifetime_technical; investment is possible only during the first technical lifetime from the model start, and the capacity is not rebuilt.\n"
        "\n"
        "The investment cost of a plant is paid as a level yearly cost of its lifetime_technical (the annuity over payback_time spread over it, its net_salvage_value netted in) for each year it is in service.\n"
        "\n"
        "Without lifetime_technical the capacity never reaches an end of life, whatever the method. A per-period existing is a schedule that no method ends or replaces: the method applies to the rest."),
    ("unit", "lifetime_technical"): (
        "[years] Technical lifetime: how long the capacity operates. It starts when the capacity starts to operate: with a construction lead time, after the construction. Its end is rounded to a period start by end_of_life_method; for a constant existing it counts from the model start minus age_at_model_start (or model.start_year - build_year). A per-period existing is a schedule that it never ends. What happens at its end depends on lifetime_method: reinvest_automatic replaces the capacity (to the end of the model horizon), reinvest_choice retires it, no_reinvestment retires it and allows investment only during the first technical lifetime from the model start. Without payback_time, invest_cost is annualized over it. Required when the unit invests or retires with a cost (invest_cost, net_salvage_value) and has no payback_time. Without it the capacity never reaches an end of life, whatever lifetime_method. Constant or period: the value of the period when the capacity comes online is used, for existing capacity that of the first period.",
        "[years] Technical lifetime: how long the capacity operates. It starts when the capacity starts to operate: with a construction lead time, after the construction.\n"
        "\n"
        "Its end is rounded to a period start by end_of_life_method; for a constant existing it counts from the model start minus age_at_model_start (or model.start_year - build_year). A per-period existing is a schedule that it never ends. What happens at its end depends on lifetime_method:\n"
        "\n"
        "- reinvest_automatic: replaces the capacity (to the end of the model horizon).\n"
        "- reinvest_choice: retires it.\n"
        "- no_reinvestment: retires it and allows investment only during the first technical lifetime from the model start.\n"
        "\n"
        "Without payback_time, invest_cost is annualized over it. Required when the unit invests or retires with a cost (invest_cost, net_salvage_value) and has no payback_time. Without it the capacity never reaches an end of life, whatever lifetime_method.\n"
        "\n"
        "Constant or period: the value of the period when the capacity comes online is used, for existing capacity that of the first period."),
    ("unit", "min_load"): (
        "[-] 0-1, share of the online capacity. Minimum load of the unit as a share of its online capacity. Applies only if the unit has online variables. No value means 0. Constant, period, time, period+time or stochastic time. For a piecewise_linear unit, min_load is separate from the first point of its curve.",
        "[-] 0-1, share of the online capacity. Minimum load of the unit as a share of its online capacity.\n"
        "\n"
        "Applies only if the unit has online variables. No value means 0. For a piecewise_linear unit, min_load is separate from the first point of its curve.\n"
        "\n"
        "Constant, period, time, period+time or stochastic time."),
    ("unit", "net_salvage_value"): (
        "[CUR/kW] Net salvage value: scrap value minus decommissioning cost, negative when decommissioning costs more than the scrap is worth. A retirement of existing capacity receives it in full at the start of the retirement period (the investment in existing capacity is sunk); a per-period existing is a schedule without a salvage value. The value at the end of life is a level yearly credit over the lifetime at discount_rate (with reinvest_automatic for each plant of the chain; a replacement without an invest_cost keeps it): it lowers the yearly cost of new capacity, existing capacity holds it over its service years, and a retirement gives the credits back. Constant or period: the value of the period the salvage happens in, after the last period the last value.",
        "[CUR/kW] Net salvage value: scrap value minus decommissioning cost, negative when decommissioning costs more than the scrap is worth.\n"
        "\n"
        "- Retirement of existing capacity: receives it in full at the start of the retirement period (the investment in existing capacity is sunk).\n"
        "- A per-period existing is a schedule without a salvage value.\n"
        "- End of life: the value is a level yearly credit over the lifetime at discount_rate (with reinvest_automatic for each plant of the chain; a replacement without an invest_cost keeps it); it lowers the yearly cost of new capacity, existing capacity holds it over its service years, and a retirement gives the credits back.\n"
        "\n"
        "Constant or period: the value of the period the salvage happens in, after the last period the last value."),
    ("unit", "payback_time"): (
        "[years] Years over which invest_cost is annualized with discount_rate (the annuity factor): with discount_rate it sets the size of the yearly investment cost. With lifetime_method reinvest_choice or no_reinvestment the present value of the annuity (discounted at the model social_discount_rate) is spread evenly over lifetime_technical and paid for each year the capacity is in service: with discount_rate equal to social_discount_rate payback_time changes nothing (a whole number of years), below it a shorter payback_time costs more. With reinvest_automatic each plant (the first one and each replacement) is priced the same way, at the values of the period it comes online. No value: lifetime_technical. Must be above 0. Constant or period: the value of the period when the capacity comes online is used.",
        "[years] Years over which invest_cost is annualized with discount_rate (the annuity factor).\n"
        "\n"
        "With discount_rate it sets the size of the yearly investment cost. No value: lifetime_technical. Must be above 0.\n"
        "\n"
        "- lifetime_method reinvest_choice or no_reinvestment: the present value of the annuity (discounted at the model social_discount_rate) is spread evenly over lifetime_technical and paid for each year the capacity is in service; with discount_rate equal to social_discount_rate payback_time changes nothing (a whole number of years), below it a shorter payback_time costs more.\n"
        "- reinvest_automatic: each plant (the first one and each replacement) is priced the same way, at the values of the period it comes online.\n"
        "\n"
        "Constant or period: the value of the period when the capacity comes online is used."),
    ("unit", "piecewise_linear_efficiency"): (
        "[-] Part-load efficiency curve of a piecewise_linear unit: a map from load share (0–1 of the unit's online capacity; of its built capacity when it has no online variables) to the efficiency at that load (output / input, each flow weighted by its conversion_flow_coeff, like efficiency; may be above 1). The last point must be at load 1 (full load). Fuel use is linear between the points. The extra input per extra output (the incremental heat rate) must not fall from one segment to the next: such a curve is an error, and the message gives the nearest curve that is accepted. When the efficiency rises from the first point to the second (the usual thermal curve), the unit burns fuel at zero output and needs online variables: a unit without startup_method gets linear start-ups (an info line says so). Below the first point the first segment is extended down to min_load; when the efficiency falls from the first point to the second (e.g. an electrolyser), the first point's efficiency applies below it instead. min_load is set separately and does not move the curve. A piecewise_linear unit does not use efficiency or efficiency_at_min_load, and its efficiency must not vary in time. One curve (map: load share → efficiency) or a curve per period (map: period → load share → efficiency).",
        "[-] Part-load efficiency curve of a piecewise_linear unit: a map from load share to the efficiency at that load.\n"
        "\n"
        "Load share is 0–1 of the unit's online capacity (of its built capacity when it has no online variables). Efficiency is output / input, each flow weighted by its conversion_flow_coeff, like efficiency; may be above 1.\n"
        "\n"
        "- The last point must be at load 1 (full load).\n"
        "- Fuel use is linear between the points.\n"
        "- The extra input per extra output (the incremental heat rate) must not fall from one segment to the next: such a curve is an error, and the message gives the nearest curve that is accepted.\n"
        "- When the efficiency rises from the first point to the second (the usual thermal curve), the unit burns fuel at zero output and needs online variables: a unit without startup_method gets linear start-ups (an info line says so).\n"
        "- Below the first point the first segment is extended down to min_load; when the efficiency falls from the first point to the second (e.g. an electrolyser), the first point's efficiency applies below it instead.\n"
        "- min_load is set separately and does not move the curve.\n"
        "\n"
        "A piecewise_linear unit does not use efficiency or efficiency_at_min_load, and its efficiency must not vary in time. One curve (map: load share → efficiency) or a curve per period (map: period → load share → efficiency)."),
    ("unit", "startup_method"): (
        "[choice] Whether the unit has online variables. linear: any share of the capacity can be online. integer: whole units only (a MIP, slower to solve); several units of one entity are counted as whole units. linear_fix_in_uc and integer_fix_in_uc: the same, and in a separate realization solve (a rolling separate_dispatch solve, or a single solve with a realized: yes branch) the units online over the jump (the realized periods) are kept at what the stochastic (unit commitment) solve chose; without _fix_in_uc the realization decides them again with the realized data. Elsewhere, including a rolling within_solve solve, a member and its _fix_in_uc variant are the same. Online status links to the previous time step; that link stops at a gap in the timeline.",
        "[choice] Whether the unit has online variables.\n"
        "\n"
        "- linear: any share of the capacity can be online.\n"
        "- integer: whole units only (a MIP, slower to solve); several units of one entity are counted as whole units.\n"
        "- linear_fix_in_uc and integer_fix_in_uc: the same, and in a separate realization solve (a rolling separate_dispatch solve, or a single solve with a realized: yes branch) the units online over the jump (the realized periods) are kept at what the stochastic (unit commitment) solve chose; without _fix_in_uc the realization decides them again with the realized data.\n"
        "\n"
        "Elsewhere, including a rolling within_solve solve, a member and its _fix_in_uc variant are the same. Online status links to the previous time step; that link stops at a gap in the timeline."),
    ("unit__inputNode", "input_share_max"): (
        "[-] default 1. Largest share of the unit's full-load input energy (flow x conversion_flow_coeff) that this input may supply, relative to the unit's capacity (existing + invested - retired) times availability. 1 = this input alone can run the unit at full output (no effective limit); e.g. two inputs with 0.6 each can each supply at most 60% of the full-load input, so full output needs both. A lower-energy input is handled by its conversion_flow_coeff, not here. For a unit without outputs: fraction of the unit's capacity available to this input. Not applied to inputs with conversion_flow_coeff = 0.",
        "[-] default 1. Largest share of the unit's full-load input energy (flow x conversion_flow_coeff) that this input may supply, relative to the unit's capacity (existing + invested - retired) times availability.\n"
        "\n"
        "1 = this input alone can run the unit at full output (no effective limit); e.g. two inputs with 0.6 each can each supply at most 60% of the full-load input, so full output needs both. A lower-energy input is handled by its conversion_flow_coeff, not here.\n"
        "\n"
        "For a unit without outputs: fraction of the unit's capacity available to this input. Not applied to inputs with conversion_flow_coeff = 0."),
    ("unit__inputNode", "input_share_min"): (
        "[-] default 0. While the unit is running, the smallest share of the unit's current input energy (flow x conversion_flow_coeff) that this input must supply. 0 = no minimum. The shares of a unit's inputs may not sum above 1, and a share may not exceed the input's input_share_max. Setting it on every input with shares summing to 1 fixes the blend. Not applied to inputs with conversion_flow_coeff = 0.",
        "[-] default 0. While the unit is running, the smallest share of the unit's current input energy (flow x conversion_flow_coeff) that this input must supply. 0 = no minimum.\n"
        "\n"
        "The shares of a unit's inputs may not sum above 1, and a share may not exceed the input's input_share_max. Setting it on every input with shares summing to 1 fixes the blend. Not applied to inputs with conversion_flow_coeff = 0."),
    ("unit__inputNode", "ramp_cost"): (
        "[CUR/MW] Cost per MW of change in the step-average flow, up or down, between a time step and the step before it. Charged per change, independent of step length. Needs ramp_method ramp_cost or both. Constant. On a constant_efficiency unit with one input and one output, an input-side ramp cost prices the change of the unit's output flow.",
        "[CUR/MW] Cost per MW of change in the step-average flow, up or down, between a time step and the step before it.\n"
        "\n"
        "Charged per change, independent of step length. Needs ramp_method ramp_cost or both. On a constant_efficiency unit with one input and one output, an input-side ramp cost prices the change of the unit's output flow.\n"
        "\n"
        "Constant."),
    ("unit__inputNode", "startup_input_method"): (
        "[choice] What the input arc supplies. just_input (default): the normal input flow. startup_and_input: the normal input flow, and each start-up of the unit also takes startup_energy x MW started from this node. startup_only: only the start-up energy; the arc has no flow and takes no part in the conversion, the capacity, input shares or ramps. The start-up input can be fuel (oil to start a coal unit), heat (from the tank of a CSP plant) or electricity. Needs online variables (a startup_method other than no_startup, or a minimum_time_method). The start-up input is priced as the node's commodity, counts in CO2 prices and caps and is dropped with the start-ups by reduce_unit_detail_method online. It is not part of constraint_flow_coeff, flow groups or the capacity margin.",
        "[choice] What the input arc supplies.\n"
        "\n"
        "- just_input (default): the normal input flow.\n"
        "- startup_and_input: the normal input flow, and each start-up of the unit also takes startup_energy x MW started from this node.\n"
        "- startup_only: only the start-up energy; the arc has no flow and takes no part in the conversion, the capacity, input shares or ramps.\n"
        "\n"
        "The start-up input can be fuel (oil to start a coal unit), heat (from the tank of a CSP plant) or electricity. Needs online variables (a startup_method other than no_startup, or a minimum_time_method).\n"
        "\n"
        "The start-up input is priced as the node's commodity, counts in CO2 prices and caps and is dropped with the start-ups by reduce_unit_detail_method online. It is not part of constraint_flow_coeff, flow groups or the capacity margin."),
    ("unit__node__profile", "profile_method"): (
        "[choice] Choice of profile method (upper_limit, lower_limit, fixed). Negative values also possible.\n",
        "[choice] Choice of profile method (upper_limit, lower_limit, fixed). Negative values also possible."),
    ("unit__outputNode", "capacity_max_coeff"): (
        "[-] default 1. Fraction of the unit's capacity (existing + invested - retired) available to this edge's upper cap (maxToSink / maxFromSource / ramp). 0 is a zero cap; to remove the edge from the capacity constraints altogether use conversion_flow_coeff = 0. For extraction CHP set to 1.0 on each output so each can reach full capacity when the other drops.",
        "[-] default 1. Fraction of the unit's capacity (existing + invested - retired) available to this edge's upper cap (maxToSink / maxFromSource / ramp).\n"
        "\n"
        "0 is a zero cap; to remove the edge from the capacity constraints altogether use conversion_flow_coeff = 0.\n"
        "\n"
        "For extraction CHP set to 1.0 on each output so each can reach full capacity when the other drops."),
    ("unit__outputNode", "capacity_min_coeff"): (
        "[-] default 0. Optional extra floor on this output of a unit with several outputs: while the unit is online, this output must be at least capacity_min_coeff x min_load x the online capacity. The unit's minimum load (min_load) applies once, to the sum of its outputs, and is not scaled by this coefficient. 0 = no separate floor on this output. Range 0..1.",
        "[-] default 0. Optional extra floor on this output of a unit with several outputs. Range 0..1.\n"
        "\n"
        "While the unit is online, this output must be at least capacity_min_coeff x min_load x the online capacity. The unit's minimum load (min_load) applies once, to the sum of its outputs, and is not scaled by this coefficient. 0 = no separate floor on this output."),
    ("unit__outputNode", "ramp_cost"): (
        "[CUR/MW] Cost per MW of change in the step-average flow, up or down, between a time step and the step before it. Charged per change, independent of step length. Needs ramp_method ramp_cost or both. Constant. On a constant_efficiency unit with one input and one output, an input-side ramp cost prices the change of the unit's output flow.",
        "[CUR/MW] Cost per MW of change in the step-average flow, up or down, between a time step and the step before it.\n"
        "\n"
        "Charged per change, independent of step length. Needs ramp_method ramp_cost or both. On a constant_efficiency unit with one input and one output, an input-side ramp cost prices the change of the unit's output flow.\n"
        "\n"
        "Constant."),
}

#: The laid-out texts: earlier steps' text edits leave them alone (``common.is_laid_out``).
LAID_OUT_TEXTS: frozenset[str] = frozenset(new for _old, new in V87_DESCRIPTION_LAYOUT.values())
