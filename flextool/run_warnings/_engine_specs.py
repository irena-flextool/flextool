"""The solve-side warning codes (W-0500..W-0999) of the registry :mod:`flextool.run_warnings.registry`: the checks of
the engine (``flextool/engine``: solves, the preprocessing of a solve, the model build, the outputs of a solve).
Same rules as the registry's own codes (code order, a short lowercase ``message``, a ``body`` with **How to fix:**);
the registry merges them.

* W-050x solves: realization, carried states, look-backs
* W-051x inputs of a solve: inflow scaling, limits, maps, time steps
* W-052x lifetimes, investments and units
* W-053x outputs of a solve and storage notes
* W-054x what the solver's outcome means (notes after a solve that ended optimal, but not cleanly); from W-0543
  the scaling guard (the solver's accuracy on the LP it gets)
* W-055x warm start and how the solves are run (in this process or a separate one)
* W-056x solves (continued from W-050x)
* W-057x the results of a Benders solve: its final solve (the whole model with the Benders investments fixed)
* W-058x W-0580..W-0583 storage notes (continued from W-053x); from W-0584 (and W-059x) the overflow of the full
  sub-ranges (W-050x solves, W-051x inputs, W-052x lifetimes: the topic of each code says which)
* W-0700, W-0701 the last-resort slack of the market-stage fixes: :mod:`flextool.run_warnings._market_specs`
* W-071x storage notes (continued from W-058x)
* W-06xx behaviour-change notices (their texts: :mod:`flextool.run_warnings._behaviour_specs`)
* W-0660, W-0663, W-0664, W-0667, W-0668 the time windows: :mod:`flextool.run_warnings._window_specs`
"""
from __future__ import annotations

from flextool.run_warnings._behaviour_specs import BEHAVIOUR_SPECS
from flextool.run_warnings._engine_topics import (
    _INPUTS,
    _LIFETIME,
    _OUTPUTS,
    _SCALING,
    _SOLVER,
    _SOLVES,
    _STORAGE,
    _WARM,
)
from flextool.run_warnings._market_specs import MARKET_SPECS
from flextool.run_warnings._window_specs import WINDOW_SPECS
from flextool.run_warnings.registry import NOTE, WarningSpec


_CROSSOVER_FIX = (
    "add `run_crossover` = `on` to the solve's `solver_arguments` to run crossover (or set `solver` = "
    "`simplex` there). Crossover turns the interior point into a vertex solution that HiGHS certifies "
    "against the absolute tolerances; it takes extra time, which on a large model can be much more than the "
    "interior point itself. Scaling problems (see the `Coefficient ranges` HiGHS prints and the autoscale line) "
    "make the outcome more likely: fixing the units of very large or very small numbers helps too."
)

ENGINE_SPECS: tuple[WarningSpec, ...] = (
    WarningSpec(
        code="W-0500",
        message="solves realize the same {steps} time steps ({periods}); the later is kept",
        title="Two solves realize the same dispatch",
        topic=_SOLVES,
        body=(
            "Both named solves realize dispatch in the same time steps of the named periods. The solve that runs "
            "later keeps those time steps; the earlier solve's results for them are not reported. The line counts "
            "the time steps and periods over all levels of the two solves (the rolls of a rolling solve count as "
            "that solve). This is expected when, for example, a dispatch solve is nested inside an investment "
            "solve. If each keeps a part of a period, a time step that both hold has the `timeset_weights` of the earlier "
            "solve in both.\n\n"
            "**How to fix:** if the overlap is not meant, check the `realized_periods` of the two solves (and, "
            "for rolling solves, `rolling_jump` / `rolling_horizon`) so that each time step is realized by one "
            "solve."
        ),
    ),
    WarningSpec(
        code="W-0501",
        message="two solves both realize the investments of {periods}",
        title="Two solves realize the same investment periods",
        topic=_SOLVES,
        body=(
            "Both named solves list the same period(s) in `realized_invest_periods`. Investments of a period should "
            "be realized by only one solve. If the later solve can also invest in that period, it treats the earlier "
            "solve's investment as existing capacity and may invest more on top of it; the reported invested "
            "capacity and investment cost of the period then come from the later solve only, although the total "
            "capacity includes both.\n\n"
            "**How to fix:** remove the period from the `realized_invest_periods` of one of the solves."
        ),
    ),
    WarningSpec(
        code="W-0502",
        message="a realised state ends after solve '{solve}' starts; not carried",
        title="Realised state not before the solve's start",
        topic=_SOLVES,
        body=(
            "A solve continues the states (storage levels, on-line units, ramps) that the earlier solves of its "
            "nesting level realised before its first time step. The named earlier solve realised a state that ends "
            "at or after the start of this solve, so it is not carried into this solve. The debug log gives the "
            "time steps.\n\n"
            "**How to fix:** check the `realized_periods` and the time steps of the two solves: a solve that "
            "continues another should start after the last time step the other realizes."
        ),
    ),
    WarningSpec(
        code="W-0503",
        message="solve '{solve}' starts a level: storage not from the higher level",
        title="First solve of a nesting level does not continue the higher level",
        topic=_SOLVES,
        body=(
            "The solve is the first solve of its nesting level, so its storages start from their "
            "`storage_start_end_method` (`fix_start`) or free, not from the state a solve of a higher level "
            "realised before it. This happens when a nesting level first appears later in the model.\n\n"
            "**How to fix:** usually nothing. If the storage should continue the higher level's state, start the "
            "nested level together with the higher level, or give the storages a `storage_state_start`."
        ),
    ),
    WarningSpec(
        code="W-0504",
        message="minimum {parameter} look-back cut short at a start of solve '{solve}'",
        title="Minimum up / down time look-back cut short",
        topic=_SOLVES,
        body=(
            "The process has `min_uptime` or `min_downtime`, but at a first time step of a period of the solve the "
            "look-back covers 0 hours: the time steps before it belong to an earlier solve, and this step does not "
            "continue the last step that solve realized. No realized on-line history reaches it, so the earlier "
            "start-ups and shut-downs do not constrain it. The debug log names the time step.\n\n"
            "**How to fix:** make the solves continue each other in time (a hole or an overlap between the "
            "realized time steps of the solves causes this), or accept the looser constraint at that step."
        ),
    ),
    WarningSpec(
        code="W-0505",
        message="group new_stepduration shorter than the time step of solve '{solve}'",
        title="Group new_stepduration shorter than the solve's time step",
        topic=_SOLVES,
        body=(
            "The group's `new_stepduration` would make its nodes coarser than the solve's time step, but it is "
            "shorter than that step, so it has no effect: the group's nodes are balanced at the solve's own time "
            "step. The debug log gives both durations.\n\n"
            "**How to fix:** remove `new_stepduration` from the group, or give it a multiple of the solve's time "
            "step (the solve's own `new_stepduration`, or its timeline's step)."
        ),
    ),
    WarningSpec(
        code="W-0506",
        message="rolls of solve '{solve}' realize the same {steps} time steps ({periods}); the later is kept",
        title="Rolls of a rolling solve realize the same dispatch",
        topic=_SOLVES,
        entityless=True,
        body=(
            "Two rolls of the same rolling solve realize dispatch in the same time steps of the named periods. "
            "Each roll should realize only the time steps up to the start of the next roll (`rolling_jump`); here "
            "a roll realizes time steps that a later roll realizes again, and the later roll's results are kept. "
            "The line counts the time steps and periods over all pairs of rolls; the debug log names each pair "
            "and period.\n\n"
            "Where several solves contain the rolling solve and share a period, its rolls below the earlier one are left out "
            "(the log says so). A roll that still has to run there, for example because it also has time outside the shared "
            "period, is counted here; that is no mistake.\n\n"
            "**How to fix:** check the solve's `rolling_jump`, `rolling_horizon` and `rolling_duration`, and its "
            "`realized_periods`: each roll should realize only the `rolling_jump` time steps before the next "
            "roll starts."
        ),
    ),
    WarningSpec(
        code="W-0507",
        message="unit or connection in a new_stepduration group links nodes outside it",
        title="Unit or connection listed in a coarse group",
        topic=_SOLVES,
        body=(
            "The unit or connection (named with the group) is listed in a group that has a `new_stepduration` "
            "longer than the solve's time step, and it connects to node(s) outside that group. Listing a unit or "
            "connection in such a group has no effect on time resolution: its flows and online status stay at "
            "the solve's time step, and each coarse node sums the flows over its coarse step. The debug log names "
            "the nodes outside the group.\n\n"
            "**How to fix:** usually nothing; remove the unit or connection from the group "
            "(`group__unit` / `group__connection`) to silence the warning. Only the nodes of a group get its "
            "time step."
        ),
    ),
    WarningSpec(
        code="W-0508",
        message="stochastic_branches forecasts where no solve or roll fans out; ignored",
        title="Forecasts where no solve or roll fans out",
        topic=_SOLVES,
        body=(
            "`stochastic_branches` declares forecasts (a solve, a period and an `analysis_time`) where no solve "
            "or roll fans out, and FlexTool ignores them. A solve or roll fans out once, at its first reveal, and "
            "its branches read the forecasts made then through the rest of its horizon. Each case is a complete "
            "solve, a period and an analysis time; the debug log gives the forecast branches and the solve or "
            "roll whose horizon reaches them.\n\n"
            "**How to fix:** to use these forecasts, make a roll start there (`rolling_solve_jump`) or put the "
            "later fan in a separate solve; otherwise remove these `stochastic_branches` rows."
        ),
    ),
    WarningSpec(
        code="W-0510",
        message="annual_flow is above what peak_inflow can reach",
        title="annual_flow above the reach of peak_inflow",
        topic=_INPUTS,
        body=(
            "The node uses `inflow_method` `scale_to_annual_and_peak_flow`, but its `annual_flow` is above "
            "|`peak_inflow`| times the time steps of a year: no profile with that peak reaches the annual flow, "
            "so the scaled inflow exceeds `peak_inflow` at its off-peak time steps. The debug log gives the "
            "values.\n\n"
            "**How to fix:** raise `peak_inflow` or lower `annual_flow`."
        ),
    ),
    WarningSpec(
        code="W-0511",
        message="the scaled inflow changes direction in some time steps",
        title="Scaled inflow changes direction",
        topic=_INPUTS,
        body=(
            "The node uses `inflow_method` `scale_to_annual_and_peak_flow`, and its `annual_flow` is too small "
            "for this `peak_inflow` and profile shape: the low-demand (or low-supply) time steps turn into supply "
            "(or demand). The debug log gives the number of time steps and the values.\n\n"
            "**How to fix:** raise `annual_flow` or lower |`peak_inflow`|."
        ),
    ),
    WarningSpec(
        code="W-0512",
        message="timeset_weights change the annualised inflow by over 1%",
        title="timeset_weights change the annualised inflow",
        topic=_INPUTS,
        body=(
            "For a scaled inflow (`inflow_method` `scale_to_annual_flow` or `scale_to_annual_and_peak_flow`), "
            "the non-uniform `timeset_weights` imply an annualisation that differs from an even sample of the "
            "selected time steps by more than 1 %. The debug log gives the factor per node and period.\n\n"
            "**How to fix:** check that the `timeset_weights` match how representative the selected time steps "
            "are."
        ),
    ),
    WarningSpec(
        code="W-0513",
        message="limit is {use} in only part of a new_stepduration step; dropped",
        title="No-limit value in part of a solve step",
        topic=_INPUTS,
        body=(
            "The parameter is a limit, and it is `inf` / `-inf` (no limit) in some but not all time steps of a "
            "solve step of `new_stepduration`. A solve step takes the mean of its time steps, which is then "
            "`inf` / `-inf`, so the limit is dropped for the whole solve step. The debug log names the solve "
            "steps.\n\n"
            "**How to fix:** give `inf` / `-inf` in all or none of the time steps of a solve step, or use a "
            "shorter `new_stepduration`."
        ),
    ),
    WarningSpec(
        code="W-0514",
        message="limit has a very large value (numerically unstable)",
        title="Very large limit value",
        topic=_INPUTS,
        body=(
            "The parameter is used as a limit, and a value this large (1e10 or more) makes the solve numerically "
            "unstable. The debug log gives the values and where they are.\n\n"
            "**How to fix:** if no limit is meant, give `inf` (an upper limit) or `-inf` (a lower limit) there; "
            "otherwise check the unit of the value."
        ),
    ),
    WarningSpec(
        code="W-0515",
        message="maps without index names; read from their depth and keys",
        title="Maps without index names",
        topic=_INPUTS,
        severity=NOTE,
        body=(
            "Some values of the parameter are maps whose index levels have no names, so FlexTool reads them "
            "(over periods, time or both) from their depth and keys. The debug log says how each entity's maps "
            "were read.\n\n"
            "**How to fix:** name the index levels of the maps (for example `period` and `time`) to make the "
            "reading explicit. You can do this for some entities only: each entity's map is read by its own index "
            "names and keys."
        ),
    ),
    WarningSpec(
        code="W-0516",
        message="timeset block length is not a whole number of time steps",
        title="Timeset block of a fractional length",
        topic=_INPUTS,
        body=(
            "A block of the timeset's `timeset_duration` has a length that is not a whole number of time steps. "
            "The whole time steps are used. The debug log gives the block and its length.\n\n"
            "**How to fix:** give the block length as a whole number of time steps."
        ),
    ),
    WarningSpec(
        code="W-0517",
        message="timeset block runs past the end of its timeline; cut there",
        title="Timeset block past the end of the timeline",
        topic=_INPUTS,
        body=(
            "A block of the timeset's `timeset_duration` has more time steps than its timeline has from the "
            "block's start, so the block is cut at the end of the timeline. The debug log gives the block, its "
            "length and the time steps left.\n\n"
            "**How to fix:** shorten the block or start it earlier, or extend the timeline."
        ),
    ),
    WarningSpec(
        code="W-0518",
        message="a new_stepduration step has values for only some of its time steps",
        title="Time series with gaps inside a solve step",
        topic=_INPUTS,
        body=(
            "The named time series (`class.parameter`) has values for only some of the time steps that a solve "
            "step of `new_stepduration` combines. The solve step is made of the time steps that have a value; the "
            "default of the other time steps is not part of it. The debug log gives an example entity and step.\n\n"
            "**How to fix:** give the time series a value in every time step (or none of a solve step's), or check "
            "that its time steps are those of the timeline."
        ),
    ),
    WarningSpec(
        code="W-0519",
        message="value of {parameter} varies within a solve step; its curve is approximate",
        title="Value that varies within a solve step makes a curve approximate",
        topic=_INPUTS,
        body=(
            "`unit.min_load` varies within a solve step of `new_stepduration` for the named units with "
            "`min_load_efficiency`. The solve step uses the mean `min_load` and the harmonic means of `efficiency` "
            "and `efficiency_at_min_load`, so the min_load_efficiency curve (slope and section) of those steps is "
            "an approximation of the step mean of the hourly curves. It is exact for a `min_load` that is constant "
            "within each solve step.\n\n"
            "**How to fix:** usually nothing. For an exact curve, keep `min_load` constant within each solve step "
            "(or use a shorter `new_stepduration`)."
        ),
    ),
    WarningSpec(
        code="W-0520",
        message="existing capacity replaced at its end of life in the horizon",
        title="Existing capacity replaced automatically",
        topic=_LIFETIME,
        severity=NOTE,
        body=(
            "The existing capacity of the entity (`lifetime_method` `reinvest_automatic`) reaches its end of life "
            "inside the model horizon and is replaced at the `invest_cost` of the period the replacement comes "
            "online. The replacement is reported as investment pre-existing, outside the optimised objective (as "
            "the fixed cost of existing capacity). The debug log gives the year of the replacement.\n\n"
            "**How to fix:** nothing, if this is meant. Use `lifetime_method` `reinvest_choice` to let the model "
            "decide the replacement, or `no_reinvestment` to let the capacity retire."
        ),
    ),
    WarningSpec(
        code="W-0521",
        message="existing capacity past its end of life at the model start",
        title="Existing capacity past its end of life",
        topic=_LIFETIME,
        body=(
            "The end of life of the entity's existing capacity (`lifetime_technical`, with its age or "
            "`build_year`) is before or at the start of the model, or the `end_of_life_method` rounds it to the "
            "model start, so its existing capacity is 0 in every period. The debug log gives the years.\n\n"
            "**How to fix:** check the entity's age (`age_at_model_start` or `build_year`) and "
            "`lifetime_technical`."
        ),
    ),
    WarningSpec(
        code="W-0522",
        message="investments would never operate (end of life at start)",
        title="Investments that would never operate",
        topic=_LIFETIME,
        body=(
            "The investment decisions of the entity would be in service in no period: `lifetime_technical` "
            "with the `end_of_life_method` rounds their end of life to the start of the period they start to "
            "operate in. They are not offered (their investment minimums do not apply). The debug log gives the "
            "periods.\n\n"
            "**How to fix:** use a longer `lifetime_technical` or an `end_of_life_method` that keeps the "
            "capacity for its period (for example `next_seam`)."
        ),
    ),
    WarningSpec(
        code="W-0523",
        message="life extensions would never operate (end of life at start)",
        title="Life extensions that would never operate",
        topic=_LIFETIME,
        body=(
            "The life extensions of the entity would be in service in no period: `life_extension_years` with "
            "the `end_of_life_method` rounds their end of life to the start of the period they start in. They "
            "are not offered. The debug log gives the periods.\n\n"
            "**How to fix:** use a longer `life_extension_years` or an `end_of_life_method` that keeps the "
            "capacity for its period."
        ),
    ),
    WarningSpec(
        code="W-0524",
        message="investments would start after the model horizon; not offered",
        title="Investments that would start after the model horizon",
        topic=_LIFETIME,
        body=(
            "With its `construction_lead_time`, the capacity of the entity's investment decisions in some periods "
            "would start to operate after the end of the model horizon, so these investments are not offered. "
            "The debug log gives the lead time and the periods.\n\n"
            "**How to fix:** nothing, if this is meant. Otherwise extend the model horizon, shorten the "
            "`construction_lead_time` or use `construction_lead_time_method` `immediate`."
        ),
    ),
    WarningSpec(
        code="W-0525",
        message="investments would start after solve '{solve}'; not offered",
        title="Investments that would start after the solve",
        topic=_LIFETIME,
        body=(
            "With its `construction_lead_time`, the capacity of the entity's investment decisions in some periods "
            "would start to operate after the end of the solve, so these investments are not offered in this "
            "solve. The debug log gives the lead time and the periods.\n\n"
            "**How to fix:** use a longer solve horizon (more investment periods in the solve) or "
            "`construction_lead_time_method` `immediate`."
        ),
    ),
    WarningSpec(
        code="W-0526",
        message="integer online units: existing is not whole units",
        title="Fractional number of existing units",
        topic=_LIFETIME,
        body=(
            "The unit or connection has integer online variables (whole units: `startup_method` *integer*), but its "
            "existing capacity divided "
            "by its unit size is not a whole number of units in some period. Integer online units cannot use the "
            "fraction (below 1 the unit can never be online, which can make a minimum such as `min_instant_flow` "
            "infeasible). Without `virtual_unitsize`, one unit is the largest existing capacity over the periods. "
            "The debug log gives the counts per period.\n\n"
            "**How to fix:** set `virtual_unitsize` to the size of one unit and `existing` to the number of "
            "units, or use `startup_method` `linear`."
        ),
    ),
    WarningSpec(
        code="W-0527",
        message="net_salvage_value worth more than invest_cost: yearly cost below 0",
        title="Salvage value above the investment cost",
        topic=_LIFETIME,
        body=(
            "A plant the model can build (an investment, or a generation of its replacement chain) has a "
            "`net_salvage_value` worth more than its `invest_cost` (the salvage at the end of its life, "
            "discounted at `discount_rate`): its yearly cost is below 0, so the model builds as much as the "
            "investment limits allow. Each entity is named once per run.\n\n"
            "**How to fix:** check `net_salvage_value` against `invest_cost` (also in the periods a replacement "
            "comes online)."
        ),
    ),
    WarningSpec(
        code="W-0528",
        message="free automatic replacement keeps its net_salvage_value",
        title="Free replacement with a salvage value",
        topic=_LIFETIME,
        body=(
            "The existing capacity (`lifetime_method` `reinvest_automatic`) is replaced at its end of life by a "
            "plant without an `invest_cost` that still has a `net_salvage_value`: the replacement is free and "
            "keeps its salvage value, so keeping the capacity earns that salvage value and a retirement gives it "
            "up. Each entity is named once per run.\n\n"
            "**How to fix:** set `invest_cost` if the replacement, and so the retirement, should be priced."
        ),
    ),
    WarningSpec(
        code="W-0529",
        message="building and retiring the capacity earns money",
        title="Building to retire earns money",
        topic=_LIFETIME,
        body=(
            "Building the capacity and retiring it earns money: the `net_salvage_value` received at retirement "
            "is worth more than what the capacity costs until then (`invest_cost`, `fixed_cost`, "
            "`discount_rate`). The model builds as much as the investment limits allow just to retire it; "
            "without a limit the problem is unbounded. Each entity is named once per run.\n\n"
            "**How to fix:** check `net_salvage_value` against `invest_cost`."
        ),
    ),
    WarningSpec(
        code="W-0530",
        message="capacity margin not met in solve '{solve}'; penalty paid",
        title="Capacity margin shortfall",
        topic=_OUTPUTS,
        body=(
            "The group's capacity margin constraint is not met in the investment period (the name is "
            "`group, period`): the solve pays `penalty_capacity_margin` for the shortfall. The debug log gives "
            "the shortfall (MW), the time step that binds and the penalty; the results have "
            "`capacity_margin_report` tables.\n\n"
            "**How to fix:** allow more investment (or existing capacity) in the group, lower "
            "`capacity_margin_absolute` or `capacity_margin_relative`, or accept the penalty if it is meant as a price."
        ),
    ),
    WarningSpec(
        code="W-0531",
        message="piecewise unit used more input than its curve needs",
        title="Piecewise unit burns input for nothing",
        topic=_OUTPUTS,
        body=(
            "A unit with a piecewise efficiency curve used more weighted input (input × `conversion_flow_coeff`) "
            "than its curve needs in some realized time steps. Its input had no cost or a negative cost there (a "
            "surplus, a free or curtailed input, a CO2 credit), or a reserve or a minimum on its input made it pay, "
            "so the solution is not unique or burns input for nothing. The debug log gives the time steps and "
            "the amounts.\n\n"
            "**How to fix:** give the input a cost, or check the reserves and minimums on the unit's input."
        ),
    ),
    WarningSpec(
        code="W-0532",
        message="rolling '{solve}': bind_within_timeblock used as bind_within_period",
        title="Rolling solve: bind_within_timeblock as bind_within_period",
        topic=_STORAGE,
        severity=NOTE,
        body=(
            "In a rolling solve each period is one continuous timeblock, so the storages with "
            "`storage_binding_method` `bind_within_timeblock` use `bind_within_period` in this solve.\n\n"
            "**How to fix:** nothing; set `bind_within_period` on the storages to say it explicitly."
        ),
    ),
    WarningSpec(
        code="W-0533",
        message="rolls of '{solve}' start inside a period; storage carries on",
        title="Rolls start inside a period",
        topic=_STORAGE,
        severity=NOTE,
        body=(
            "The rolls of the rolling solve start inside a period. Storages with `bind_within_period` (also "
            "`bind_within_timeblock`) or `bind_intraperiod_blocks` continue that period from the level the "
            "previous roll realised; a roll ends its part at least at that level, and the roll(s) holding the "
            "period's end end it at the level it started from.\n\n"
            "**How to fix:** nothing; this is how a rolling solve binds storage within a period."
        ),
    ),
    WarningSpec(
        code="W-0534",
        message="storage ends free in '{solve}'; its storage_state_start energy is usable",
        title="Storage start energy can be used up (an endowment)",
        topic=_STORAGE,
        body=(
            "The storages start the solve at `storage_state_start` on capacity the solve cannot change "
            "(existing capacity, no investment or life extension in the start period) and chain forward to a "
            "free end: `bind_forward_only`, no `fix_end`, no `use_reference_value`, no end fixed by an "
            "upper-level solve and, in a rolling solve, no roll end held at a level (the carried level, or the "
            "`storage_state_start` share where a nested roll ends in a period the upper solve does not plan). The run may then use this start energy without producing it. This is a valid "
            "model of an initial stock (an endowment). The warning is given in the first solve of each level "
            "(a start carried from an earlier solve is not an endowment). The debug log gives the energy per "
            "node and in total (MWh, on the existing capacity before any retirement in the solve).\n\n"
            "**How to fix:** nothing, if the initial stock is meant. If the storage should return it, use "
            "`storage_start_end_method` `fix_start_end`, a cyclic `storage_binding_method` or "
            "`storage_solve_horizon_method` `use_reference_value`."
        ),
    ),
    WarningSpec(
        code="W-0535",
        message="storage start on investable capacity not matched at the end in '{solve}'",
        title="Start of investable storage not matched at the end",
        topic=_STORAGE,
        body=(
            "The storages start the solve at a level the solve decides by investing: `storage_state_start` "
            "(or the reference value of `use_reference_value`) on capacity the solve can build or extend in the "
            "start period, and chain forward. The matching end (the end held at least at the start) needs both "
            "ends in one solve, and this solve does not hold the last step of the model, so it is not applied: "
            "built storage can deliver its start energy without producing it. A free start (`fix_nothing`) is "
            "not warned about: the later solve that reaches the end of the model matches it.\n\n"
            "**How to fix:** use `storage_binding_method` `bind_within_solve` (or "
            "`bind_within_solve_blended_weights`), or `storage_start_end_method` `fix_start_end` with "
            "`storage_state_end` at least `storage_state_start`."
        ),
    ),
    WarningSpec(
        code="W-0536",
        message="storage_state_start differs from the reference in '{solve}'; start used",
        title="Start differs from the reference value",
        topic=_STORAGE,
        body=(
            "The storages have `storage_solve_horizon_method` `use_reference_value` and a "
            "`storage_start_end_method` that fixes the start (`fix_start` or `fix_start_end`), and their "
            "`storage_state_start` differs from `storage_state_reference_value` at their first step. The start "
            "uses `storage_state_start`. (A storage that does not fix its start starts from the reference value.) "
            "The debug log gives both values per node.\n\n"
            "**How to fix:** give `storage_state_start` the reference value of the first step, or set "
            "`storage_start_end_method` to `fix_nothing` (or `fix_end`) so that the start follows the reference "
            "value."
        ),
    ),
    WarningSpec(
        code="W-0537",
        message="storage slack in solve '{solve}' can bypass a linked hard balance",
        title="Storage balance slack bypasses a hard balance",
        topic=_STORAGE,
        body=(
            "The storage nodes have balance slack (`penalty_method` not `off`) and a unit or a connection links "
            "them to node(s) with `penalty_method` `off`. The storage slack can supply or absorb energy for "
            "those nodes and so bypass their hard balance at the storage node's penalty, which can be far below "
            "what an unmet demand there should cost. Only pure storage nodes (no own inflow or demand, e.g. a "
            "battery) are named: the slack of a node with its own demand is the intended outlet of that demand. "
            "The debug log gives the linked nodes of each storage node.\n\n"
            "**How to fix:** if the balance should hold, set `penalty_method` `off` on the storage node too (or "
            "give it a high penalty), so that a shortfall shows where it arises."
        ),
    ),
    WarningSpec(
        code="W-0538",
        message="reference end below the start in '{solve}'; caps storage investment",
        title="Reference value below the start of investable storage",
        topic=_STORAGE,
        body=(
            "The storages have `storage_solve_horizon_method` `use_reference_value`, their reference value "
            "at the end lies below their start, and the solve can invest in their storage in the period they "
            "start in. As for `fix_start_end`, the matching end stays (the end at least at the start), so "
            "storage built must still return its start energy, which caps that investment.\n\n"
            "**How to fix:** give `storage_state_reference_value` at least the start if the storage should be "
            "built freely."
        ),
    ),
    WarningSpec(
        code="W-0539",
        message="storage in '{solve}' cycles over representative periods unweighted",
        title="Plain storage cycle on representative periods",
        topic=_STORAGE,
        body=(
            "The solve is on representative periods (its timesets have `representative_period_weights`), and "
            "the storages use a `storage_binding_method` (`bind_within_solve`, `bind_within_period` or "
            "`bind_intraperiod_blocks`) that moves the storage level from one representative period to the next "
            "without their weights, while the flows of each step count with the weight of its period. This is "
            "reasonable when the representative periods have equal weights or when the timing of the storage's "
            "inflows does not matter (e.g. pumped hydro, large heat storage). Storages with `storage_start_end_method` "
            "`fix_start_end` are not named (their binding method is not used). The debug log gives the "
            "timesets and the method of each node.\n\n"
            "**How to fix:** if the weights matter, use the `*_blended_weights` method, which weights the "
            "transfer: `bind_within_solve` -> `bind_within_solve_blended_weights`, `bind_within_period` and "
            "`bind_intraperiod_blocks` -> `bind_within_period_blended_weights`."
        ),
    ),
    WarningSpec(
        code="W-0540",
        message="solve '{solve}' optimal by HiGHS at up to {factor}x its relative tolerances{rolls}",
        title="Optimal within a multiple of the relative tolerances",
        topic=_SOLVER,
        severity=NOTE,
        entityless=True,
        body=(
            "HiGHS called the solve optimal, although its solution misses some of HiGHS's tolerances (by default "
            "1e-7) also in relative terms, by up to the factor given (HiGHS's own log says `Model status is "
            "\"Optimal\" since relative violation of tolerances is no more than X`; the note gives that X). After "
            "an interior-point solve without crossover (`solver` = `ipm`, `run_crossover` = `off`) X measures "
            "the relative violations, relative to the size of the numbers in each row and column; after simplex "
            "or crossover it measures the absolute infeasibilities and the gap between the primal and dual "
            "objectives. The factor tells how serious it is: a factor up to about 10 means the flows, storage "
            "levels and costs are accurate to about a millionth (1e-6) of their size, which is far below the "
            "accuracy of any input data: the results are usable. The duals (prices) are less exact than the primal values: small "
            "differences in prices between equivalent nodes or time steps can be numerical noise. The debug log "
            "names the checks and their largest violations. Each solve is noted once: for a rolling solve the "
            "note comes after its rolls, says in how many rolls it happened and gives the largest factor; the "
            "debug log names each roll, the worst first.\n\n"
            "**How to fix:** usually nothing. If prices or small values matter, or the factor is large: "
            + _CROSSOVER_FIX
        ),
    ),
    WarningSpec(
        code="W-0541",
        message=("these HiGHS IPX warnings ('imprecise', 'Unwelcome IPX status', 'Model status changed from Unknown "
                 "to Optimal') are expected in this solver mode and the solve was accepted by FlexTool's checks"),
        title="Interior point without crossover: HiGHS's tolerance warnings",
        topic=_SOLVER,
        severity=NOTE,
        entityless=True,
        body=(
            "The solve ran the interior-point method without crossover (`solver` = `ipm`, `run_crossover` = "
            "`off`) and HiGHS called the result optimal. Such a solution is an interior point, not a vertex, and "
            "HiGHS checks it against its tolerances (by default 1e-7) both in absolute terms and relative to the "
            "size of the numbers in each row and column. Its log then often has `WARNING` lines that read as "
            "alarms but are expected here:\n\n"
            "- `Status interior point solve: imprecise`, `WARNING: Unwelcome IPX status ... run_crossover is "
            "\"off\"`, `WARNING: Running postsolve on non-optimal solution of reduced LP` and `WARNING: Model "
            "status changed from \"Unknown\" to \"Optimal\"`: the interior point stopped a little short of "
            "HiGHS's own target, and the solution of the full model meets the tolerances after postsolve.\n"
            "- `WARNING: Solution optimality conditions` (also `: Before postsolve`) with a table of `num/max` "
            "violations: absolute violations in rows or columns with large numbers. The `relative` numbers in "
            "the same table are what counts.\n"
            "- `WARNING: LP solver claims optimality, but with ... relative ...` and `Model status is "
            "\"Optimal\" since relative violation of tolerances is no more than X`: the relative violations are "
            "at most X times the tolerance. A \"Before postsolve\" one concerns the presolved model only. An X "
            "up to about 10 means the flows, storage levels and costs are accurate to about a millionth of their "
            "size, far below the accuracy of any input data.\n\n"
            "The results are usable. The duals (prices) are less exact than the primal values: small price "
            "differences between equivalent nodes or time steps can be numerical noise.\n\n"
            "The note is printed **once per run**, at the first interior-point solve without crossover, whether "
            "or not HiGHS printed these warnings for it; it covers the warnings of the later solves of the run "
            "too. FlexTool cannot read HiGHS's log. A solve that HiGHS accepted only at a multiple of its "
            "tolerances also gets W-0540, with that multiple.\n\n"
            "**How to fix:** usually nothing. If a certified optimum matters: " + _CROSSOVER_FIX
        ),
    ),
    WarningSpec(
        code="W-0542",
        message="solve '{solve}' not certified optimal by HiGHS; its feasible solution is used",
        title="Near-optimal solve accepted",
        topic=_SOLVER,
        severity=NOTE,
        entityless=True,
        body=(
            "HiGHS ended the solve with model status `Unknown`: after an interior-point solve without crossover, "
            "postsolve left the dual objective slightly inconsistent, so HiGHS cannot certify the optimum. "
            "FlexTool checked the solution itself: the primal solution (the flows, storage levels and "
            "investments the results are made of) is feasible within the tolerances, and the gap between the "
            "primal and dual objectives is within the accepted optimality gap (`FLEXTOOL_ACCEPT_PD_GAP`, by "
            "default 1 %), so the solution is used as near-optimal. The objective can be off the true optimum "
            "by at most that gap. The debug log and the run record (`_run_status.json`) give the numbers. A solve "
            "that fails these checks stops the run with an error instead. Each solve is noted once.\n\n"
            "In a Benders solve the master problem is judged the same way (the debug line names the "
            "`Benders master`). Its objective is the decomposition's lower bound, so a near-optimal master can "
            "make the lower bound, and with it the reported optimality gap, off by up to its primal-dual gap. "
            "The node-group subproblems are not accepted near-optimal: their cuts come from their duals, which "
            "these checks do not judge.\n\n"
            "**How to fix:** usually nothing. If the exact optimum or the prices matter: " + _CROSSOVER_FIX
        ),
    ),
    WarningSpec(
        code="W-0543",
        message="limits and bounds span over 13 decades; small limits may be violated",
        title="Scaling guard: wide span of limits and bounds",
        topic=_SCALING,
        body=(
            "The scaling guard checks the LP the solver gets, after FlexTool's scaling, before the solve starts. "
            "Here the limits and bounds (variable bounds and constraint right-hand sides) span more than 13 "
            "decades: the solver may violate the smallest limits by up to its feasibility tolerance, scaled. The "
            "case is the solve (with the roll or the Benders region). The run log (`_run.log` in the run's "
            "`output_parquet` folder; the debug log with `--debug`) gives the span, the largest and smallest "
            "values and where they are, and how much the smallest limit could be violated; the YAML audit "
            "`solve_data/autoscale_<solve>.yaml` in the work folder has the numbers too. The solve continues. A warning is shown once per run for each solve, Benders region and kind of finding; a "
            "later roll that gets a scale of its own shows it again.\n\n"
            "**How to fix:** a placeholder for \"no limit\" (`1e18`, `1e30`, ...): give `inf` instead. Tiny "
            "values that are really zero: give `0`, or leave the parameter out. Genuinely different scales: "
            "change units, or split the model. If the run log says that Layer 2 widened the span, "
            "`--scaling basic` avoids that. `--scaling-guard off` (`FLEXTOOL_SCALING_GUARD=off`; in the GUI: "
            "Solver options, Scaling guard: Off) hides this check."
        ),
    ),
    WarningSpec(
        code="W-0544",
        message="limits and bounds do not fit the solver's accurate range; solved anyway",
        title="Scaling guard: limits and bounds cannot be scaled",
        topic=_SCALING,
        body=(
            "The limits and bounds of the solve span more than the solver handles accurately at its feasibility "
            "tolerance after FlexTool's scaling (more than 17 decades for HiGHS), or the scale given with "
            "`--user-bound-scale` / `FLEXTOOL_USER_BOUND_SCALE` or `user_bound_scale` in the solver options puts "
            "them outside that range. Under `--scaling-guard error` (the default) this stops the solve; it shows "
            "as this warning under `--scaling-guard warn`, and always for a commercial solver (which gets no "
            "FlexTool scaling). The solve goes on and may violate the smallest limits. The case is the solve "
            "(with the roll or the Benders region). The run log (`_run.log` in the run's `output_parquet` folder; "
            "the debug log with `--debug`) gives the span, the largest and smallest values and where they are, "
            "and how much the smallest limit could be violated; the YAML audit `solve_data/autoscale_<solve>.yaml` "
            "in the work folder has the numbers too.\n\n"
            "**How to fix:** a placeholder for \"no limit\" (`1e18`, `1e30`, ...): give `inf` instead. Tiny "
            "values that are really zero: give `0`, or leave the parameter out. Genuinely different scales: "
            "change units, or split the model. If the run log says that Layer 2 widened the span, "
            "`--scaling basic` avoids that."
        ),
    ),
    WarningSpec(
        code="W-0545",
        message="objective costs span over 13 decades or near zero after scaling",
        title="Scaling guard: objective costs",
        topic=_SCALING,
        body=(
            "After FlexTool's scaling, the costs of the objective span more than 13 decades (the cheapest choices "
            "may be decided by rounding), or the smallest scaled cost is below 10 times the dual feasibility "
            "tolerance (the solver may treat it as zero). The case is the solve (with the roll or the Benders "
            "region). The run log (`_run.log` in the run's `output_parquet` folder; the debug log with `--debug`) "
            "gives the span and the objective terms at each end; the YAML audit `solve_data/autoscale_<solve>.yaml` "
            "in the work folder has the numbers too. The solve continues.\n\n"
            "**How to fix:** check the objective terms the run log names (their units, or values that are "
            "really zero). `--scaling-guard off` (`FLEXTOOL_SCALING_GUARD=off`; in the GUI: Solver options, "
            "Scaling guard: Off) hides this check."
        ),
    ),
    WarningSpec(
        code="W-0546",
        message="coefficient terms HiGHS drops or refuses",
        title="Scaling guard: coefficients HiGHS drops or refuses",
        topic=_SCALING,
        body=(
            "After FlexTool's scaling, some constraint coefficients are 1e-9 or less (HiGHS drops them from the "
            "model) or 1e15 or more (HiGHS refuses such a model). The case is the solve (with the roll or the "
            "Benders region). The run log (`_run.log` in the run's `output_parquet` folder; the debug log with "
            "`--debug`) gives the values and where they are; the YAML audit `solve_data/autoscale_<solve>.yaml` "
            "in the work folder has the numbers too. HiGHS equilibrates "
            "the matrix itself; the solve continues.\n\n"
            "**How to fix:** check the inputs behind the coefficients the run log names (their units, or "
            "values that are really zero). `--scaling-guard off` (`FLEXTOOL_SCALING_GUARD=off`; in the GUI: "
            "Solver options, Scaling guard: Off) hides this check."
        ),
    ),
    WarningSpec(
        code="W-0547",
        message="scaling guard could not run{why}; solves go on unchecked",
        title="Scaling guard could not run",
        topic=_SCALING,
        entityless=True,
        body=(
            "The scaling guard could not judge a solve: the range readout of the LP failed, or the check itself "
            "failed. The solves go on without the check. It is shown once per run; the debug log has the "
            "details.\n\n"
            "**How to fix:** nothing is needed for the solve. If it repeats, report it with the debug log "
            "(`--debug`)."
        ),
    ),
    WarningSpec(
        code="W-0550",
        message="warm-start basis not {step} for solve '{solve}'; {effect}",
        title="Warm-start basis not used",
        topic=_WARM,
        entityless=True,
        body=(
            "The run has warm start on (`--warm-start` / `FLEXTOOL_WARM_START=1`), and FlexTool could not use the "
            "cached HiGHS basis of the solve: either loading the basis into the solve failed (`not loaded`: the "
            "solve ran from scratch) or saving the basis of the finished solve failed (`not saved`: a later "
            "solve of the same model, in this run or a later one sharing the basis cache, starts without it). "
            "The results are not affected; only the solve time can be longer. The rolls of a rolling solve share "
            "one line; the debug log has the error of each.\n\n"
            "**How to fix:** usually nothing. If it happens in every run, check that the basis cache folder "
            "(`--basis-cache-dir`, by default `<work folder>/basis_cache`) is writable and its files are not "
            "damaged (deleting the folder is safe), and report it with the debug log (`--debug`)."
        ),
    ),
    WarningSpec(
        code="W-0551",
        message="save-memory mode: every solve is rebuilt and solved by HiGHS in a separate process",
        title="Save-memory mode",
        topic=_WARM,
        severity=NOTE,
        entityless=True,
        body=(
            "The run has `--save-memory` / `FLEXTOOL_SAVE_MEMORY=1` on. Each solve then builds its LP from scratch, "
            "writes it to an MPS file and lets HiGHS solve it in a separate process, so the memory HiGHS needs "
            "while solving is not added to this process's memory. An LP is not reused between solves (warm reuse "
            "is off), and each solve takes some tens of seconds more for the file I/O. The note is printed once "
            "per run.\n\n"
            "**How to fix:** nothing, if the mode was meant (for models that run out of memory otherwise). For "
            "faster solves when memory is enough, run without `--save-memory` and unset `FLEXTOOL_SAVE_MEMORY`."
        ),
    ),
    WarningSpec(
        code="W-0552",
        message="warm start is not available for solver '{solver}'; every solve is built from scratch",
        title="No warm start for this solver",
        topic=_WARM,
        severity=NOTE,
        entityless=True,
        body=(
            "Reusing the LP of an earlier solve (and the warm-start basis cache) works with HiGHS only. With "
            "another solver every solve builds its LP from scratch, so a run with many solves (for example the "
            "rolls of a rolling solve) takes longer than with HiGHS. The results are not affected. The note is "
            "printed once per run.\n\n"
            "**How to fix:** nothing, if the solver was meant. For warm reuse, use HiGHS (the solve's `solver`)."
        ),
    ),
    WarningSpec(
        code="W-0553",
        message="warm reuse is off (warm=False); HiGHS solves run in a separate process",
        title="Warm reuse off",
        topic=_WARM,
        severity=NOTE,
        entityless=True,
        body=(
            "The run was started with `warm=False` (`run_chain_from_db` / `run_orchestration` used from Python), "
            "so no LP is reused between solves. Each HiGHS solve then builds its LP from scratch, writes it to an "
            "MPS file and is solved by HiGHS in a separate process (as in save-memory mode), which keeps the "
            "memory of this process low. Each solve takes some tens of seconds more for the file I/O. The results "
            "are not affected. The note is printed once per run.\n\n"
            "**How to fix:** nothing, if it was meant. For faster solves, leave `warm` at its default (`True`)."
        ),
    ),
    WarningSpec(
        code="W-0560",
        message="the results lack {steps} of solve '{solve}' ({periods})",
        title="Time steps that no solve realizes",
        topic=_SOLVES,
        entityless=True,
        body=(
            "The named solve has periods in its `realized_periods` with time steps that no roll of it, and no other solve "
            "of the run, realizes. The results have no values for these time steps, and their costs and energy are not in "
            "the totals. This happens when the solve is contained in another one (`contains_solves`) that does not have "
            "that time: a contained solve gets the time that the rolls above it realize, and the periods that a single "
            "solve above it realizes or hands down (`plans_to_lower_solve_periods`). The debug log gives the time steps. "
            "The time that a `rolling_duration` cuts off is not reported.\n\n"
            "**How to fix:** give the containing solve the missing periods, and a timeset that covers the time of the "
            "contained solve (`period_timeset`; its time steps may be longer, `new_stepduration`). If the time is left out "
            "on purpose, take it out of the contained solve (`realized_periods`, `period_timeset`)."
        ),
    ),
    WarningSpec(
        code="W-0561",
        message="solve '{solve}' runs its periods as {used}; its {parameter} has {given} "
                "(from a 3.x workbook: import again)",
        title="A map has the periods in another order than the run",
        topic=_SOLVES,
        entityless=True,
        body=(
            "The order of the periods of a solve is the order of time: storages, investments, lifetimes and discounting follow "
            "it. The period arrays of the solve set it (`invest_periods`, `realized_periods`, `realized_invest_periods` and "
            "`plans_to_lower_solve_periods`), and `period_timeset` where they do not contradict it. The named map has the periods in "
            "another order, which the run does not use. The debug log gives both orders in full.\n\n"
            "**How to fix:** if the run has the order of time, put the periods of the map in the same order. If not, list the periods in "
            "the order of time in the period arrays.\n\n"
            "**If the database was imported from a FlexTool 3.x workbook**, import the workbook again, or put the arrays in the order of "
            "time. FlexTool 4.8.4 and 4.9.0 put the periods of `period_timeset` in the order of time, but left the arrays in the order "
            "of the sheet. The run now follows the arrays, so its results can be wrong although those of the earlier versions were right."
        ),
    ),
    WarningSpec(
        code="W-0562",
        message="solves '{first}' and '{second}' order the periods {one} and {two} differently",
        title="Two solves have the periods in different orders",
        topic=_SOLVES,
        entityless=True,
        body=(
            "The order of the periods of a solve is the order of time, and the two named solves of the run contradict each other. "
            "Each solve runs in its own order. The years of the run, which the discounting and the lifetimes use, are counted in "
            "the order in which the solves of the run first have the periods. The warning names the first such pair only; the debug "
            "log gives the whole order of both solves.\n\n"
            "**How to fix:** list the periods in the order of time in the period arrays (`realized_periods`, `invest_periods`, "
            "`realized_invest_periods`, `plans_to_lower_solve_periods`) of every solve, and in `period_timeset`."
        ),
    ),
    WarningSpec(
        code="W-0563",
        message="solve '{later}' plans {periods} again after '{earlier}'{more}: storages can add free energy",
        title="A solve holds time that an earlier solve has realized",
        topic=_SOLVES,
        body=(
            "A later solve holds periods that an earlier solve has realized, and it does not realize them itself. Both are in the `solves` of "
            "the model, or in the `contains_solves` of the same solve. It plans them anew, without regard to what was realized. The named storages are bound over the periods "
            "(`storage_binding_method`), so they can be filled in the repeated time and emptied in the time that the later solve realizes. "
            "This energy is in the results, but not its fuel, its costs or its emissions. The level of the storage jumps between the two "
            "solves, by at most what the storage holds. The warning names the first such pair of solves; the debug log names them all. "
            "Where `co2_max_annual`, `price_ladder_annual`, `max_cumulative_flow` or `min_cumulative_flow` of a flow group, or a *period_total* "
            "user constraint applies in the repeated time, the run stops with an error instead.\n\n"
            "**How to fix:** let each solve start at the first hour that it realizes: take the periods that an earlier solve has realized "
            "out of its `period_timeset` and its other period parameters. Its storages then start from the realized level. Periods after "
            "the realized ones (look-ahead) can stay. See [Solve sequences](../how_to/solve_sequences.md)."
        ),
    ),
    WarningSpec(
        code="W-0564",
        message="solve '{later}' runs {early} after '{earlier}' has run {late}: the storage level jumps",
        title="Solves in reverse order of time",
        topic=_SOLVES,
        body=(
            "The solves run in the order of the `solves` of the model, and the named later solve realizes a period that lies before one that "
            "the earlier solve has realized. The named storages are bound over the periods (`storage_binding_method`), and their level "
            "cannot go from one solve to the next: the later period did not start from the end of the earlier one, as that had not been "
            "solved. The results have a jump of the level there, which is energy that comes from nowhere or is lost. The warning names the "
            "first such pair of solves; the debug log names them all.\n\n"
            "The order of time is that of the period arrays of the solves (`realized_periods`, `invest_periods`, `realized_invest_periods`, "
            "`plans_to_lower_solve_periods`) and of `periods_available` of the model. Where they do not tell how the two periods follow each "
            "other, there is no warning.\n\n"
            "**How to fix:** put the solves in the order of their periods in the `solves` of the model. If the two periods are not in "
            "this order in time, correct the arrays."
        ),
    ),
    WarningSpec(
        code="W-0565",
        message="solve '{solve}' runs {periods} without a plan from '{above}'",
        title="A contained solve runs without a plan",
        topic=_SOLVES,
        severity=NOTE,
        entityless=True,
        body=(
            "The named solve is contained in another one (`contains_solves`), which holds its periods but lists none of them in "
            "`plans_to_lower_solve_periods` (nor in `realized_periods` or `realized_invest_periods`). It runs these periods without a plan: no "
            "storage levels, use or prices, and no planned CO2. Its storages go on from the level that the solves before it realized, "
            "and the limits hold as in a solve of its own.\n\n"
            "**How to fix:** nothing, if it was meant. Otherwise add the periods to `plans_to_lower_solve_periods` of the containing solve."
        ),
    ),
    WarningSpec(
        code="W-0570",
        message="benders solve '{solve}' is last, final solve off: its periods have no dispatch results",
        title="Benders solve without dispatch results",
        topic=_OUTPUTS,
        entityless=True,
        body=(
            "The named solve is decomposed with Benders (`decomposition` = `benders`), it is the last solve of the "
            "run, and its final solve is off (`--benders-final-solve off` / `FLEXTOOL_BENDERS_FINAL_SOLVE=off`). "
            "The final solve is what solves the whole model once with the investments the Benders solve found, "
            "and it is what writes the dispatch of the solve. Without it the Benders solve writes its investment "
            "results: the investment and retirement decisions, the capacity tables and the investment and fixed "
            "costs. Its periods have no dispatch: the dispatch tables (flows, node balances, prices, storage, "
            "slacks, emissions) have no rows for them and their operation and penalty costs are empty. The "
            "earlier solves' results are written as usual. When the Benders solve is the run's only solve, the "
            "tables of the dispatch and every table per time step are not written at all, the cost tables have "
            "only the investment and fixed cost categories, and `summary_solve` gives the Benders upper bound "
            "as the objective and only the investment and fixed cost lines. Without an incumbent (no Benders "
            "result) nothing is written. The run ends normally.\n\n"
            "**How to fix:** drop `--benders-final-solve off` (and unset `FLEXTOOL_BENDERS_FINAL_SOLVE`) if the "
            "whole model fits in memory. If it does not, add a dispatch solve after the Benders solve (for "
            "example a rolling solve): it receives the investments and writes the dispatch."
        ),
    ),
    WarningSpec(
        code="W-0571",
        message="investment marginal values of benders solve '{solve}' are not in the results",
        title="Benders solve without investment marginal values",
        topic=_OUTPUTS,
        severity=NOTE,
        entityless=True,
        body=(
            "The named solve is decomposed with Benders and its final solve is off (`--benders-final-solve off` / "
            "`FLEXTOOL_BENDERS_FINAL_SOLVE=off`). The solve writes its investment and retirement decisions, their "
            "costs and its objective; its dispatch comes from the solves after it. The marginal values of the "
            "investments (the `*_invest_marginal__d` and `dual_invest_*` tables) come only from a solve of the whole "
            "model, which the final solve is, so they are not written for this solve. FlexTool does not "
            "estimate them from the decomposition.\n\n"
            "**How to fix:** drop `--benders-final-solve off` (and unset `FLEXTOOL_BENDERS_FINAL_SOLVE`) if the "
            "whole model fits in memory."
        ),
    ),
    WarningSpec(
        code="W-0572",
        message="final solve of benders solve '{solve}' {problem}",
        title="Final solve of a Benders solve failed or disagrees",
        topic=_OUTPUTS,
        entityless=True,
        body=(
            "After a Benders solve, FlexTool solves the whole model once with the Benders investments fixed (the "
            "final solve) and writes the solve's results from it. The line says what went wrong:\n\n"
            "* **failed**: the final solve did not end with an accepted solution (infeasible, unbounded, a time "
            "limit, the separate solver process of `--save-memory` stopped or was killed, or the whole model did "
            "not fit in memory while FlexTool built or scaled it or read its solution: then the line says *out of "
            "memory*). The run still ends "
            "normally, since the Benders result itself is valid. A solver that runs in FlexTool's own process "
            "(without `--save-memory`) and is stopped by the operating system for lack of memory stops the run: "
            "use `--save-memory` when the whole model is close to the memory available. A configuration, licence or internal error in the final solve (an option the solver "
            "refuses, a missing solver or licence) is not this warning: it stops the run with an error, as "
            "without Benders. "
            "The Benders solve writes its investments and their costs (as with `--benders-final-solve off`, see "
            "W-0570): later solves give the dispatch of the periods they realize; a period only the Benders solve "
            "realizes has no dispatch rows, and a run whose only solve it is writes the investment results "
            "only.\n"
            "* **objective outside the Benders bounds**: the final solve's objective is not between the lower and "
            "upper bound of the Benders solve (the line gives the three values). The results of the final solve "
            "are written. The decomposed and the whole model then do not agree on the cost of the same "
            "investments.\n\n"
            "The Benders incumbent is a feasible plan of the whole model, so the final solve should always find a "
            "solution at most the upper bound. A failure points to numerical trouble (scaling) or to a problem in "
            "the decomposition.\n\n"
            "**How to fix:** out of memory: `--benders-final-solve off` (`FLEXTOOL_BENDERS_FINAL_SOLVE=off`) "
            "skips the final solve; add a dispatch solve after the Benders solve to get the dispatch. Otherwise "
            "check "
            "the solver log of the final solve and the scaling lines (`--debug` shows "
            "more). Try the solve without decomposition (`decomposition` = `none`) on a smaller case; if the "
            "two disagree, report it with the debug log."
        ),
    ),
    WarningSpec(
        code="W-0580",
        message="rolling '{solve}': instance start unknown; storage closes at the carry",
        title="Rolling solve: start level of an instance not known",
        topic=_STORAGE,
        body=(
            "In a rolling solve, the storages with `bind_within_solve` continue each roll from the level the "
            "previous roll realised, and the closing roll ends them at the level the instance (one run of the "
            "rolling solve within its upper-level solve) started from. That start level was not recorded for this instance, so the "
            "closing roll ends at the carried level instead: the storage does not return to its start over the "
            "instance. The debug log names the closing roll.\n\n"
            "**How to fix:** usually nothing; report it with the debug log (`--debug`) if the storage balance "
            "over the instance matters."
        ),
    ),
    WarningSpec(
        code="W-0581",
        message="rolling '{solve}': no start for upper-fixed storage; first roll cycles",
        title="Nested rolling solve: no start level for the first roll",
        topic=_STORAGE,
        body=(
            "The storages are fixed by the upper-level solve (a nested solve), but neither that solve "
            "gives them a start level for the first roll nor do they have `storage_state_start` with a "
            "`storage_start_end_method` that fixes the start. The first roll then cycles on itself: it ends at "
            "the level it starts from. The debug log names the roll.\n\n"
            "**How to fix:** set `storage_state_start` and `storage_start_end_method` `fix_start` on the storages, "
            "so the first roll starts from a known level."
        ),
    ),
    WarningSpec(
        code="W-0582",
        message="rolling '{solve}': period start unknown; storage closes at the carry",
        title="Rolling solve: start level of a period not known",
        topic=_STORAGE,
        body=(
            "The rolls of the rolling solve continue a period that an earlier roll started (storages with "
            "`bind_within_period`, `bind_within_timeblock` or `bind_intraperiod_blocks`), but the level the "
            "storage started the period at was not recorded. The roll continues the period from the carried level "
            "and closes it there, so the storage does not return to the period's start level. The debug log "
            "names the roll and the period.\n\n"
            "**How to fix:** usually nothing; report it with the debug log (`--debug`) if the storage balance "
            "over the period matters."
        ),
    ),
    WarningSpec(
        code="W-0583",
        message="storage fix_start in '{solve}' differs from the upper solve's level",
        title="Nested solve: fix_start differs from the upper plan",
        topic=_STORAGE,
        body=(
            "The storages are fixed by an upper-level solve (`storage_nested_method`), and the lower "
            "solve starts them from their explicit start (`storage_start_end_method` `fix_start` or "
            "`fix_start_end`, at the start of the model) instead of the level the upper solve planned. After the "
            "solve, the two start levels differ: the storage capacity or the start share is not the same in the "
            "two solves. The difference is energy the lower solve gets or loses against the upper plan. The "
            "debug log gives both levels per node (MWh).\n\n"
            "**How to fix:** check that the storage capacity at the start (existing and invested) is the same in "
            "the lower solve as in the upper-level solve."
        ),
    ),
    WarningSpec(
        code="W-0584",
        message="retirement option without existing capacity or an investment option",
        title="Retirement option with nothing to retire",
        topic=_LIFETIME,
        body=(
            "The entity has a retirement option (`invest_method`) but no `existing` capacity in any period (none "
            "given, or 0 everywhere) and no investment option. Only existing capacity and capacity the model "
            "builds can be retired, so there is no retirement variable; retired-capacity terms of user "
            "constraints and group retirement limits are 0. Each entity is named once per run.\n\n"
            "**How to fix:** give the entity `existing` capacity (a storage `number_of_existing_storages`) or an "
            "investment option, or choose an `invest_method` without retirement."
        ),
    ),
    WarningSpec(
        code="W-0585",
        message="capacity margin relative_of_peak_demand without demand; margin 0",
        title="Relative capacity margin without demand",
        topic=_INPUTS,
        body=(
            "The group has `capacity_margin_method` `relative_of_peak_demand` and a positive "
            "`capacity_margin_relative`, but its nodes have no demand in some investment period: the peak demand "
            "is 0 there, so the margin there is 0. The debug log names the periods.\n\n"
            "**How to fix:** check the demand (`inflow`) of the group's nodes in those periods, or give the "
            "margin with `capacity_margin_method` `absolute`."
        ),
    ),
    WarningSpec(
        code="W-0586",
        message="reserve group has no nodes in the solve; its reserve is left out",
        title="Reserve group without nodes",
        topic=_INPUTS,
        body=(
            "The group has a `reserve_method` other than `no_reserve`, but no node in the solve (no `group__node` "
            "row). No node of the group can hold its reserve, so its reserve requirements are left out of the "
            "solve. Each group is named once per run.\n\n"
            "**How to fix:** add the group's nodes (`group__node`), or remove the reserve from the group."
        ),
    ),
    WarningSpec(
        code="W-0587",
        message="stochastic-time {parameter} has no folded value in the solve; not applied",
        title="Stochastic-time value outside the solve's use",
        topic=_INPUTS,
        body=(
            "The entity has a stochastic-time value (a map over branches and time) of the parameter, but the "
            "solve does not use the parameter for it (the entity is outside the solve's use of the parameter), "
            "so the value has no folded row in the solve and is not applied. Each entity is named once per run "
            "and parameter.\n\n"
            "**How to fix:** nothing, if the value is not meant for this solve; otherwise check that the entity "
            "takes part in the solve with the parameter."
        ),
    ),
    WarningSpec(
        code="W-0588",
        message="realization '{solve}' keeps nothing of '{parent}': its results do not depend on it",
        title="Realization solve that inherits nothing",
        topic=_SOLVES,
        severity=NOTE,
        entityless=True,
        body=(
            "The realization solve takes from its stochastic solve only the investments, and here the stochastic "
            "solve decides none (no `invest_periods` or `realized_invest_periods`; a rolling solve builds no "
            "investment in its rolls). The units online are decided again with the realized data, storage and the "
            "other states continue from the previous realization, not from the stochastic solve, and reserve is "
            "met again with the realized data. So the realized results do not depend on the stochastic solve, and "
            "its forecasts only change its own results. The realization of a single solve dispatches its committed "
            "window with the realized data and no look-ahead, and a realization solve you "
            "configure yourself dispatches as you configured it. The note is printed once per realization solve.\n\n"
            "**How to fix:** nothing, if that is meant. For a commitment made against the forecasts that holds in "
            "the realization, make the solve a market design (`solve_mode` `market_design`): a stochastic stage "
            "that fixes the units online of a group (`fixes`) and a realization stage. For a rolling solve, "
            "`dispatch_realization_method` *within_solve* realizes each jump in the roll itself and looks ahead "
            "with the forecasts."
        ),
    ),
    WarningSpec(
        code="W-0592",
        message="an outage ended an obligation carried over from an earlier solve",
        title="Outage ends a carried obligation",
        topic=_SOLVES,
        severity=NOTE,
        body=(
            "An earlier solve started these units, or left them ramping down. Their minimum up-time, or "
            "ramp-down limit, would have kept them running into time steps where they cannot run: their "
            "capacity derated by `availability` there is below the minimum load of the units the obligation "
            "keeps online (for the ramp-down limit, the flow their capacity allows there is below what the limit "
            "asks for). That solve could not see the outage, because it lay "
            "beyond its horizon or only the realized data have it. FlexTool ends the carried obligation at the "
            "first such step, and the rest of its minimum up-time is dropped. (The units online that a market stage "
            "fixed are lowered to what such a step allows instead, note W-0599.) A solve that sees an outage coming still keeps the minimum up-time: it does not start a unit it "
            "cannot keep. The debug log gives the solve and the step of each unit. The note is printed once per "
            "run.\n\n"
            "**How to fix:** nothing, if the outage could not be foreseen. If it was planned, make sure the "
            "solve that starts the unit sees it: give it in the stochastic solve's forecasts, or lengthen "
            "`rolling_solve_horizon`."
        ),
    ),
    WarningSpec(
        code="W-0593",
        message="solve '{solve}' has dispatch_realization_method deterministic: forecasts not solved",
        title="Deterministic solve with stochastic branches",
        topic=_SOLVES,
        entityless=True,
        body=(
            "The solve is a dispatch solve with `stochastic_branches`, and its `dispatch_realization_method` is "
            "`deterministic` (the default of a dispatch solve since FlexTool 4.7.0; an investment solve, a solve "
            "that is not rolling and has `invest_periods` or `realized_invest_periods`, does not read the method "
            "and always solves its forecasts). It is solved with the data of the `realized: yes` "
            "branch only, as one "
            "timeline: each time step reads the realized series that covers it (where several do, the one made "
            "nearest to the start of the solve, or of the roll in a rolling solve). The forecasts "
            "and the realization solve are ignored. Without a "
            "`realized: yes` branch, or at a time step no realized series covers, the run stops with an error.\n\n"
            "**How to fix:** set `dispatch_realization_method` to `within_solve` to solve the forecasts, or make the "
            "solve a market design (`solve_mode` `market_design`) with a stochastic stage."
        ),
    ),
    WarningSpec(
        code="W-0639",
        message="investment solve '{solve}': investments branch at its first period (expert option)",
        title="Investments branch at the first period",
        topic=_SOLVES,
        entityless=True,
        body=(
            "The solve is an investment solve with `invest_solve_branching_method` "
            "`investments_at_reveal_period`, and its forecasts start at its first period. Every forecast then "
            "invests and operates on its own from the start, as one deterministic solve per forecast weighted "
            "together (the wait-and-see value of the forecasts). No decision is shared, so nothing can be "
            "realized: the solve gets no realization dispatch, and the normal results hold no investment or "
            "operation of the forecasts. They are written only by the `model.output_horizon` dump.\n\n"
            "**How to fix:** nothing, if the wait-and-see value is intended. To decide one investment for every "
            "forecast at the first period, set `investments_after_reveal_period` (or leave the setting out: "
            "`operations_only`); to learn after a first period, start the forecasts at a later period."
        ),
    ),
    WarningSpec(
        code="W-0641",
        message="solve '{solve}' dispatches {periods} on investments it does not realize",
        title="Dispatch on investments that are not realized",
        topic=_SOLVES,
        entityless=True,
        body=(
            "The solve realizes the dispatch of the named periods (`realized_periods`) and decides their "
            "investments itself (`invest_periods`), but does not realize those investments: the periods are not in "
            "its `realized_invest_periods` (and no earlier solve realizes them). The reported dispatch of these "
            "periods ran on investments that are not reported as realized: the investment results and costs leave "
            "them out, and a later solve does not start from them.\n\n"
            "**How to fix:** add the periods to the solve's `realized_invest_periods` to report the investments the "
            "dispatch used, or leave them out of its `realized_periods` if they are look-ahead only."
        ),
    ),
    WarningSpec(
        code="W-0595",
        message="blend of unequal blocks in '{solve}': storage window not used",
        title="Storage window ignored: a blend of blocks of different lengths",
        topic=_STORAGE,
        body=(
            "The solve has a `representative_period_storage_window`, and some base period (named as "
            "period/base period) is blended from representative blocks of different durations. The window cuts "
            "each block from its start and lines the blocks up by position, which needs blocks of one length, so "
            "the solve bounds its *_blended_weights storages with each block's highest and lowest level over the "
            "whole block, as without a window (valid for any lengths, less tight).\n\n"
            "**How to fix:** give the blocks of each blend the same length (`timeset_duration`), or leave "
            "`representative_period_storage_window` empty."
        ),
    ),
    WarningSpec(
        code="W-0596",
        message="age ignored: existing capacity is given per period",
        title="Age ignored: existing capacity given per period",
        topic=_LIFETIME,
        body=(
            "The entity has an `age_at_model_start` or a `build_year`, and its `existing` (a storage's "
            "`number_of_existing_storages`) is a period map. A period map is the existing capacity of each period: "
            "lifetime and age never end it, so the age is not used. The age and `lifetime_technical` end only a "
            "constant `existing`. The warning names a storage once, by its storage name, and is printed once per "
            "run.\n\n"
            "**How to fix:** remove the age if the period map is the schedule you want; or give a constant "
            "`existing` with its age, to let the capacity end at the end of its life."
        ),
    ),
    WarningSpec(
        code="W-0597",
        message="compliance fee 0 makes a hard side of the user constraint free",
        title="Compliance fee 0 on a hard side of a user constraint",
        topic=_INPUTS,
        body=(
            "The user constraint has `fee_above` or `fee_below` 0 (as a constant, or as an unlimited ladder tier) on "
            "a side that its `sense` makes hard: `fee_above` on a *less_than* or *equal* constraint, `fee_below` on "
            "a *greater_than* or *equal* constraint. Deviating on that side costs nothing, so the constraint no "
            "longer limits anything there. The warning is printed once per run; the debug log names the side.\n\n"
            "**How to fix:** give the fee the price of deviating, or leave the fee out to keep the limit hard. A "
            "free first tier with a finite quantity (a dead band) does not warn."
        ),
    ),
    WarningSpec(
        code="W-0599",
        message="fixes of earlier market stages lowered to the data of '{solve}'",
        title="Market stage: a fix lowered to the stage's data",
        topic=_SOLVES,
        severity=NOTE,
        body=(
            "A stage of a market design holds the units online and the flows that earlier stages fixed, but its own "
            "data allow less at some time steps: a lower `availability` or profile (a newer forecast), an outage "
            "that leaves fewer units able to run at their `min_load`, or a fix averaged onto a step of another "
            "length. FlexTool lowers each such fix to what the stage allows, keeping its sign: a flow to the "
            "capacity times availability or to the profile limit, the units online to the units available, and "
            "where a unit's fixed flow is below the `min_load` of its fixed units online, the units online to those "
            "the flow can keep running (and the flow to what they can produce; also where a fixed output is below "
            "its `min_share_of_min_load` share of that `min_load`). A flow fix below a `lower_limit` or `fixed` "
            "profile is released: the stage decides it. The stage starts from the realized storage levels, so a "
            "fixed discharge (charge) that would take a storage below its minimum (above its maximum) is lowered "
            "until the level stays within them; where the storage also has flows the stage decides freely, or "
            "several fixed flows could be lowered, the flow and online fixes of the storage's units and connections "
            "are released "
            "for the rest of their fixing window. A fixed reserve award is lowered to what the unit or connection "
            "can hold in the stage (`max_share` of its capacity times `availability`). A lowered fix stays lowered "
            "for the later stages. The run log "
            "gives each lowered or released fix: the roll, the time step, the value before and after, and the "
            "limit.\n\n"
            "**How to fix:** nothing, if the later stage's data are meant to differ. Otherwise check the "
            "`availability`, the profiles and the step lengths (`new_stepduration`) of the stages, or keep the "
            "entity out of the stage's `fixes` group (for example wind and solar units)."
        ),
    ),
    WarningSpec(
        code="W-0653",
        message="compliance fee 0 makes the flow group's flow limit free",
        title="Compliance fee 0 on a flow-group limit",
        topic=_INPUTS,
        body=(
            "The flow group has `fee_above_max_cumulative_flow`, `fee_below_min_cumulative_flow`, "
            "`fee_above_max_instant_flow` or `fee_below_min_instant_flow` 0 (as a constant, or as an unlimited ladder "
            "tier). Going above the max (or below the min) costs nothing, so the limit no longer limits anything "
            "there. The warning is printed once per run; the debug log names the fee.\n\n"
            "**How to fix:** give the fee the price of the violation, or leave the fee out to keep the limit hard. A "
            "free first tier with a finite quantity (a dead band) does not warn."
        ),
    ),
    WarningSpec(
        code="W-0655",
        message="emissions above co2_max_cumulative: {tonnes} t CO2 by the end of {period}, limit {limit} t",
        title="CO2 emissions above the cumulative cap at the end of the run",
        topic=_SOLVES,
        body=(
            "The run emitted more CO2 than the group's `co2_max_cumulative` allows. The line gives the tonnes of all represented "
            "years up to the end of the period of the limit. Each solve keeps to its part of the limit, so this happens when "
            "the limit is negative (net removal) and the scenario's solves do not realize all the periods that they hold: "
            "each removes the part of its own time.\n\n"
            "**How to fix:** let the scenario's solves realize all the periods, or give the limit that belongs to the periods "
            "they realize."
        ),
    ),
    WarningSpec(
        code="W-0656",
        message="compliance fee 0 makes the group's CO2 cap free",
        title="Compliance fee 0 on a CO2 cap",
        topic=_INPUTS,
        body=(
            "The group has `fee_above_co2_max_annual` or `fee_above_co2_max_cumulative` 0 (as a constant, or as an "
            "unlimited ladder tier). Emitting above the cap costs nothing, so the cap no longer limits anything there. "
            "The warning is printed once per run; the debug log names the fee.\n\n"
            "**How to fix:** give the fee the price of an excess tonne (e.g. the excess-emission penalty), or leave "
            "the fee out to keep the cap hard. A free first tier with a finite quantity (a dead band) does not warn."
        ),
    ),
    WarningSpec(
        code="W-0654",
        message="compliance fee 0 makes a hard side of the profile free",
        title="Compliance fee 0 on a hard side of a profile",
        topic=_INPUTS,
        body=(
            "A `unit__node__profile`, `connection__profile` or `storage__profile` link has `fee_above` or "
            "`fee_below` 0 (as a constant, or as an unlimited ladder tier) on a side that its `profile_method` makes "
            "hard: `fee_above` on an *upper_limit* or *fixed* profile, `fee_below` on a *lower_limit* or *fixed* "
            "profile. Deviating on that side costs nothing, so the profile no longer limits anything there. The "
            "warning is printed once per run (the profiled flow or storage state); the debug log names the side.\n\n"
            "**How to fix:** give the fee the price of deviating, or leave the fee out to keep the profile hard. A "
            "free first tier with a finite quantity (a dead band) does not warn."
        ),
    ),
    WarningSpec(
        code="W-0643",
        message="life extension not used: existing capacity is given per period",
        title="Life extension of an existing schedule not used",
        topic=_LIFETIME,
        body=(
            "The entity has `life_extension_cost` and `life_extension_years`, and its `existing` (a storage's "
            "`number_of_existing_storages`) is a period map. A period map is the existing capacity of each period: "
            "it has no end of life, so it is never extended. Only capacity the model builds, which has its own end "
            "of life, can be extended. The warning names a storage once, by its storage name, and is printed once "
            "per run.\n\n"
            "**How to fix:** remove the life extension if the period map is the schedule you want; or give a "
            "constant `existing` with its age and `lifetime_technical`, so that it reaches an end of life that "
            "can be extended."
        ),
    ),
    WarningSpec(
        code="W-0645",
        message="storage plan above the capacity of '{solve}': clipped",
        title="Nested solve: the storage plan exceeds the capacity",
        topic=_STORAGE,
        body=(
            "A solve with representative periods hands its storage level plan to this solve "
            "(`plans_to_lower_solve_periods`, `storage_nested_method`), and at a horizon end the planned level is "
            "above the storage capacity this solve has in that period (or below 0). The target is clipped to the "
            "capacity. The debug log gives the planned level, the capacity and the difference per node (MWh). "
            "Typically the upper solve invests in the storage in a period it does not realise "
            "(`realized_invest_periods`), so this solve does not have that capacity, or the capacity data differ "
            "between the solves.\n\n"
            "**How to fix:** realise the upper solve's investments in the periods it hands plans for, or give both "
            "solves the same storage capacity."
        ),
    ),
    WarningSpec(
        code="W-0646",
        message="storage shortfall priced at half penalty_up in '{solve}'",
        title="Nested solve: default shortfall price of follow_quantity",
        topic=_STORAGE,
        severity=NOTE,
        body=(
            "These storages have `storage_nested_method` *follow_quantity* and no "
            "`storage_nested_shortfall_penalty`: each MWh they end a horizon below the upper solve's planned level "
            "costs half the `penalty_up` of their node. That keeps a shortfall cheaper than lost load.\n\n"
            "**How to fix:** give `storage_nested_shortfall_penalty` (CUR/MWh, constant or per period), for "
            "example the value of stored energy in the season."
        ),
    ),
    WarningSpec(
        code="W-0647",
        message="storage shortfall price at or above the node's penalty_up in '{solve}'",
        title="Nested solve: shortfall price at or above penalty_up",
        topic=_STORAGE,
        body=(
            "The `storage_nested_shortfall_penalty` of these *follow_quantity* storages is at least the "
            "`penalty_up` of their node: the solve then prefers lost load (the node's upward slack) to ending a "
            "horizon below the upper solve's planned level.\n\n"
            "**How to fix:** give a `storage_nested_shortfall_penalty` below the node's `penalty_up`, or leave it "
            "empty for half of it."
        ),
    ),
    WarningSpec(
        code="W-0669",
        message="solve '{solve}' has no prices to hand on for a fix_price storage",
        title="Nested solve: no price of stored energy from a solve without prices",
        topic=_STORAGE,
        body=(
            "These storages have `storage_nested_method` *fix_price*: the solves below take the price of the stored energy "
            "from this solve, and it has none. A solve with integer variables (start-ups, lines in whole units, *exclusive_mip*, "
            "`large_failure_method` *exact_subunit*) has prices only from HiGHS, which solves it once more with the integers fixed: there are none "
            "when that second solve fails (W-0670), or with a commercial solver. The solves "
            "below get no price from it. They value the energy at the end of a horizon as `storage_solve_horizon_method` says, or not at all, "
            "and may empty the storage there; where a solve further up hands prices too, they use those.\n\n"
            "**How to fix:** solve it with HiGHS, leave the integers out of this solve (`reduce_unit_detail_method` "
            "*integers*, `reduce_network_detail_method` *whole_units*), or use `storage_nested_method` *fix_quantity* or *fix_usage*."
        ),
    ),
    WarningSpec(
        code="W-0670",
        message="solve '{solve}' has integers and no prices: the solve with the integers fixed failed ({why})",
        title="Integers: no prices, because the second solve failed",
        topic=_SOLVER,
        entityless=True,
        body=(
            "The prices of a solve with integer variables come from a second solve, in which every integer is fixed at its value. HiGHS "
            "found no solution of it that can be used, for example because of a time or iteration limit, or because it is infeasible within the "
            "solver's tolerances, or its process (`--save-memory`) was stopped, for example out of memory. Or its solution costs more than that of the "
            "integer solve, because the integers were not close enough to whole numbers (a large `mip_feasibility_tolerance`). The results are those of the integer solve: they are valid, but prices and other marginal values are "
            "empty, and no storage price goes to the solves below. The rolls of a rolling solve share one line; the debug log has the "
            "status of each.\n\n"
            "**How to fix:** if a limit stopped it, raise the limit: the second solve gets `time_limit` once more. Leave `mip_feasibility_tolerance` at its default. Otherwise check the scaling of "
            "the model and the `penalty_method` of its nodes, or leave the integers out of the solve (`reduce_unit_detail_method` *integers*)."
        ),
    ),
    WarningSpec(
        code="W-0649",
        message="long-duration storage without a plan below '{solve}'",
        title="Long-duration storage without a level plan",
        topic=_STORAGE,
        severity=NOTE,
        body=(
            "These storages hold at least 168 hours of their largest charge or discharge capacity (existing "
            "capacity) and run in a rolling solve below a solve with representative periods, with "
            "`storage_nested_method` *fix_nothing*. Each roll sees only its own horizon, so the storage cannot run "
            "down or fill up over the year as the representative-period solve planned. The debug log gives the "
            "hours per storage.\n\n"
            "**How to fix:** give the storage `storage_nested_method` *follow_quantity* (or *fix_quantity*) and a "
            "`*_blended_weights` `storage_binding_method`, and give the representative-period solve "
            "`plans_to_lower_solve_periods`."
        ),
    ),
    WarningSpec(
        code="W-0648",
        message="storage end below the upper solve's plan in '{solve}'",
        title="Nested solve: fix_end below the plan of follow_quantity",
        topic=_STORAGE,
        body=(
            "These *follow_quantity* storages end the model at your `storage_state_end` (`storage_start_end_method` "
            "*fix_end* or *fix_start_end*), which wins over the hard floor at the planned level, and that end is "
            "below the upper solve's plan. The storage then ends the model with less energy than the upper solve "
            "planned. The debug log gives both levels per node (MWh; your end with the existing capacity).\n\n"
            "**How to fix:** raise `storage_state_end`, or remove *fix_end* so that the plan sets the end."
        ),
    ),
    WarningSpec(
        code="W-0650",
        message="no CO2 plan from an upper solve in '{solve}': limits split evenly over time",
        title="Nested solve: no CO2 plan for cap_from_upper_level",
        topic=_SOLVES,
        body=(
            "These groups have `co2_max_nested_method` *cap_from_upper_level*, but the solve that contains this "
            "solve hands no CO2 plan for some of its periods: this solve is not contained in another solve, the "
            "containing solve does not list the period in its `plans_to_lower_solve_periods`, or it has no CO2 "
            "limit for the group. Each roll then gets the part of the limit its horizon reaches by hours "
            "(*evenly_over_time*). The debug log names the periods per group.\n\n"
            "**How to fix:** list the periods in the `plans_to_lower_solve_periods` of the solve that contains this "
            "solve (one without representative periods that is not rolling), or set `co2_max_nested_method` to "
            "*evenly_over_time*."
        ),
    ),
    WarningSpec(
        code="W-0651",
        message="storage restarts from the plan of the upper solve in '{solve}'",
        title="Nested solve: storage restarts from the upper plan",
        topic=_STORAGE,
        severity=NOTE,
        body=(
            "These storages are fixed by the solve that contains this solve (`storage_nested_method` *fix_quantity*,"
            " *follow_quantity* or *fix_usage*), and this solve starts where that solve's plan for them restarts: at the start of a "
            "period for *bind_within_period* (also its *_blended_weights* form and *bind_within_timeblock* in a "
            "rolling solve), or at the start of the containing solve for *bind_within_solve* in a rolling solve. "
            "They start from the planned level there instead of the level realised before (for example by the "
            "dispatch of the previous period under another storage solve), so the stored energy steps by the "
            "difference. That is expected when the periods stand for separate years: each period then closes on "
            "its own plan instead of buying or spilling the difference. The debug log gives both levels per "
            "storage (MWh).\n\n"
            "**How to fix:** nothing, unless the periods are meant to follow each other in time: then use "
            "*bind_forward_only* or *bind_within_solve* in the storage solve so that its plan continues from the "
            "level realised before it."
        ),
    ),
    WarningSpec(
        code="W-0710",
        message="storage_binding_method not used with fix_start_end in '{solve}'",
        title="Storage binding method replaced under fix_start_end",
        topic=_STORAGE,
        severity=NOTE,
        body=(
            "These storages have `storage_start_end_method` *fix_start_end*, which pins the start and the end "
            "separately, so their `storage_binding_method` is not used (except *bind_forward_only*): a cyclic method "
            "(*bind_within_timeblock*, *bind_within_period*, *bind_within_solve*) chains forward instead "
            "(*bind_forward_only*; a *_blended_weights* method, and in a solve on representative periods every "
            "cyclic method, as *bind_forward_only_blended_weights*; in a solve that mixes periods with and without "
            "representative periods it cycles within each timeblock), and the timeset blocks of "
            "*bind_intraperiod_blocks* chain forward from period to period instead of looping within each period (on "
            "representative periods it takes the base-period chain, and in a mixed solve it cycles within each "
            "timeblock, as the cyclic methods). "
            "The debug log gives the method each storage uses.\n\n"
            "**How to fix:** nothing, if the start and the end should be pinned. To keep the binding method, use "
            "*fix_start* or *fix_end* (or *fix_nothing*)."
        ),
    ),
) + WINDOW_SPECS + BEHAVIOUR_SPECS + MARKET_SPECS
