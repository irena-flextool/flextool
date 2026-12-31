"""The input-side warning codes (W-0100..W-0499) of the registry :mod:`flextool.run_warnings.registry`: the checks
of the input derivation (``flextool/input_derivation``) and the plots.  Same rules as the registry's own codes
(code order, a short lowercase ``message``, a ``body`` with **How to fix:**); the registry merges them.

* W-01xx groups, flowGroups and reserves
* W-02xx units and connections
* W-03xx nodes, profiles and the time / period keys of values
* W-04xx commodities, DC power flow and plots; W-049x the input database itself (its migration history)

The console line names the entity; the values behind each case (the parameter, the alternative, the key, the
nodes) go to the debug log (``--debug``), as ``W-0123 <name>: <details>``.
"""
from __future__ import annotations

from flextool.run_warnings.registry import NOTE, WARNING, WarningSpec

_GROUPS = "Groups and outputs"
_UNITS = "Units and connections"
_STARTUP = "Start-up inputs"
_NODES = "Nodes"
_PROFILES = "Profiles"
_KEYS = "Time series and period keys"
_VALUES = "Input values"
_UOM = "Units of measure"
_COMMODITIES = "Commodities"
_DC = "DC power flow"
_PLOTS = "Plots"
_DATABASE = "Input database"


def _w(code: str, message: str, title: str, topic: str, body: str, severity: str = WARNING,
       examples: int = 1) -> WarningSpec:
    return WarningSpec(code=code, message=message, title=title, topic=topic, body=body, severity=severity,
                       examples=examples)


INPUT_SPECS: tuple[WarningSpec, ...] = (
    # -- groups, flowGroups, reserves (W-01xx) ----------------------------------------------------------------
    _w("W-0100", "capacity-margin group has storage nodes with demand; not covered",
       "Storage node with demand in a capacity-margin group", _GROUPS,
       "A group with `capacity_margin_method` `absolute` or `relative_of_peak_demand` has a storage node (the "
       "node of a `node_is_the_storage` storage) with demand (a negative `inflow`, e.g. a heat node with a tank). The capacity margin covers the demand of the "
       "group's nodes without a storage state, so that demand is left out of the margin. The debug log names the "
       "nodes.\n\n"
       "**How to fix:** model the demand on a balance node of the group, connected to the storage node, if the "
       "margin should cover it."),
    _w("W-0101", "group has {limit} without its method or flag; ignored",
       "Group limit without its method or flag", _GROUPS,
       "The capacity margin, inertia and non-synchronous constraints are built only for the groups that switch "
       "them on: `capacity_margin_absolute` needs `capacity_margin_method: absolute`, `capacity_margin_relative` "
       "needs `capacity_margin_method: relative_of_peak_demand`, `inertia_limit` needs `has_inertia: yes` and "
       "`non_synchronous_limit` needs `has_non_synchronous: yes`. The group has a limit but no value for the method or "
       "flag, so the limit is ignored. A limit of 0 counts too, except an `inertia_limit` of 0, which asks for "
       "nothing.\n\n"
       "**How to fix:** set the method or flag, or remove the limit."),
    _w("W-0103", "group has {limit} but its co2_method has no such cap; ignored",
       "CO2 cap without a capping co2_method", _GROUPS,
       "The group has `co2_max_annual` or `co2_max_cumulative` (any value, 0 included), but its `co2_method` "
       "(explicit, or the default) has no annual or cumulative cap, so the limit is ignored. The debug log gives the "
       "alternative and the method.\n\n"
       "**How to fix:** use a `co2_method` with `annual` (for `co2_max_annual`) or `cumulative` (for "
       "`co2_max_cumulative`) in it, or remove the limit."),
    _w("W-0104", "one-variable connection crosses a non-synchronous group boundary",
       "One-variable connection at the edge of a non-synchronous group", _GROUPS,
       "The non-synchronous limit counts the flows of a connection with one node in the group both ways: the "
       "flow into the group as infeed, the flow out of it as supply. A one-variable connection "
       "(`no_losses_no_variable_cost`, and the lines of a `dc_power_flow_n_0` group, which use it "
       "internally) can flow both ways at once at no cost, so the optimiser can loosen the limit by up to the "
       "line capacity. The case is named as (connection, group). `is_DC` connections are not reported.\n\n"
       "**How to fix:** use `transfer_method: exclusive_mip` for the connection (an AC line modelled with the DC power flow: check the results "
       "for simultaneous flows both ways)."),
    _w("W-0105", "group's member nodes have different units of measure",
       "Group of nodes in different units of measure", _UOM,
       "The member nodes of the group have different `unit_of_measure` values, so the group's sums are labelled "
       "`Mixed units of measure!`. `unit_of_measure` is a label only: FlexTool converts nothing. The debug log "
       "lists the nodes by unit.\n\n"
       "**How to fix:** keep nodes of one quantity in a group, or accept the mixed label."),
    _w("W-0106", "group with MW features has member nodes not in MWh",
       "Power group feature on nodes that are not in MWh", _UOM,
       "The group has reserves, inertia, a non-synchronous limit or a capacity margin. These features are in MW "
       "(inertia in MW·s) and assume power nodes, but some member nodes have a `unit_of_measure` that is not MWh "
       "(or `MWh_<suffix>`). The debug log names the features and the nodes.\n\n"
       "**How to fix:** leave the non-power nodes out of the group, or check their `unit_of_measure`."),
    _w("W-0107", "group capacity limit sums members in different units",
       "Group capacity limit over members in different units", _UOM,
       "The group has an `invest_*`, `retire_*` or `cumulative_*` capacity limit, and its members' capacities are "
       "in different units, so the limit adds them up as one number. The debug log lists the members by unit.\n\n"
       "**How to fix:** split the group so that each limit covers members of one unit."),
    _w("W-0108", "flowGroup's flows are at nodes with different units of measure",
       "flowGroup of flows in different units of measure", _UOM,
       "The flows of the flowGroup are at nodes with different `unit_of_measure` values, so its sums are labelled "
       "`Mixed units of measure!`. The debug log lists the nodes by unit.\n\n"
       "**How to fix:** keep flows of one quantity in a flowGroup, or accept the mixed label."),
    _w("W-0109", "increase_reserve_ratio without a dynamic reserve_method; ignored",
       "Reserve ratio without a dynamic reserve method", _GROUPS,
       "The reserve group (`reserve__upDown__group`) has an `increase_reserve_ratio`, which adds the demand of the "
       "group's nodes to the dynamic reserve requirement only. Its `reserve_method` is not dynamic, so the ratio "
       "is ignored.\n\n"
       "**How to fix:** use a dynamic `reserve_method` (`dynamic_only`, `timeseries_and_dynamic`, "
       "`dynamic_and_large_failure` or `all`), or remove the ratio."),
    _w("W-0112", "group's {limit} is 0 although its method or flag is on",
       "Switched-on group limit of 0", _GROUPS,
       "The group switches on a capacity margin, inertia or non-synchronous limit (see W-0101 for the pairs), and the "
       "limit is 0 in every period and time step. The 0 is used as it is: a capacity margin of 0 still asks for "
       "capacity to cover the demand, an `inertia_limit` of 0 asks for nothing, and a `non_synchronous_limit` of 0 "
       "allows no non-synchronous supply without the penalty. The debug log says which.\n\n"
       "**How to fix:** nothing, if the 0 is meant. For no limit, switch the method or flag off, or give `inf` "
       "(`non_synchronous_limit`) or `-inf` (a capacity margin)."),
    _w("W-0113", "reserve link of a flow with a fixed profile; it provides no reserve",
       "Reserve link of a flow with a fixed profile", _GROUPS,
       "The link may hold reserve (its `max_share` is above 0; without a value it is 1), but the flow that would provide the "
       "reserve has a profile with `profile_method` *fixed* and no compliance fee, or all the flows at the other end of the unit have (all its "
       "fuels, or all its outputs). Such a flow has no headroom, so the link provides no reserve, upward or "
       "downward: other providers hold it, or it is left short at `penalty_reserve`. A storage is named only when none "
       "of its flows is free, and a link at a unit's input only when no other input could give way. The requirement of the reserve still counts the flow (`increase_reserve_ratio`, "
       "`large_failure_ratio`).\n\n"
       "**How to fix:** make the link inactive in the alternative, or give it a `max_share` of 0 if it should only raise "
       "the requirement. If the flow should provide reserve, use `profile_method` *upper_limit* or *lower_limit*, or give the profile a `fee_above` or "
       "`fee_below`: the reserve then pays the fee."),
    _w("W-0114", "large_failure_method of a unit works as full_subunit_always",
       "Failure of a full subunit whether online or not", _GROUPS,
       "The unit has `large_failure_method` *full_subunit_when_online* or *exact_subunit*. The first needs `integer` start-ups; both need a solve that keeps "
       "its integers (`reduce_unit_detail_method`). Where that is missing the reserve covers one full subunit in every time step in which it is available, "
       "as with *full_subunit_always*: never too little, but more when the unit stands still. A unit whose capacity the solve decides fails as a whole there. "
       "The first also works so for a unit with a `delay` that fails with its input and holds no downward reserve there (`reliability` 0): it can draw power before a subunit "
       "is online. "
       "The debug log has the method of each unit.\n\n"
       "**How to fix:** nothing, when that is good enough. Set `startup_method` to `integer` for *full_subunit_when_online*, or choose *full_subunit_always* "
       "yourself.",
       severity=NOTE),
    _w("W-0115", "exact_subunit adds {count} yes/no variables to the solve",
       "exact_subunit in a long solve", _GROUPS,
       "The unit has `large_failure_method` *exact_subunit*, which has a yes/no variable for each reserve requirement and time step. It is meant for a few "
       "time steps or very small systems. In a solve of more than three days it can take very long, and a solve with such variables has no prices.\n\n"
       "**How to fix:** use *full_subunit_when_online* for units with `integer` start-ups and *full_subunit_always* for the others: the cost differs little. "
       "Or solve fewer time steps at a time.",
       severity=NOTE),
    _w("W-0116", "full_subunit_when_online of a unit that can have very many subunits",
       "full_subunit_when_online without a limit on the subunits", _GROUPS,
       "The limits of this unit allow more than 100 000 subunits of `virtual_unitsize` to be online, for example because its investment has no limit. The solver "
       "then cannot tell well between one subunit online and none, and the reserve for the failure of a full subunit can be missing while a few subunits are "
       "online. The debug log has the number of subunits.\n\n"
       "**How to fix:** limit the capacity of the unit (`cumulative_max_capacity`, `invest_max_total`) or give it a larger `virtual_unitsize`, the size of a "
       "real subunit. Or use *full_subunit_always*."),

    # -- units and connections (W-02xx) -----------------------------------------------------------------------
    _w("W-0203", "min_load is below the first point of the piecewise_linear curve",
       "min_load below the first point of a rising piecewise curve", _UNITS,
       "The unit's curve rises from its first point to the second (it burns fuel at zero output, so it gets "
       "online variables), and its `min_load` (none = 0) is below the first point of the curve. Between them the "
       "first segment is extended, so the unit can be online at zero output while burning fuel. The debug log "
       "gives the period, the efficiency at `min_load` and the fuel per MW online.\n\n"
       "**How to fix:** raise `min_load` to the first point of the curve, or start the curve at `min_load`."),
    _w("W-0204", "piecewise_linear input can be met by burning above the curve",
       "piecewise_linear input that can burn above its curve", _UNITS,
       "A multi-line `piecewise_linear` unit's rows are \"at least\": the input is at least what the curve needs. "
       "Something on the input (an upward reserve, a flowGroup minimum, a profile or user constraint on the "
       "input, a ramp limit, inertia counted from the flow) or a negative price or `co2_content` of the input's "
       "commodity can make it worth burning more input than the curve needs. The case is named as (unit, input "
       "node); the debug log names the item. A post-solve check reports the time steps where it happened.\n\n"
       "**How to fix:** move the item to the output where possible; check the post-solve warning."),
    _w("W-0205", "existing of a {cls} is not a whole number of units (integer online)",
       "Fractional unit count with integer online variables", _UNITS,
       "With `virtual_unitsize` set, `existing` is the number of units (capacity = existing × "
       "virtual_unitsize). The entity has integer online variables (`startup_method` *integer*), which count "
       "whole units, so a count such as 2.5 cannot all be online. Results are otherwise unchanged. The debug log gives "
       "the counts and the unit size.\n\n"
       "**How to fix:** give `existing` as a whole number of units, or change `virtual_unitsize`."),
    _w("W-0206", "start-up input has no startup_energy; start-ups draw nothing",
       "Start-up input without startup_energy", _STARTUP,
       "The `unit__inputNode` arc has a `startup_input_method` that draws start-up energy, but no "
       "`startup_energy` (or only 0), so the start-ups take nothing from the node.\n\n"
       "**How to fix:** give `startup_energy`, or set `startup_input_method: just_input`."),
    _w("W-0208", "start-up node has no balance and no commodity; the draw is free",
       "Start-up node without balance or commodity", _STARTUP,
       "The start-up input's node is of type `commodity` but is not a node of a commodity, so the start-up "
       "energy is taken from nowhere and costs nothing.\n\n"
       "**How to fix:** link the node to a commodity (`commodity__node`), or make it a balance node."),
    _w("W-0209", "unit has only startup_only inputs and no profile",
       "Unit with only start-up inputs", _STARTUP,
       "Every input of the unit is `startup_only` and the unit has no profile, so its output costs only the "
       "start-up energy.\n\n"
       "**How to fix:** give the unit an input with flow (`just_input` or `startup_and_input`), or a profile."),
    _w("W-0210", "part-load curve has no input: every input is startup_only",
       "Part-load curve without an input", _STARTUP,
       "The unit is `min_load_efficiency` or `piecewise_linear`, but every input is `startup_only`, so its "
       "part-load section (or curve) has no input to draw from.\n\n"
       "**How to fix:** give the unit an input with flow (`just_input` or `startup_and_input`)."),
    _w("W-0211", "start-up input is not in the arc's constraint or flowGroup",
       "Start-up input outside the arc's constraints and flowGroups", _STARTUP,
       "The arc is `startup_and_input` and has a `constraint_flow_coeff` or is in a flowGroup. Those count only "
       "the flow of the arc, not the start-up input. The debug log names the constraints and flowGroups.\n\n"
       "**How to fix:** nothing if that is what you mean; otherwise model the start-up draw on its own arc."),
    _w("W-0212", "input_share_max above 1 (same as 1)",
       "input_share_max above 1", _UNITS,
       "`input_share_max` is a share of the unit's input; a value above 1 has the same effect as 1 (no limit). "
       "The case is named as (unit, input node).\n\n"
       "**How to fix:** use a share between 0 and 1, or remove the value."),
    _w("W-0213", "input_share_min has no effect on this input",
       "input_share_min without effect", _UNITS,
       "`input_share_min` has no effect on an input with `conversion_flow_coeff` 0, nor on a unit with a single "
       "input (with a non-zero coefficient). The debug log says which. The case is named as (unit, input node).\n\n"
       "**How to fix:** remove the value, or give the unit the inputs the share is meant for."),
    _w("W-0214", "min_share_of_min_load below 1 does not lower the minimum load",
       "min_share_of_min_load below 1 on an online unit", _UNITS,
       "The minimum load is once per unit on the sum of its outputs: `min_load` × online capacity. "
       "`min_share_of_min_load` restricts how a unit splits its output between two or more outputs: it is "
       "an extra floor on one of them, and has no effect on a unit with one output. The unit has one output with a "
       "share below 1, or several outputs that all have the share 0. Neither lowers or switches off the minimum load.\n\n"
       "**How to fix:** to lower the minimum load, set `min_load` lower (`min_load: 0` switches it off), and remove the "
       "share."),
    _w("W-0215", "per-output floors may stop the online unit from running",
       "Per-output floors above the capacity", _UNITS,
       "The per-output floors of the multi-output unit (`min_share_of_min_load` × `min_load`) sum above 1, or exceed "
       "an output's `max_share_of_capacity`, so the unit may be unable to run while online. Only static values are "
       "checked. The debug log gives the details.\n\n"
       "**How to fix:** lower the `min_share_of_min_load` values or `min_load`."),
    _w("W-0216", "unit uses no input: all its outputs have conversion_flow_coeff 0",
       "Unit whose outputs all have conversion_flow_coeff 0", _UNITS,
       "Every output of the unit has `conversion_flow_coeff` 0, so the unit uses no input and the untied outputs "
       "are free, up to `max_flow_for_unconstrained_variables`. The debug log names the free outputs.\n\n"
       "**How to fix:** give an output a non-zero `conversion_flow_coeff`, or tie the flow with a user constraint."),
    _w("W-0217", "unit {side} with conversion_flow_coeff 0 has nothing to limit its flow",
       "Unlimited flow with conversion_flow_coeff 0", _UNITS,
       "An arc with `conversion_flow_coeff` 0 is out of the conversion equation and of every capacity, ramp and "
       "minimum-load limit. No user constraint (`constraint_flow_coeff`), flowGroup maximum or profile limit "
       "ties it, so an input can take any amount from its node for free (a dump load), or an output can put any "
       "amount into its node for free (a free source), up to `max_flow_for_unconstrained_variables`. A flowGroup "
       "`min_instant_flow` / `min_cumulative_flow` bounds it only from below. The case is named as (unit, "
       "node).\n\n"
       "**How to fix:** tie the flow with a user constraint, or give it a non-zero `conversion_flow_coeff`."),
    _w("W-0218", "capacity share has no effect on a zero-coefficient output",
       "Capacity share on an output with conversion_flow_coeff 0", _UNITS,
       "`max_share_of_capacity` / `min_share_of_min_load` on an output with `conversion_flow_coeff` 0 have no effect: "
       "the flow is outside the capacity limits. The debug log names the parameter.\n\n"
       "**How to fix:** remove the share, or give the output a non-zero `conversion_flow_coeff`."),
    _w("W-0219", "connection has no connection__node__node in the scenario; left out",
       "Connection without its nodes", _UNITS,
       "The connection has no `connection__node__node` in this scenario: it was never linked to its nodes, or "
       "one of its nodes is not in the scenario. It transfers nothing; an `invest_method` still gives it an "
       "investment variable that is always 0.\n\n"
       "**How to fix:** add the `connection__node__node` entity, or include both nodes in the scenario (or "
       "leave the connection out)."),
    _w("W-0220", "connection delay is not implemented; ignored",
       "Connection delay", _UNITS,
       "A connection `delay` is not implemented: the connection is modelled without a delay.\n\n"
       "**How to fix:** use a unit with a `delay` for a delayed flow, or remove the delay."),
    _w("W-0221", "connection joins nodes with different units of measure",
       "Connection between nodes in different units of measure", _UOM,
       "The two nodes of the connection have different `unit_of_measure` values. Its flow, losses and capacity "
       "are labelled `Mixed units of measure!`; a connection moves one quantity. The debug log lists the nodes "
       "by unit.\n\n"
       "**How to fix:** check that this is intended (a unit converts between quantities)."),
    _w("W-0222", "connection efficiency above 1 creates energy",
       "Connection efficiency above 1", _VALUES,
       "A connection `efficiency` above 1 creates energy on the way. The debug log gives the value, the "
       "alternative and the key.\n\n"
       "**How to fix:** use an efficiency of at most 1 (0.98 for 2 % losses)."),
    _w("W-0223", "negative existing capacity of a {cls}",
       "Negative existing capacity", _VALUES,
       "A negative `existing` is supported, but more often a typing mistake. A unit with a negative capacity is "
       "an \"anti-energy\" unit (its flows run the other way); a connection gets a negative transfer capacity "
       "and a node a negative storage capacity. Combined with a profile, `min_load`, storage state limits or "
       "invest / retire limits it can make the problem infeasible. The debug log gives the value, the "
       "alternative and the key.\n\n"
       "**How to fix:** if you did not mean it, use 0 or more."),
    _w("W-0224", "virtual_unitsize of a {cls} is not above 0; ignored",
       "virtual_unitsize not above 0", _VALUES,
       "`virtual_unitsize` must be above 0; the value is ignored (the entity is one unit of its capacity).\n\n"
       "**How to fix:** give a size above 0, or remove the value."),
    _w("W-0225", "life extension of a {cls} without lifetime_technical; never extended",
       "Life extension without lifetime_technical", _VALUES,
       "The entity has `life_extension_cost` and `life_extension_years` but no `lifetime_technical`: its "
       "capacity never reaches an end of life, so it is never extended.\n\n"
       "**How to fix:** give `lifetime_technical`, or remove the life extension."),
    _w("W-0226", "availability of a {cls} above 1.5 looks like a percentage",
       "Availability that looks like a percentage", _VALUES,
       "`availability` is a share (0.95, not 95); values above 1.5 look like percentages. The debug log gives the "
       "value, the alternative and the key.\n\n"
       "**How to fix:** give the availability as a share."),
    _w("W-0227", "process has no process method for its settings; left out",
       "No process method", _UNITS,
       "The combination of the process's conversion, start-up and fork methods has no process method, so the "
       "process is left out. This should not happen with valid data; the debug log gives the combination.\n\n"
       "**How to fix:** check the process's `conversion_method` and `startup_method`, and report the case."),
    _w("W-0228", "process method resolves to not_applicable",
       "Process method not applicable", _UNITS,
       "The combination of the process's conversion, start-up and fork methods is not applicable. The debug log "
       "gives the combination.\n\n"
       "**How to fix:** check the process's `conversion_method` and `startup_method`."),
    _w("W-0229", "startup_method set to linear: minimum_time_method needs it",
       "startup_method set to linear for a minimum time", _UNITS,
       "The process has a `minimum_time_method` (`min_uptime`, `min_downtime` or `both`), which needs online "
       "variables, and `startup_method: no_startup`; it is run with `startup_method: linear`.\n\n"
       "**How to fix:** nothing; set `startup_method` yourself to choose another member (`integer` for whole "
       "units).",
       severity=NOTE),
    _w("W-0230", "startup_method set to linear: piecewise curve burns fuel at zero output",
       "startup_method set to linear for a rising piecewise curve", _UNITS,
       "The unit's `piecewise_linear_efficiency` curve burns fuel at zero output (its efficiency rises from the "
       "first point to the second), which needs online variables, so the unit is run with "
       "`startup_method: linear`. The debug log gives the points.\n\n"
       "**How to fix:** nothing; set `startup_method` yourself to choose another member (`integer` for whole "
       "units).",
       severity=NOTE),
    _w("W-0231", "min_uptime / min_downtime not in minimum_time_method; ignored",
       "Minimum time without its minimum_time_method", _UNITS,
       "The unit has a `min_uptime` or `min_downtime` above 0, but its `minimum_time_method` (`none` when not "
       "set) does not include that time, so the time is not applied: there is no minimum up or down time "
       "constraint for it. A unit without online variables has no such constraint in any case. An explicit "
       "`minimum_time_method: none` switches the times off on purpose and gives no warning. The debug log and "
       "the run log give the time and the method of each unit. When the database upgrade could not decide the "
       "method of a unit, they also give the reason. When the value list `minimum_time_methods` has no "
       "`min_uptime`, an old database upgrade overwrote it, and values that were `min_uptime` now read `none`.\n\n"
       "**How to fix:** set `minimum_time_method` to `both`, `min_uptime` or `min_downtime`, or remove the time."),
    _w("W-0232", "limit of a {cls} is below one whole unit",
       "Capacity limit below one whole unit", _VALUES,
       "The capacity that a solve decides for the entity comes in whole units (`capacity_integrality_method` *integer*), "
       "and one of its own maxima is below one `virtual_unitsize` in every period. So no unit can ever be built "
       "(`invest_max_period`, `invest_max_total`), retired (`retire_max_period`, `retire_max_total`) or be in service "
       "(`cumulative_max_capacity`). The debug log names the limit and the sizes.\n\n"
       "**How to fix:** raise the limit to at least one unit, give a smaller `virtual_unitsize`, or use *linear*."),

    # -- nodes, profiles, time and period keys (W-03xx) -------------------------------------------------------
    _w("W-0300", "node has no units or connections; only slack can meet its inflow",
       "Node with inflow but no units or connections", _NODES,
       "The node has an `inflow` but no unit (`unit__inputNode` / `unit__outputNode`) or connection "
       "(`connection__node__node`), so only the penalty slack (`penalty_up` / `penalty_down`) can meet the "
       "inflow. The debug log gives the alternative of the inflow.\n\n"
       "**How to fix:** connect the node, or remove its inflow (or the node)."),
    _w("W-0301", "node has no units, connections or inflow; it does nothing",
       "Node without units, connections or inflow", _NODES,
       "The node has no unit, no connection and no inflow; it does nothing in this scenario.\n\n"
       "**How to fix:** connect the node, or leave it out of the scenario."),
    _w("W-0302", "node's units and connections only take energy out of it",
       "Node that nothing supplies", _NODES,
       "A `balance` / `balance_within_period` node with no positive inflow, whose units and connections only "
       "take energy out of it. Nothing brings energy in, so those flows stay at 0, or only the penalty slack "
       "(`penalty_up`) can supply them.\n\n"
       "**How to fix:** add a unit or connection that supplies it, give it a positive inflow, or make it a "
       "commodity node."),
    _w("W-0303", "node's units and connections only bring energy into it",
       "Node that nothing drains", _NODES,
       "A `balance` / `balance_within_period` node with no negative inflow (demand), whose units and connections "
       "only bring energy into it. Nothing takes energy out, so those flows stay at 0, or only the penalty slack "
       "(`penalty_down`) can absorb them.\n\n"
       "**How to fix:** add a unit or connection that takes from it, or give it a negative inflow."),
    _w("W-0305", "node's unit_of_measure looks like a rate, not an amount",
       "unit_of_measure that names a rate", _UOM,
       "`unit_of_measure` is the amount unit (m3, MWh), not the rate (m3/h, MW); with a rate the flows would be "
       "labelled wrong. The debug log suggests the amount unit.\n\n"
       "**How to fix:** set the amount unit (e.g. `m3` for `m3/h`)."),
    _w("W-0307", "profile above 1.5 limits a unit flow; it looks like a percentage",
       "Profile that looks like a percentage", _PROFILES,
       "The profile limits a unit flow (`upper_limit` or `fixed`) and has values above 1.5. A profile is a share "
       "of the capacity (0.35, not 35). The debug log gives the value, the alternative and the key.\n\n"
       "**How to fix:** give the profile as a share."),
    _w("W-0310", "profile has no value for some solve periods; 0 there",
       "Profile period map without some periods", _KEYS,
       "The profile is a period map without a value for some periods of the solves that run, so the profile is "
       "0 in those periods. The debug log names the periods.\n\n"
       "**How to fix:** add the periods to the map, or give the profile a constant value."),
    _w("W-0313", "storage has no active node; it is left out",
       "Storage without a node", _NODES,
       "The storage is active in the scenario, but no `storage__node` links it to an active node (the link is "
       "missing, or its node is not active in the scenario). The storage is not in the model.\n\n"
       "**How to fix:** link the storage to its balance node with `storage__node`, or make the storage inactive "
       "where its node is."),
    _w("W-0314", "storage energy and flow capacity: {how}",
       "How a built-in storage invests", _NODES,
       "A built-in storage that may invest or retire has an energy capacity and a flow capacity. "
       "`tie_energy_power_ratio_method` decides when it is given: *tie_by_unit_size* invests and retires both parts "
       "together in the ratio of the unit sizes, also when each part has its own invest cost (each cost then applies "
       "to its part of the tied unit); *not_tied* invests each part on its own. Without it the invest costs decide. "
       "Without `invest_cost_energy` the parts are one plant, invested and retired together in the ratio of the unit "
       "sizes and priced by `invest_cost_flow`. With `invest_cost_energy`, the flow capacity is invested on its own "
       "only when it has its own `invest_cost_flow`; without it, it follows the energy. Parts invested on their own "
       "are also retired on their own. Fixed costs do not decide: each part pays its own on its own capacity. The "
       "investment and retirement limits count the energy capacity (MWh).\n\n"
       "**How to fix:** nothing if that is what you want; otherwise set `tie_energy_power_ratio_method`, or give or "
       "remove one of the invest costs.",
       severity=NOTE),
    _w("W-0315", "storage pays other_operational_cost on a flow it does not have",
       "Operational cost on a missing direction", _NODES,
       "A built-in storage has `other_operational_cost`, but `other_operational_cost_method` puts it only on a "
       "direction its `storage_method` (`charge_only` or `discharge_only`) leaves out, so the cost is "
       "never paid.\n\n"
       "**How to fix:** set `other_operational_cost_method` to the direction the storage has, or remove the "
       "cost."),
    _w("W-0317", "storage unit_of_measure and unit_conversion do not go together",
       "Storage unit without a conversion, or a conversion without a unit", _NODES,
       "A built-in storage has a `unit_of_measure` different from its node's, but no `unit_conversion`, so one unit "
       "of the storage counts as one unit of the node (conversion 1). For a hydrogen storage in kg on an "
       "electricity node in MWh that is far off. Or it has a `unit_conversion` other than 1 but no "
       "`unit_of_measure`: its values are converted, but its results are labelled in its node's unit. The debug "
       "log says which.\n\n"
       "**How to fix:** give `unit_conversion` (node units per storage unit, e.g. 0.0333 MWh/kg) with the "
       "storage's `unit_of_measure`, or give the storage the node's unit and no conversion."),
    _w("W-0318", "storage is inactive but its node is active; left out",
       "Storage switched off on an active node", _NODES,
       "The storage has values in the scenario's alternatives and is linked by `storage__node` to a node that is "
       "active in the scenario, but the storage itself is not active there (its entity alternative is off, or it "
       "has none and the `storage` class is inactive by default). The storage is not in the model, so its node has "
       "no storage. A database migrated from FlexTool 4.7 makes each storage active where its node had "
       "`node_type` storage; a scenario that switches on the node in another alternative leaves the storage off.\n\n"
       "**How to fix:** make the storage active in an alternative of the scenario (entity alternative), or switch "
       "off its node too if the storage should not be there."),
    _w("W-0319", "storage_state_reference_value unused with {method}",
       "Storage reference value not used", _NODES,
       "The storage has `storage_state_reference_value`, but the engine does not use it because of the method the "
       "note names (the debug log gives the reason per storage): its `storage_solve_horizon_method` is not *use_reference_value*; or `storage_start_end_method` "
       "*fix_end* or *fix_start_end* fixes the end of the model (the `storage_state_end` share applies); or "
       "`storage_binding_method` ties the end of each solve to its start (*bind_within_solve*, *bind_within_period*, "
       "*bind_within_timeblock*, *bind_within_solve_blended_weights*, *bind_within_period_blended_weights*, and "
       "*bind_intraperiod_blocks* except where a rolling_window solve holds the last period of the roll in part, "
       "where its blocks chain forward and the reference applies). The end state of each solve follows the method "
       "that is set.\n\n"
       "**How to fix:** if the end state of each solve should be the reference value, set "
       "`storage_solve_horizon_method` to *use_reference_value* with `storage_start_end_method` *fix_nothing* or "
       "*fix_start* and a forward `storage_binding_method` (*bind_forward_only*, "
       "*bind_forward_only_blended_weights*); otherwise nothing (or remove the value).",
       severity=NOTE),

    # -- commodities, DC power flow, plots (W-04xx) -----------------------------------------------------------
    _w("W-0401", "commodity is used by nodes with different units of measure",
       "Commodity of nodes in different units of measure", _UOM,
       "The `commodity__node` nodes of the commodity have different `unit_of_measure` values. Its price and "
       "`co2_content` are per the unit of each node, so one value cannot fit them all. The debug log lists the "
       "nodes by unit.\n\n"
       "**How to fix:** use one commodity per unit of measure."),
    _w("W-0403", "reference node of a DC power-flow network chosen automatically",
       "DC power flow reference node chosen automatically", _DC,
       "No DC power-flow group of the network names a `reference_node`, so the connected network (the AC lines of "
       "every `dc_power_flow_n_0` group: groups that share a node are one network) gets the node with "
       "the largest existing capacity as its reference (voltage angle 0; on a tie the first by name). The case "
       "is named as (the network's groups, node).\n\n"
       "**How to fix:** nothing; set `reference_node` to choose it yourself.",
       severity=NOTE),
    _w("W-0405", "line has no existing capacity (AC line in the DC power flow)",
       "AC line without existing capacity", _DC,
       "The line has no `existing` capacity in any period. In a solve that cannot build it, it is not part of the "
       "network and changes nothing. In a solve that can invest in it, it holds the voltage angles of its two nodes "
       "equal until it is built, so the power flows around it as if the two nodes were one. Building it can then "
       "look better than it is, and so can other lines around it, also those with `capacity_integrality_method` *integer*. "
       "The same holds for a *linear* line with capacity in a solve that retires all of it, which this "
       "warning does not name. The debug log says whether a solve can build the line.\n\n"
       "**How to fix:** if the line exists, give its `existing`. For a new line that a solve can build, set `capacity_integrality_method` to "
       "*integer*, with the size of the line as `virtual_unitsize`: the line is then part of the network only when it is built, "
       "and the solve is an integer problem. The warning does not name such lines."),
    _w("W-0413", "an earlier solve left very little capacity of an AC line (DC power flow)",
       "AC line with very little capacity", _DC,
       "Earlier solves built or left less than 1 % of a unit (`virtual_unitsize`) of the line. The line is part of the network with the "
       "full susceptance of its `reactance`, as a line of any size is, and its small rating limits the difference of the voltage angles of its two "
       "nodes: little can flow between them on other lines too. FlexTool does not leave such a line out. The debug log has the "
       "capacity.\n\n"
       "**How to fix:** set `capacity_integrality_method` to *integer* in the solve that decides the capacity, or take the line out of "
       "the later solves with an `availability` of 0.",
       severity=NOTE),
    _w("W-0414", "an AC line in whole units can have very many units",
       "AC line in very small units", _DC,
       "The limits of this line, and what its `reactance` lets it carry, allow more than 100 000 units of `virtual_unitsize`. The solve then cannot tell "
       "well between a line with one unit and a line without any: it can keep a unit and treat the line as out of the network. The debug log "
       "has the number of units.\n\n"
       "**How to fix:** give the line a larger `virtual_unitsize`, the size of a whole circuit, or a limit on its capacity "
       "(`cumulative_max_capacity`, `invest_max_total`). If N-1 security has a DC link (`is_DC`) without a limit as an outage, limit the link."),
    _w("W-0420", "a new AC line that an earlier solve built in part stays so",
       "New AC line that was built in part", _DC,
       "An earlier solve left out whole units (`reduce_network_detail_method` *whole_units*) and built a part of the one unit that a new AC line (modelled with the DC power flow) can "
       "have. This solve decides whole units, and a whole unit beside that part would be more than one. So the line stays as it was built until its lifetime ends. The debug log has "
       "the capacity.\n\n"
       "If this solve is infeasible, look for a minimum of a group or a user constraint that needs more capacity of the line. A minimum of the line itself is an input error.\n\n"
       "**How to fix:** decide whole units in the solve whose investments are realized, or leave them out in this solve too.",
       severity=NOTE),
    _w("W-0415", "new AC line in whole units is built as one unit; its limits allow more",
       "New AC line is one unit", _DC,
       "An AC line with `capacity_integrality_method` *integer* and without `existing` capacity can have one unit of `virtual_unitsize` in service at a time, "
       "because its `reactance` is that of one unit. The limits of this line allow more, or it has no limit. A minimum of the total "
       "investment above one unit can only be met by building the line again after its lifetime ends or after it is retired.\n\n"
       "**How to fix:** nothing, when one circuit is what you mean. Give each further circuit as a connection of its own, or raise "
       "`virtual_unitsize` and lower `reactance` to those of the whole line.",
       severity=NOTE),
    _w("W-0409", "many rows of N-1 security: {rows} ({lines} lines, {outages} outages, {steps} steps)",
       "N-1 security makes a very large problem", _DC,
       "Each protected line has two rows per outage and time step, which is more than 5 million rows here, and the solve has all of "
       "them (`n_1_solve_method` *all_constraints*, or a Benders solve). It can take very long or run out of memory.\n\n"
       "**How to fix:** set `n_1_solve_method` to *automatic* (without Benders), solve fewer steps at a time (`solve_mode` *rolling_window*), protect fewer lines (a group with "
       "`n_1_monitored_lines`), or list the outages that matter (`group__connection` of the `dc_power_flow_n_1` group). A "
       "`post_outage_rating_ratio` above 1 also leaves out rows that cannot matter.",
       severity=NOTE),
    _w("W-0410", "outage splits the DC power-flow network; nothing is required after it",
       "N-1 outage that splits the network", _DC,
       "No other line that exists joins the two ends of this line (or `is_DC` connection), so its outage cuts the network of a "
       "`dc_power_flow_n_1` group in two. That can be in some time steps only, when `availability` takes the line beside it away or, "
       "with `large_failure_method` *equal_circuit_share*, leaves one of its own circuits in service. A line of several circuits fails whole with *whole_flow* "
       "(default). N-1 security requires nothing after this outage, because the line has no "
       "`large_failure_ratio`. The results have the power that it loses (`n_1_lost_dt_e`, `n_1_lost_d_e`).\n\n"
       "**How to fix:** nothing, when the loss is accepted. If a part of the network must replace the power with its own reserve, give the line a "
       "`large_failure_ratio` at its node there (`reserve__upDown__connection__node`), in a reserve group with a large_failure `reserve_method`. "
       "If only one of its circuits should fail, set `large_failure_method` of the connection to *equal_circuit_share*. Otherwise add the second line.",
       severity=NOTE),
    _w("W-0412", "line splits the network but is not in the N-1 outage list",
       "Splitting line missing from the N-1 outage list", _DC,
       "The `dc_power_flow_n_1` group has an outage list (members in `group__connection`, `group__unit` or `group__storage`). This line has a "
       "`large_failure_ratio` and is the only connection between two parts of the network, but it is not on the list. N-1 security then does "
       "not check its outage: the ratio only asks for reserve anywhere in the reserve group, also on the side of the line where it does not help.\n\n"
       "**How to fix:** add the line to the group (`group__connection`), and the part that loses the power must replace it with reserve of "
       "its own. Nothing, when reserve on either side is good enough.",
       severity=NOTE),
    _w("W-0416", "n_1_outage_method has no effect: the group has an N-1 outage list",
       "Two ways to choose the N-1 outages", _DC,
       "The `dc_power_flow_n_1` group has members in `group__connection`, `group__unit` or `group__storage`. They are its outage list: exactly those outages "
       "are checked, whatever its `n_1_outage_method` says.\n\n"
       "**How to fix:** remove the `n_1_outage_method` of the group, or its members if the method should choose the outages.",
       severity=NOTE),
    _w("W-0418", "no real limit on the power that the failure of this process takes: {size}",
       "Outage without a limit beside AC lines in whole units", _DC,
       "This plant or link can fail in a `dc_power_flow_n_1` network with AC lines in whole units that the solve can build or retire. The message says which size has no limit: "
       "its `existing` is 100 000 MW or more, a number that stands for \"enough\", or its investment has no limit.\n\n"
       "With *so what can leave its node counts* in the message, the solve counts what the lines and links at the node carry away and what is used there, or what a profile makes the "
       "process give. That is right unless something else, such as a minimum load, keeps the process running above it.\n\n"
       "Without it, what its node can use or pass on has no limit either, for example because "
       "another process there has none, or a profile makes the existing capacity run. The solve then cannot tell well between a line that is there and "
       "one that is not after the outage, and its result can be wrong. The debug log has the most power.\n\n"
       "**How to fix:** give the plant or link the capacity that it really has (`existing`), or a limit on its investment (`cumulative_max_capacity`, `invest_max_total`). Or limit the other "
       "processes without one at its node."),
    _w("W-0417", "link inside the N-1 network is no outage: no large_failure_ratio there",
       "`is_DC` connection that is no N-1 outage", _DC,
       "This `is_DC` connection joins two nodes of the network of a `dc_power_flow_n_1` group. Every line of such a network is an outage, but an `is_DC` connection only "
       "when it has a `large_failure_ratio` at one of its nodes, in a reserve group with that node and a large_failure `reserve_method`, whatever `n_1_outage_method` "
       "says. So N-1 security does not check what happens when this connection fails: its power would move to the lines.\n\n"
       "**How to fix:** nothing, when its failure need not be checked. Otherwise give it such a `large_failure_ratio` (`reserve__upDown__connection__node`), and reserve must "
       "cover it too. To check it without reserve, make the group an outage list (`group__connection`) with this connection and the other outages to check.",
       severity=NOTE),
    _w("W-0411", "solve '{solve}' {found}",
       "Network is not N-1 secure", _DC,
       "The network of a `dc_power_flow_n_1` group does not survive every outage in some realized time steps, for one or both of two reasons, or it is not known whether it does.\n\n"
       "*Overload:* a protected line would carry more than its rating after an outage. The model paid `penalty_n_1_overload` for it, because nothing else "
       "was possible or because it was cheaper. In a solve that builds AC lines in whole units it can also be an outage that the solve did not check, because "
       "it splits the network without the new lines: a dispatch solve after it checks it. The warning names the largest overload, with its line and its outage. The "
       "results have each line's loading, overload and worst outages (`n_1_loading_dt_e`, `n_1_worst_outage_dt_e`, and per period `n_1_loading_d_e`, `n_1_worst_outage_d_e`).\n\n"
       "*Reserve does not cover:* reserve cannot replace all the power of a unit, a storage or an `is_DC` connection that fails, or of a line with a "
       "`large_failure_ratio` whose outage splits the network, because there is not enough of it (after a split: on the side that lost the power) "
       "or because the lines cannot bring it. The model paid `penalty_reserve`. The warning names the largest part that is missing. It leaves out an outage that the free capacity of the units "
       "could cover, when another one of the same requirement lacks as much or more: the model pays for the largest shortfall only. The "
       "results have the requirement and the shortfall of each reserve group (`reserve__upDown__group__dt`).\n\n"
       "*Not checked:* the solve leaves out whole units (`reduce_network_detail_method` *whole_units*) and built an AC line in part. Such a line has no power flow after an outage, so nothing is known about the "
       "lines of its network in that period: the tables have no loading of them. The other networks are checked. A dispatch solve after it, or the solve with its whole units, checks them.\n\n"
       "The outage of a unit, a storage or a line that splits the network has the reserve in its name: there the lines are too full with the reserve that replaces its power.\n\n"
       "**How to fix:** give the model more to choose from (units that can run elsewhere, reserve at other nodes, investments in the lines), correct a "
       "`post_outage_rating_ratio` that is too low, or raise `penalty_n_1_overload` or `penalty_reserve` if the overload or the shortfall was only cheaper."),
    _w("W-0419", "solve '{solve}' has unserved energy; N-1 limits may be the cause: {found}",
       "Unserved energy in a network with N-1 security", _DC,
       "Demand is not served at these nodes of a `dc_power_flow_n_1` group in some realized time steps, and N-1 security holds the solution back there: a protected line is "
       "full after an outage, or the nodes must replace the power of a line whose outage splits the network. To leave demand unserved can then be cheaper than an overload: every "
       "protected line pays `penalty_n_1_overload` for its own worst outage, so four lines at 5000 CUR/MWh cost more than one MWh at a `penalty_up` of 10 000. "
       "The rating of a line before any outage can be the reason as well. There is no warning where no line is full after an outage or where power is as scarce in all of the connected network, "
       "because the energy is then missing for another reason: no node there has a lower price, or, in a solve with integers, which has no prices, no unit, storage or link could give more.\n\n"
       "**How to find out:** solve the scenario once with `reduce_network_detail_method` *n_1* in the solve. What is served then was left unserved because of N-1 security. Or lower "
       "`penalty_n_1_overload` below `penalty_up` divided by the number of lines: the demand is served, and the results show the overload instead (W-0411).\n\n"
       "**How to fix:** give the network what it lacks: units or reserve behind the full lines, more line capacity, a `post_outage_rating_ratio` above 1. Nothing, when unserved "
       "demand is meant to be cheaper than an overload."),
    _w("W-0407", "plot settings name a table no longer written since 4.8.0; it is now {table}",
       "Plot of a result table removed in 4.8.0", _PLOTS,
       "Since FlexTool 4.8.0 the results of storages are in `storage_*` tables keyed by the storage's name "
       "(`node_state_dt_e` is `storage_state_dt_e`, `node_capacity_ed_p` is `storage_capacity_ed_p`, "
       "`dual_invest_effective_node_d_e` is `dual_invest_effective_storage_d_e`, and so on). Your plot settings "
       "still name an old table. This FlexTool no longer writes it, so its results have nothing for that plot "
       "(results written by an earlier FlexTool are not plotted at all: re-run the scenario). The plot settings "
       "file is not changed.\n\n"
       "**How to fix:** in your plot settings, replace the old table name with the one the warning names."),
    _w("W-0408", "limit {what} shared by solves, each at most: {shares}",
       "Total over the whole run divided over several solves", _COMMODITIES,
       "A `quantity` of a commodity's `price_ladder_cumulative` and a group's `co2_max_cumulative` are totals over all the "
       "periods that the scenario solves or, given per period, up to the end of that period. At least one "
       "solve does not reach all the periods "
       "of the total, so FlexTool divides it between them by the years they represent (`years_represented`). The line "
       "says which part of the total each solve may use at most: the periods that it and the solves before it reach, in "
       "the roll that reaches the most. Of a total that follows another one it says the part of what is added (\"of what "
       "the total of p3 adds to that of p1\"). "
       "What the solves before it bought or emitted is taken off, so a part that one solve leaves unused moves on to the "
       "next. "
       "The debug log names every solve, and a period that two solves give different years.\n\n"
       "A solve whose need is larger than its part buys the dearer tiers, or emits less at a higher cost. **Without an "
       "unlimited tier, or where it must emit more, it has no "
       "solution**, although the total may be enough for the whole scenario.\n\n"
       "**How to fix:** nothing, if these parts are right. Otherwise give the total per period (the total up to the end of "
       "each period; a ladder: period → tier → `price`, `quantity`), or give the solves all the periods of the "
       "scenario, so that the model chooses when to use it. Give the ladder an expensive last tier with quantity `inf`, "
       "and the cap a `fee_above_co2_max_cumulative`, so that a solve always has a way out."),
    # -- the input database (W-049x) --------------------------------------------------------------------------
    # TODO(v5.0.0): remove W-0490 with flextool/update_flextool/value_list_history.py (keep the code retired).
    _w("W-0490", "a spinedb_api bug may have changed the value list on {date}",
       "Value list possibly changed by a spinedb_api bug", _DATABASE,
       "The database's own migration history shows a migration session, between 2024-04-29 and 2025-07-07, that "
       "may have run with spinedb_api 0.31 to 0.34. Those versions had a bug: adding a member to a value list "
       "could overwrite the list's first member, and every default and value that used that member then "
       "silently changed with it. The line names the lists to check; the debug log and the run log give the "
       "data versions of the session. FlexTool does not know which library the migration used, so this is a "
       "possibility, not a finding. The GUI lists a \"Please check this database\" message for it when it opens "
       "the project, with a button to this checklist. The message repeats at every run and every time the GUI opens "
       "the database, also after you have checked, until a repair is recorded in the database: only FlexTool's "
       "repair tool records one.\n\n"
       "For `invest_methods` (migration from data version 21 to 22): the list should contain `not_allowed`. If "
       "it is missing, the method parameter default of `invest_method` (unit, connection, node) and any value that was "
       "`not_allowed` before that date now read `cumulative_limits`. A run stops until the "
       "defaults are FlexTool's, and for each such value without a `cumulative_max_capacity`; in FlexTool 4.4 to "
       "4.8.1 it could invest and retire without limit, so check the results of those versions.\n\n"
       "**How to fix:** run the repair tool on the database, in a terminal:\n\n"
       "`flextool-repair-value-list \"<database>\"`\n\n"
       "or, with the Python of FlexTool's environment, "
       "`python -P -m flextool.cli.cmd_repair_value_list \"<database>\"`.\n\n"
       "The tool never changes the database itself. It asks about each default and value that may have "
       "changed, and writes a repaired copy (`<name>_repaired.sqlite` next to it) that records the repair; the "
       "warning ends when that copy is used in place of the database. If you have a copy of the database from "
       "before the upgrade (data version 21 or older), add `--archive \"<old copy>\"`: the tool then uses it as "
       "evidence. The steps (answers file, exit codes, swapping the copy in) are in "
       "[Repairing a value list](../terminal_workflow.md#repairing-a-value-list-w-0490).\n\n"
       "If the tool cannot repair the list (it says so), check it by hand (a checklist):\n\n"
       "1. Make a copy of the database and work on the copy.\n"
       "2. In the Spine DB editor, open *Parameter value list* and the named list (`invest_methods`). Check that "
       "it has every member listed in the parameter reference (14 for `invest_methods`, among them `not_allowed` "
       "and `cumulative_limits`).\n"
       "3. If a member is missing, add it to the list (at the end).\n"
       "4. For `invest_methods`, set the default value of `invest_method` of `unit`, `connection` and `node` "
       "to `not_allowed` (FlexTool's default).\n"
       "5. Filter the parameter values by `invest_method` = `cumulative_limits`. For each one, decide whether it "
       "was meant: compare with a copy from before the migration date, your Excel input or your notes. An "
       "entity that has no `cumulative_max_capacity` and should not invest should be `not_allowed`.\n"
       "6. Re-run, and compare the investments and retirements with the previous results.\n"
       "7. Run the repair tool on the fixed copy to record the repair: the warning stays until one is recorded. "
       "If the tool still cannot read the list (it says so again), run it with `--checked-by-hand`: you confirm "
       "that you have checked every item above, and the tool records the repair in a copy without changing any "
       "value.\n\n"
       "If you copied data from this database into another one, check that one too."),
)
