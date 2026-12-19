"""Checks of unit (process) inputs: min-load efficiency, piecewise-linear efficiency, whole units of existing
capacity, start-up inputs, input shares, output minimum coefficients and zero conversion coefficients.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import logging

import spinedb_api as api

from flextool.engine.input._db_reader import parameter_definition_default
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool import run_warnings
from flextool.input_derivation._method_constants import METHOD_LP, METHOD_MIP
from flextool.input_derivation._validators._common import (
    _RowsView,
    _arc_values,
    _arcs,
    _entities_with_value,
    _entity_names,
    _explicit_values,
    _numeric_values,
    _process_methods,
    _str_values,
)
from flextool.input_derivation._validators._time_facts import (
    _branch_periods,
    _period_and_timestep_names,
    _period_universe,
    _used_solves,
)


def validate_min_load_efficiency_inputs(db, logger: logging.Logger) -> None:
    """Check the conversion curve inputs of ``min_load_efficiency`` units.

    Errors (:class:`FlexToolConfigError`), for units with ``conversion_method = min_load_efficiency``, over every
    value of a scalar or a period / time / stochastic-time map:

    * ``efficiency_at_min_load`` not above 0 (the fuel use at minimum load would be infinite);
    * ``min_load`` not below 1 (the curve between minimum and full load would have no length).

    Warning: a unit with a ``min_load`` value above 0 in any value (over the whole database, not one solve) and no
    ``efficiency_at_min_load``.  Such a unit uses its ``efficiency`` at minimum load too (a flat curve: the fuel
    use is output / efficiency, as with constant_efficiency, while the minimum load still applies).  Cells that an
    ``efficiency_at_min_load`` map leaves out get the efficiency in the same way, without a warning.  ``db`` is
    scenario-filtered.
    """
    mle = _entities_with_value(db, "unit", "conversion_method", "min_load_efficiency")
    if not mle:
        return
    min_load = _explicit_values(db, "unit", "min_load")
    eta_min = _explicit_values(db, "unit", "efficiency_at_min_load")
    errors: list[str] = []
    for unit in sorted(mle):
        if any(v <= 0.0 for v in eta_min.get(unit, [])):
            errors.append(f"unit '{unit}': efficiency_at_min_load {_fmt(eta_min[unit])} must be above 0")
        if any(v >= 1.0 for v in min_load.get(unit, [])):
            errors.append(f"unit '{unit}': min_load {_fmt(min_load[unit])} must be below 1 for a "
                          "min_load_efficiency unit (use constant_efficiency for a unit that only runs at full load)")
    if errors:
        raise FlexToolConfigError("min_load_efficiency inputs: " + "; ".join(errors) + ".")
    with_min_load = {u for u, vals in min_load.items() if any(v > 0.0 for v in vals)}
    run_warnings.warn_grouped("W-0200", sorted((mle & with_min_load) - set(eta_min)))


def _has_time_level(parsed, timesteps: set[str]) -> bool:
    """A parsed ``efficiency`` value with a time level: a time series, a map of two or more levels (period+time,
    stochastic time), a map whose level is named ``time`` / ``t``, or an unnamed one keyed by timesteps."""
    if isinstance(parsed, api.TimeSeries):
        return True
    if not isinstance(parsed, api.Map):
        return False
    if any(isinstance(v, (api.Map, api.TimeSeries)) for v in parsed.values):
        return True
    label = (parsed.index_name or "").strip().lower()
    if label in ("time", "t"):
        return True
    if label in ("", "x"):
        return any(str(k) in timesteps for k in parsed.indexes)
    return False


def _piecewise_w7_items(db, unit: str, inputs: list[str], remapped: bool,
                        inertia_from_flow: bool = False) -> list[tuple[str, str]]:
    """``[(item, input node)]`` that a multi-line piecewise_linear unit's input can meet by burning above its curve
    (W7): an active upward reserve at an input node, a flowGroup with a minimum flow through an input (flowGroup
    membership stays on the input also for a one-input unit) and, when the unit's inertia counts from its flow
    (``inertia_from_flow``: no online variables in some solve), an ``inertia_constant`` on an input whose node is in
    a group with ``has_inertia`` yes; for a unit whose input items stay on its input (not a one-input, one-output
    unit, whose items act on its output): a lower_limit / fixed profile on an input, a greater_than / equal user
    constraint with a coefficient on an input, an input-side ramp limit."""
    items: list[tuple[str, str]] = []
    on = set(inputs)
    for ent in db.find_entities(entity_class_name="reserve__upDown__unit__node"):
        r, ud, u, n = ent["entity_byname"][:4]
        if u == unit and ud == "up" and n in on:
            items.append((f"upward reserve '{r}'", n))
    minimum = {pv["entity_byname"][0] for par in ("min_instant_flow", "min_cumulative_flow")
               for pv in db.find_parameter_values(entity_class_name="flowGroup", parameter_definition_name=par)
               if pv["type"] is not None}
    for ent in db.find_entities(entity_class_name="flowGroup__unit__node"):
        g, u, n = ent["entity_byname"][:3]
        if u == unit and n in on and g in minimum:
            items.append((f"flowGroup '{g}' minimum", n))
    if inertia_from_flow:
        inertia_groups = {k[0] for k, v in _str_values(db, "group", "has_inertia").items() if v == "yes"}
        node_groups: dict[str, list[str]] = {}
        for ent in db.find_entities(entity_class_name="group__node"):
            g, n = ent["entity_byname"][:2]
            if g in inertia_groups:
                node_groups.setdefault(n, []).append(g)
        for (u, n), values in _arc_values(db, "unit__inputNode", "inertia_constant").items():
            if u == unit and n in on and any(x != 0.0 for x in values):
                for g in sorted(node_groups.get(n, [])):
                    items.append((f"inertia for group '{g}'", n))
    if remapped:
        return items
    default_pm = str(parameter_definition_default(db, "unit__node__profile", "profile_method") or "upper_limit")
    pm = _str_values(db, "unit__node__profile", "profile_method")
    for ent in db.find_entities(entity_class_name="unit__node__profile"):
        byname = tuple(ent["entity_byname"])
        u, n, prof = byname[:3]
        method = pm.get(byname, default_pm)
        if u == unit and n in on and method in ("lower_limit", "fixed"):
            items.append((f"profile '{prof}' ({method})", n))
    default_sense = str(parameter_definition_default(db, "constraint", "sense") or "equal")
    senses = {k[0]: v for k, v in _str_values(db, "constraint", "sense").items()}
    for pv in db.find_parameter_values(entity_class_name="unit__inputNode",
                                       parameter_definition_name="constraint_flow_coeff"):
        u, n = pv["entity_byname"][0], pv["entity_byname"][1]
        if pv["type"] is None or u != unit or n not in on or not isinstance(pv["parsed_value"], api.Map):
            continue
        for cn in pv["parsed_value"].indexes:
            if senses.get(str(cn), default_sense) in ("greater_than", "equal"):
                items.append((f"constraint '{cn}'", n))
    for (u, n), method in _str_values(db, "unit__inputNode", "ramp_method").items():
        if u == unit and n in on and method in ("ramp_limit", "both"):
            items.append(("ramp limit", n))
    return items


def _piecewise_w7_values(db, inputs: list[str]) -> list[tuple[str, str, str]]:
    """``[(commodity, what, input node)]``: a commodity of an input node of a multi-line piecewise_linear unit with
    a negative ``price`` or ``co2_content`` (a credit under a CO2 price) in some period or step (W7): where the
    input has a negative value, burning it above the curve pays."""
    on = set(inputs)
    negative = {par: {pv["entity_byname"][0] for pv in db.find_parameter_values(
        entity_class_name="commodity", parameter_definition_name=par)
        if pv["type"] is not None and any(x < 0.0 for x in _numeric_values(pv["parsed_value"]))}
        for par in ("price", "co2_content")}
    out: list[tuple[str, str, str]] = []
    for ent in db.find_entities(entity_class_name="commodity__node"):
        c, n = ent["entity_byname"][:2]
        if n not in on:
            continue
        if c in negative["price"]:
            out.append((c, "a negative price", n))
        if c in negative["co2_content"]:
            out.append((c, "a negative co2_content (a credit under a CO2 price)", n))
    return out


def validate_piecewise_linear_inputs(db, logger: logging.Logger) -> None:
    """Check the inputs of ``piecewise_linear`` units (``specs/piecewise_efficiency_final.md`` §5; ``db`` is
    scenario-filtered).

    Errors (one :class:`FlexToolConfigError` with all of them): E1 a ``piecewise_linear`` unit without
    ``piecewise_linear_efficiency``; E2 / E10 a value that is not a curve or a curve per period (the shape
    resolver's message; a level-1 key that is no period of the database); E3-E8 a curve with a load key that is
    not above 0 and at most 1, a load given twice, no point at load 1, an efficiency not above 0, a fuel use that
    falls, or an incremental heat rate that falls (with the nearest accepted curve) -- per curve E3-E6, then E7, then
    E8 (:func:`flextool.input_derivation._piecewise.parse_piecewise_curves`); E9 a time-varying ``efficiency``;
    E12 no input or no output (``startup_only`` inputs do not count).  E11 (a solve period without a curve) is the
    engine reader's.

    Warnings: W1 a curve whose efficiency rises from the first point to the second (online variables) with a
    ``min_load`` below its first point (none = 0); W2 ``efficiency`` / ``efficiency_at_min_load`` without a time
    level on a piecewise_linear unit (not used); W6 ``piecewise_linear_efficiency`` on a unit of another
    conversion_method (not used); W7 a multi-line unit with an input item the input can meet by burning above the
    curve (:func:`_piecewise_w7_items`) or an input commodity with a negative price or co2_content
    (:func:`_piecewise_w7_values`).  W3 (auto start-ups) is the classifier's
    (``_process_method.derive_process_method``), W4 :func:`validate_startup_inputs`'.
    """
    from flextool.engine.input._piecewise_curve import curves_by_unit, piecewise_unit_flags, rises_first, segment
    from flextool.input_derivation._piecewise import parse_piecewise_curves

    default_ct = str(parameter_definition_default(db, "unit", "conversion_method") or "constant_efficiency")
    cts = {k[0]: v for k, v in _str_values(db, "unit", "conversion_method").items()}
    units = _entity_names(db, "unit")
    pw = sorted(u for u in units if cts.get(u, default_ct) == "piecewise_linear")
    curves = parse_piecewise_curves(db, _period_universe(db) | _branch_periods(db))
    unused = sorted(curves.units - set(pw))
    run_warnings.warn_grouped("W-0201", unused,
                              details={u: f"conversion_method is {cts.get(u, default_ct)}" for u in unused})
    if not pw:
        return
    errors: list[str] = []
    for unit in pw:
        if unit not in curves.units:
            errors.append(f"unit '{unit}': conversion_method piecewise_linear needs piecewise_linear_efficiency (a "
                          "map from load share to efficiency)")
    for unit in pw:
        errors.extend(curves.errors.get(unit, []))
    _periods, timesteps = _period_and_timestep_names(db)
    authored_eff: dict[str, list[str]] = {}
    for par in ("efficiency", "efficiency_at_min_load"):
        for pv in db.find_parameter_values(entity_class_name="unit", parameter_definition_name=par):
            unit = pv["entity_byname"][0]
            if pv["type"] is None or unit not in pw:
                continue
            if par == "efficiency" and _has_time_level(pv["parsed_value"], timesteps):
                errors.append(f"unit '{unit}': a piecewise_linear unit cannot have a time-varying efficiency; its "
                              "curve is piecewise_linear_efficiency (efficiency is not used)")
            else:
                authored_eff.setdefault(unit, []).append(par)
    only = startup_only_arcs(db)
    inputs = {u: [n for n in nodes if (u, n) not in only] for u, nodes in _arcs(db, "unit__inputNode").items()}
    outputs = _arcs(db, "unit__outputNode")
    for unit in pw:
        if not inputs.get(unit) or not outputs.get(unit):
            errors.append(f"unit '{unit}': a piecewise_linear unit needs at least one input and one output")
    if errors:
        raise FlexToolConfigError("piecewise_linear inputs: " + "; ".join(errors) + ".")

    for unit in pw:
        params = authored_eff.get(unit, [])
        if params:
            run_warnings.warn("W-0202", unit, details={unit: " and ".join(params)})
    by_unit = curves_by_unit(curves.frame)
    all_periods = _period_universe(db) | _branch_periods(db)
    floors = {pv["entity_byname"][0]: _min_load_floors(pv["parsed_value"], all_periods)
              for pv in db.find_parameter_values(entity_class_name="unit", parameter_definition_name="min_load")
              if pv["type"] is not None}
    n_inputs = _arcs(db, "unit__inputNode")
    delayed = {pv["entity_byname"][0] for pv in db.find_parameter_values(
        entity_class_name="unit", parameter_definition_name="delay") if pv["type"] is not None}
    # W7 inertia: a unit without online variables (or a solve that leaves them out) counts inertia from its flow.
    startup = {k[0]: v for k, v in _str_values(db, "unit", "startup_method").items()}
    min_time = {k[0]: v for k, v in _str_values(db, "unit", "minimum_time_method").items()}
    default_startup = str(parameter_definition_default(db, "unit", "startup_method") or "no_startup")
    default_min_time = str(parameter_definition_default(db, "unit", "minimum_time_method") or "none")
    # Only the solves the scenario runs (a solve that no model runs leaves nothing out).
    from flextool.engine.input._timeline_rules import time_structure_from_backend
    run = set(_used_solves(time_structure_from_backend(_RowsView(db))))
    online_left_out = any(v in ("online", "online_ramps")
                          for k, v in _str_values(db, "solve", "reduce_unit_detail_method").items() if k[0] in run)
    for unit in pw:
        by_d = by_unit.get(unit, {})
        unit_floors = floors.get(unit, {})
        for d in sorted(by_d, key=lambda x: (x is not None, x or "")):
            pts = by_d[d]
            if not rises_first(pts):
                continue
            # Each period's curve against that period's min_load (W1): a curve per period meets the min_load of
            # its period (0 where a min_load per period leaves it out); one curve for every period meets each
            # period's min_load of a min_load per period, else the min_load.
            if d is not None:
                checks = [(d, unit_floors[d] if d in unit_floors else unit_floors.get(None, 0.0))]
            elif unit_floors and None not in unit_floors:
                checks = sorted(unit_floors.items())
            else:
                checks = [(None, unit_floors.get(None, 0.0))]
            alpha, beta = segment(pts[0], pts[1])
            for period, floor in checks:
                if floor >= pts[0][0]:
                    continue
                eta_floor = floor / (alpha * floor + beta)
                run_warnings.warn("W-0203", unit, details={unit: (
                    f"min_load {floor:g} below the first point (load {pts[0][0]:g})"
                    + (f" in period {period}" if period is not None else "")
                    + f"; efficiency at min_load ≈ {eta_floor:.2g}, {beta:.2g} MW of fuel per MW online at zero "
                    "output")})
        if not by_d or not piecewise_unit_flags(by_d.values()).multi_line:
            continue
        remapped = (len(n_inputs.get(unit, [])) == 1 and len(outputs.get(unit, [])) == 1 and unit not in delayed)
        has_online = (startup.get(unit, default_startup) != "no_startup" or min_time.get(unit, default_min_time) != "none"
                      or piecewise_unit_flags(by_d.values()).needs_online)
        for item, node in _piecewise_w7_items(db, unit, inputs.get(unit, []), remapped,
                                              inertia_from_flow=not has_online or online_left_out):
            run_warnings.warn("W-0204", (unit, node), details={(unit, node): item})
        for commodity, what, node in _piecewise_w7_values(db, inputs.get(unit, [])):
            run_warnings.warn("W-0204", (unit, node), details={(unit, node): f"commodity '{commodity}' has {what}"})


def warn_existing_not_whole_units(db, provider) -> None:
    """Print a warning for each unit / connection with integer online variables whose ``existing`` is not a whole
    number of units.

    With ``virtual_unitsize`` set, ``existing`` is the number of units (capacity = existing × virtual_unitsize; the
    ``params._existing`` capacity cascade), so the unit count is ``existing`` itself.  An integer online variable
    (``process_online_integer``: ``startup_method`` ``integer``) counts whole units up to that count, so a count such
    as 2.5 cannot all be online.  Without ``virtual_unitsize`` the entity is one unit of its existing capacity, a
    whole number by construction, so it is not checked.  Nodes and investments have no integer variables, so they
    are not checked either.  Reads the integer set from the Provider (after ``emit_process_method_projections``).
    ``db`` is scenario-filtered, and the input derivation runs once per scenario, so each entity is reported once
    per run.  Results are unchanged.
    """
    key = "solve_data/process_online_integer"
    if not provider.has(key):
        return
    frame = provider.get(key)
    if frame is None or frame.height == 0:
        return
    integer = {str(x) for x in frame.get_column(frame.columns[0]).to_list()}
    for cls in ("unit", "connection"):
        unitsize = {name: vals[0] for name, vals in _explicit_values(db, cls, "virtual_unitsize").items()
                    if name in integer and vals and vals[0] > 0.0}
        for name, existing in sorted(_explicit_values(db, cls, "existing").items()):
            size = unitsize.get(name)
            if size is None:
                continue
            fractional = [e for e in dict.fromkeys(existing) if abs(e - round(e)) > 1e-6 * max(1.0, abs(e))]
            if not fractional:
                continue
            counts = ", ".join(f"{e:g}" for e in fractional)
            run_warnings.warn("W-0205", name, cls=cls,
                              details={name: f"existing {counts} units of virtual_unitsize {size:g} MW"})


def _min_load_floors(parsed, periods: set[str]) -> dict[str | None, float]:
    """The smallest ``min_load`` of a unit's parsed value per period: ``{period: smallest value}`` for a map whose
    level-1 keys are all periods of ``periods`` (a period map, or a period map of time series), else
    ``{None: smallest value}`` (a constant, a time map or a time series); ``{}`` without a numeric value."""
    indexes = getattr(parsed, "indexes", None)
    if isinstance(parsed, api.Map) and indexes is not None and len(indexes) > 0 \
            and all(str(k) in periods for k in indexes):
        out: dict[str | None, float] = {}
        for key, sub in zip(indexes, parsed.values):
            vals = _numeric_values(sub)
            if vals:
                out[str(key)] = min(vals)
        return out
    vals = _numeric_values(parsed)
    return {None: min(vals)} if vals else {}


#: unit__inputNode.startup_input_method values that give the arc a start-up role.
STARTUP_ROLES: tuple[str, ...] = ("startup_and_input", "startup_only")
#: unit__inputNode parameters that only act on an arc's flow: no effect on a startup_only arc (W2).
_FLOW_ONLY_ARC_PARAMETERS: tuple[str, ...] = (
    "conversion_flow_coeff", "input_share_min", "input_share_max", "ramp_method", "ramp_speed_up",
    "ramp_speed_down", "ramp_cost", "other_operational_cost", "inertia_constant",
)


def startup_input_methods(db) -> dict[tuple[str, str], str]:
    """``{(unit, node): startup_input_method}`` of every ``unit__inputNode`` arc of the scenario (the explicit value,
    else the definition's default ``just_input``)."""
    default = parameter_definition_default(db, "unit__inputNode", "startup_input_method") or "just_input"
    explicit = {(k[0], k[1]): v for k, v in _str_values(db, "unit__inputNode", "startup_input_method").items()}
    return {(u, n): explicit.get((u, n), str(default))
            for u, nodes in _arcs(db, "unit__inputNode").items() for n in nodes}


def startup_only_arcs(db) -> set[tuple[str, str]]:
    """The ``unit__inputNode`` arcs with ``startup_input_method`` ``startup_only``: not arcs of the model (the
    engine readers hide them), so the arc checks skip them."""
    return {arc for arc, method in startup_input_methods(db).items() if method == "startup_only"}


def validate_startup_inputs(db, provider, logger: logging.Logger) -> None:
    """Check ``unit__inputNode.startup_input_method`` / ``startup_energy`` (once per scenario, after
    ``derive_process_method``: the online classification comes from ``input/process_method``).

    Errors (one :class:`FlexToolConfigError`):

    * E1 ``startup_energy`` on a ``just_input`` arc (it would be ignored);
    * E2 a start-up role on a unit without online variables (``startup_method`` no_startup and no
      ``minimum_time_method`` or ``piecewise_linear`` promotion; read from ``input/process_method``, which has
      both): the draw is a term on the units started;
    * E3 ``constraint_flow_coeff`` on a ``startup_only`` arc (the arc has no flow);
    * E4 a negative ``startup_energy``;
    * E5 a ``unit__node__profile``, ``flowGroup__unit__node`` or (enabled) ``reserve__upDown__unit__node`` entity
      on a ``startup_only`` arc (it names a flow the model does not have; an output arc to the same node is
      still an arc).

    Warnings: W1 a start-up role without ``startup_energy`` (or with only zeros): no draw; W2 arc parameters
    without effect on a ``startup_only`` arc (one line per arc); W3 a start-up node of type ``commodity`` that is
    not a node of a commodity (the draw has no price and no balance: it goes nowhere); W4 a unit whose every
    input is ``startup_only`` and that has no profile (its output costs only the start-up energy); W5 a
    ``startup_and_input`` arc with a ``constraint_flow_coeff`` or in a flow group: the start-up input is not in
    them (v1); W6 a ``min_load_efficiency`` or ``piecewise_linear`` unit whose every input is ``startup_only``
    (its part-load section / curve has no input to draw from).
    """
    methods = startup_input_methods(db)
    roles = {arc: m for arc, m in methods.items() if m in STARTUP_ROLES}
    energy_rows = {(pv["entity_byname"][0], pv["entity_byname"][1]): _numeric_values(pv["parsed_value"])
                   for pv in db.find_parameter_values(entity_class_name="unit__inputNode",
                                                      parameter_definition_name="startup_energy")
                   if pv["type"] is not None}
    if not roles and not energy_rows:
        return
    errors: list[str] = []
    just = sorted(arc for arc in energy_rows if methods.get(arc, "just_input") == "just_input")
    if just:
        errors.append("startup_energy is set on arc(s) with startup_input_method just_input, where it has no "
                      f"effect: {', '.join(f'({u}, {n})' for u, n in just)}. Set startup_input_method "
                      "startup_and_input or startup_only, or remove startup_energy.")
    negative = sorted(arc for arc, vals in energy_rows.items() if any(v < 0.0 for v in vals))
    if negative:
        errors.append(f"startup_energy must be 0 or above: {', '.join(f'({u}, {n})' for u, n in negative)}.")
    online_methods = METHOD_LP | METHOD_MIP
    process_methods = _process_methods(provider)
    offline = sorted({u for u, _n in roles if process_methods.get(u) not in online_methods})
    if offline:
        errors.append(f"startup_input_method needs online variables, but these units have none: "
                      f"{', '.join(offline)}. Set a startup_method other than no_startup (or a minimum_time_method), or "
                      "set startup_input_method just_input.")
    only = {arc for arc, m in roles.items() if m == "startup_only"}
    outputs = {(u, n) for u, nodes in _arcs(db, "unit__outputNode").items() for n in nodes}
    coeff = {arc for arc, vals in _arc_values(db, "unit__inputNode", "constraint_flow_coeff").items()}
    flow_coeff_only = sorted(only & coeff)
    if flow_coeff_only:
        errors.append("constraint_flow_coeff is set on startup_only arc(s), which have no flow: "
                      f"{', '.join(f'({u}, {n})' for u, n in flow_coeff_only)}. Remove it, or use "
                      "startup_input_method startup_and_input.")
    named: list[str] = []
    for cls, unit_at, node_at in (("unit__node__profile", 0, 1), ("flowGroup__unit__node", 1, 2),
                                  ("reserve__upDown__unit__node", 2, 3)):
        for ent in db.find_entities(entity_class_name=cls):
            byname = tuple(ent["entity_byname"])
            arc = (byname[unit_at], byname[node_at])
            if arc in only and arc not in outputs:
                named.append(f"{cls} ({', '.join(byname)})")
    if named:
        errors.append("these entities name a startup_only arc, which has no flow: "
                      f"{', '.join(sorted(named))}. Remove them, or use startup_input_method startup_and_input.")
    if errors:
        raise FlexToolConfigError("Invalid start-up inputs:\n  " + "\n  ".join(errors))

    for arc in sorted(roles):
        if not any(v != 0.0 for v in energy_rows.get(arc, [])):
            run_warnings.warn("W-0206", arc, details={arc: f"startup_input_method {roles[arc]}"})
    flow_params: dict[tuple[str, str], list[str]] = {}
    for param in _FLOW_ONLY_ARC_PARAMETERS:
        for pv in db.find_parameter_values(entity_class_name="unit__inputNode", parameter_definition_name=param):
            arc = (pv["entity_byname"][0], pv["entity_byname"][1])
            if pv["type"] is not None and arc in only:
                flow_params.setdefault(arc, []).append(param)
    for arc, params in sorted(flow_params.items()):
        run_warnings.warn("W-0207", arc, details={arc: ", ".join(params)})
    node_types = {k[0]: v for k, v in _str_values(db, "node", "node_type").items()}
    default_type = str(parameter_definition_default(db, "node", "node_type") or "balance")
    commodity_nodes = {ent["entity_byname"][1] for ent in db.find_entities(entity_class_name="commodity__node")}
    for u, n in sorted(roles):
        if node_types.get(n, default_type) == "commodity" and n not in commodity_nodes:
            run_warnings.warn("W-0208", (u, n))
    inputs = _arcs(db, "unit__inputNode")
    with_profile = {ent["entity_byname"][0] for ent in db.find_entities(entity_class_name="unit__node__profile")}
    curve_units = {k[0]: v for k, v in _str_values(db, "unit", "conversion_method").items()
                   if v in ("min_load_efficiency", "piecewise_linear")}
    for u in sorted(inputs):
        if not all((u, n) in only for n in inputs[u]):
            continue
        if u not in with_profile:
            run_warnings.warn("W-0209", u)
        if u in curve_units:
            run_warnings.warn("W-0210", u, details={u: curve_units[u]})
    groups_of: dict[tuple[str, str], list[str]] = {}
    for ent in db.find_entities(entity_class_name="flowGroup__unit__node"):
        g, u, n = ent["entity_byname"][:3]
        groups_of.setdefault((u, n), []).append(g)
    cn_of = {}
    for pv in db.find_parameter_values(entity_class_name="unit__inputNode",
                                       parameter_definition_name="constraint_flow_coeff"):
        if pv["type"] is not None and hasattr(pv["parsed_value"], "indexes"):
            cn_of[(pv["entity_byname"][0], pv["entity_byname"][1])] = [str(i) for i in pv["parsed_value"].indexes]
    for arc in sorted(a for a, m in roles.items() if m == "startup_and_input"):
        where = ([f"constraint {cn}" for cn in cn_of.get(arc, [])]
                 + [f"flowGroup {g}" for g in sorted(groups_of.get(arc, []))])
        if where:
            run_warnings.warn("W-0211", arc, details={arc: ", ".join(where)})


def validate_unit_input_shares(db, provider, logger: logging.Logger) -> None:
    """Check ``unit__inputNode.input_share_min`` / ``input_share_max``.

    Runs once per scenario (after ``derive_process_method``).  Only inputs
    with ``conversion_flow_coeff ≠ 0`` count ("the unit's input" is their
    flow × conversion_flow_coeff).  Errors (:class:`FlexToolConfigError`):

    * ``input_share_min`` outside [0, 1];
    * ``input_share_max`` below 0;
    * ``input_share_min`` above the same input's ``input_share_max``: the
      input must supply at least that share of the unit's current input but
      may supply at most the smaller share of its full-load input, so the
      unit could not run at full load;
    * the ``input_share_min`` of a unit's inputs summing above 1 (the unit
      could never run);
    * ``input_share_min`` on a unit that has an input with a negative
      ``conversion_flow_coeff`` (the unit's input would no longer be an
      energy total).

    Warnings: ``input_share_max`` above 1 (same effect as 1);
    ``input_share_min`` on an input with ``conversion_flow_coeff = 0`` or
    on a unit with fewer than two inputs with ``conversion_flow_coeff ≠ 0``
    (no effect).  A ``startup_only`` input arc (``startup_input_method``) has no flow and is not an input here.
    """
    only = startup_only_arcs(db)
    inputs = {u: [n for n in nodes if (u, n) not in only] for u, nodes in _arcs(db, "unit__inputNode").items()}
    inputs = {u: nodes for u, nodes in inputs.items() if nodes}
    if not inputs:
        return
    conv = _arc_values(db, "unit__inputNode", "conversion_flow_coeff")
    share_min = _arc_values(db, "unit__inputNode", "input_share_min")
    share_max = _arc_values(db, "unit__inputNode", "input_share_max")
    if not share_min and not share_max:
        return
    errors: list[str] = []
    for unit in sorted(inputs):
        nodes = inputs[unit]
        conv_of = {n: conv.get((unit, n), [1.0]) for n in nodes}
        live = [n for n in nodes if any(v != 0.0 for v in conv_of[n])]
        for n in nodes:
            mins = share_min.get((unit, n), [])
            maxs = share_max.get((unit, n), [])
            if any(v < 0.0 or v > 1.0 for v in mins):
                errors.append(
                    f"unit '{unit}' input '{n}': input_share_min "
                    f"{_fmt(mins)} is outside [0, 1].  If this database was "
                    "migrated during development, the value may predate the "
                    "input_share_min meaning (it was carried over from the "
                    "old input-side capacity_min_coeff); re-author or "
                    "delete it")
            if any(v < 0.0 for v in maxs):
                errors.append(
                    f"unit '{unit}' input '{n}': input_share_max "
                    f"{_fmt(maxs)} is negative")
            elif any(v > 1.0 for v in maxs):
                run_warnings.warn("W-0212", (unit, n), details={(unit, n): f"input_share_max {_fmt(maxs)}"})
            if mins and maxs and max(mins) > min(maxs) + 1e-12:
                errors.append(
                    f"unit '{unit}' input '{n}' must supply at least "
                    f"{max(mins):g} of the unit's input (input_share_min) "
                    f"but may supply at most {min(maxs):g} of its full-load "
                    "input (input_share_max): the unit could not run at "
                    "full load")
            if any(v > 0.0 for v in mins):
                if n not in live:
                    run_warnings.warn("W-0213", (unit, n), details={(unit, n): "conversion_flow_coeff = 0"})
                elif len(live) < 2:
                    run_warnings.warn("W-0213", (unit, n), details={(unit, n): "the unit has a single input"})
        live_mins = [max(share_min.get((unit, n), [0.0])) for n in live]
        if len(live) >= 2 and sum(live_mins) > 1.0 + 1e-9:
            errors.append(
                f"unit '{unit}': input_share_min of its inputs sums to "
                f"{sum(live_mins):g} > 1; the unit could never run")
        if (len(live) >= 2 and any(v > 0.0 for v in live_mins)
                and any(min(conv_of[n]) < 0.0 for n in live)):
            neg = [n for n in live if min(conv_of[n]) < 0.0]
            errors.append(
                f"unit '{unit}': input_share_min is not defined for a unit "
                f"with a negative input conversion_flow_coeff "
                f"({', '.join(neg)})")
    if errors:
        raise FlexToolConfigError(
            "Invalid input shares:\n  " + "\n  ".join(errors))


def _fmt(values: list[float]) -> str:
    return (f"{values[0]:g}" if len(values) == 1
            else "[" + ", ".join(f"{v:g}" for v in values) + "]")


def validate_output_min_coeff(db, provider, logger: logging.Logger) -> None:
    """Check ``unit__outputNode.capacity_min_coeff`` against the per-unit
    minimum load.

    The minimum load is once per unit on the sum of its outputs
    (``Σ outputs ≥ min_load × online capacity``) and carries no
    coefficient; ``capacity_min_coeff`` is an optional extra floor on one
    output of a multi-output unit.  Runs once per scenario.

    * Error: an explicit ``capacity_min_coeff`` outside [0, 1].
    * Warning: a unit with online variables and ``min_load > 0`` whose
      explicit output coefficients are all below 1 (0 included — the old
      way to lower or switch off the minimum load).
    * Warning: a multi-output online unit whose per-output floors
      ``Σ_k capacity_min_coeff_k · min_load > 1`` or
      ``capacity_min_coeff_k · min_load > capacity_max_coeff_k`` may be
      unable to run while online (static values only; availability and
      time-varying values are not checked).
    (A unit whose outputs all have ``conversion_flow_coeff = 0`` is reported by
    :func:`validate_zero_conversion_coeff`.)
    """
    outputs = _arcs(db, "unit__outputNode")
    if not outputs:
        return
    cmin = _arc_values(db, "unit__outputNode", "capacity_min_coeff")
    bad = [f"unit '{u}' output '{n}': {_fmt(v)}"
           for (u, n), v in sorted(cmin.items())
           if any(x < 0.0 or x > 1.0 for x in v)]
    if bad:
        raise FlexToolConfigError(
            "capacity_min_coeff must lie in [0, 1]:\n  " + "\n  ".join(bad))
    min_load: dict[str, float] = {}
    for pv in db.find_parameter_values(entity_class_name="unit",
                                       parameter_definition_name="min_load"):
        vals = _numeric_values(pv["parsed_value"])
        if vals:
            min_load[pv["entity_byname"][0]] = max(vals)
    if not min_load:
        return
    from flextool.input_derivation._method_constants import (
        METHOD_LP, METHOD_MIP,
    )
    methods = _process_methods(provider)
    online = {p for p, mth in methods.items() if mth in METHOD_LP | METHOD_MIP}
    cmax = _arc_values(db, "unit__outputNode", "capacity_max_coeff")
    conv = _arc_values(db, "unit__outputNode", "conversion_flow_coeff")
    for unit in sorted(outputs):
        ml = min_load.get(unit, 0.0)
        if ml <= 0.0 or unit not in online:
            continue
        nodes = outputs[unit]
        explicit = [max(cmin[(unit, n)]) for n in nodes if (unit, n) in cmin]
        if explicit and max(explicit) < 1.0:
            run_warnings.warn("W-0214", unit)
        live = [n for n in nodes
                if any(v != 0.0 for v in conv.get((unit, n), [1.0]))]
        if not live:
            # All outputs have conversion_flow_coeff = 0: validate_zero_conversion_coeff reports it.
            continue
        if len(live) < 2:
            continue
        floors = {n: max(cmin.get((unit, n), [0.0])) for n in live}
        total = sum(floors.values()) * ml
        over_cap = [n for n in live
                    if floors[n] * ml > min(cmax.get((unit, n), [1.0])) + 1e-12]
        if total > 1.0 + 1e-9 or over_cap:
            run_warnings.warn("W-0215", unit, details={unit: (
                f"the floors (capacity_min_coeff x min_load) sum to {total:g} of the capacity"
                if total > 1.0 + 1e-9 else "the floors exceed capacity_max_coeff on " + ", ".join(over_cap))})


def _max_flow_unconstrained(db) -> float:
    for pv in db.find_parameter_values(entity_class_name="model",
                                       parameter_definition_name="max_flow_for_unconstrained_variables"):
        vals = _numeric_values(pv["parsed_value"]) if pv["type"] is not None else []
        if vals:
            return max(vals)
    default = parameter_definition_default(db, "model", "max_flow_for_unconstrained_variables")
    return float(default) if isinstance(default, (int, float)) else 1e6


def validate_zero_conversion_coeff(db) -> None:
    """Warn about unit flows with ``conversion_flow_coeff = 0`` that nothing limits (#213).

    An arc with an explicit 0 coefficient is out of the conversion equation and of every capacity, ramp and
    minimum-load limit; its flow is bounded only by ``model.max_flow_for_unconstrained_variables``.  That is meant
    when a user constraint ties the flow (the hydro pass-through pattern), so an arc is *tied* when it has a
    non-zero ``constraint_flow_coeff``, is in a ``flowGroup__unit__node`` whose flowGroup has
    ``max_instant_flow`` or ``max_cumulative_flow``, or carries a ``unit__node__profile`` link with an
    ``upper_limit`` / ``fixed`` profile_method (the profile limits a zero arc too).  ``min_instant_flow`` /
    ``min_cumulative_flow`` bound from below only and do not tie.  Warnings (data can mean it, e.g. a free
    by-product output):

    * W1: a unit with an input whose outputs all have coefficient 0, some of them untied: the unit uses no input
      and those outputs are free (reported once per unit, not again by W2);
    * W2: any other untied arc with coefficient 0;
    * W3: ``capacity_max_coeff`` / ``capacity_min_coeff`` on an output with coefficient 0: no effect.

    A ``startup_only`` input arc (``startup_input_method``) has no flow: it is skipped.
    """
    # A startup_only arc is not an arc of the model (it has no flow): it is not an input here.
    only = startup_only_arcs(db)
    inputs = {u: [n for n in nodes if (u, n) not in only] for u, nodes in _arcs(db, "unit__inputNode").items()}
    inputs = {u: nodes for u, nodes in inputs.items() if nodes}
    outputs = _arcs(db, "unit__outputNode")
    zero: dict[str, set[tuple[str, str]]] = {}
    for cls in ("unit__inputNode", "unit__outputNode"):
        zero[cls] = {arc for arc, vals in _arc_values(db, cls, "conversion_flow_coeff").items()
                     if vals and all(v == 0.0 for v in vals)}
    zero["unit__inputNode"] -= only
    if not zero["unit__inputNode"] and not zero["unit__outputNode"]:
        return
    tied: set[tuple[str, str]] = set()
    for cls in ("unit__inputNode", "unit__outputNode"):
        tied.update(arc for arc, vals in _arc_values(db, cls, "constraint_flow_coeff").items()
                    if any(v != 0.0 for v in vals))
    limiting = (set(_explicit_values(db, "flowGroup", "max_instant_flow"))
                | set(_explicit_values(db, "flowGroup", "max_cumulative_flow")))
    for ent in db.find_entities(entity_class_name="flowGroup__unit__node"):
        group, unit, node = ent["entity_byname"][:3]
        if group in limiting:
            tied.add((unit, node))
    authored = _str_values(db, "unit__node__profile", "profile_method")
    default = parameter_definition_default(db, "unit__node__profile", "profile_method")
    for ent in db.find_entities(entity_class_name="unit__node__profile"):
        link = tuple(ent["entity_byname"])
        if authored.get(link, str(default)) in ("upper_limit", "fixed"):
            tied.add((link[0], link[1]))
    limit = _max_flow_unconstrained(db)
    reported: set[tuple[str, str]] = set()
    for unit in sorted(outputs):
        if unit not in inputs:
            continue
        arcs = [(unit, n) for n in outputs[unit]]
        if all(a in zero["unit__outputNode"] for a in arcs) and any(a not in tied for a in arcs):
            free = ", ".join(f"'{n}'" for u, n in arcs if (u, n) not in tied)
            run_warnings.warn("W-0216", unit, details={
                unit: f"free outputs {free}, up to max_flow_for_unconstrained_variables ({limit:.15g})"})
            reported.update(arcs)
    for cls, side in (("unit__inputNode", "input"), ("unit__outputNode", "output")):
        for unit, node in sorted(zero[cls]):
            if (unit, node) in tied or (unit, node) in reported:
                continue
            risk = "a dump load on the node" if side == "input" else "a free source on the node"
            run_warnings.warn("W-0217", (unit, node), side=side, details={
                (unit, node): f"{risk}, up to max_flow_for_unconstrained_variables ({limit:.15g})"})
    for param in ("capacity_max_coeff", "capacity_min_coeff"):
        for unit, node in sorted(set(_arc_values(db, "unit__outputNode", param)) & zero["unit__outputNode"]):
            run_warnings.warn("W-0218", (unit, node), details={(unit, node): param})
