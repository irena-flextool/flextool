"""Checks of unit (process) inputs: min-load efficiency, piecewise-linear efficiency, whole units of existing
capacity, start-up inputs, input shares, output minimum shares and zero conversion coefficients.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool import run_warnings
from flextool.input_data import MapValue
from flextool.input_derivation._fixed_flow_share import counted_minimums, shares_of
from flextool.input_derivation._method_constants import METHOD_LP, METHOD_MIP
from flextool.input_derivation._validators._common import (
    _process_methods,
    first_bad,
    linked,
    numbers_of,
    with_default,
    with_value,
)
from flextool.input_derivation._validators._time_facts import TimeFacts, rows

if TYPE_CHECKING:
    from flextool.input_data import InputData
    from flextool.input_derivation._piecewise import ParsedCurves

    Arc = tuple[str, str]


def validate_min_load_efficiency_inputs(data: InputData) -> None:
    """Check the conversion curve inputs of ``min_load_efficiency`` units.

    Errors (:class:`FlexToolConfigError`), for units with ``conversion_method = min_load_efficiency``, over every
    value of a scalar or a period / time / stochastic-time map:

    * ``efficiency_at_min_load`` not above 0 (the fuel use at minimum load would be infinite);
    * ``min_load`` not below 1 (the curve between minimum and full load would have no length).

    A unit without ``efficiency_at_min_load`` uses its ``efficiency`` at minimum load too (a flat curve: the fuel
    use is output / efficiency, as with constant_efficiency, while the minimum load still applies): a natural
    default, so no warning.
    """
    mle = sorted(unit for unit, method in with_default(data, "unit", "conversion_method").items()
                 if method == "min_load_efficiency")
    if not mle:
        return
    min_load = numbers_of(data.values("unit", "min_load"))
    eta_min = numbers_of(data.values("unit", "efficiency_at_min_load"))
    errors: list[str] = []
    for unit in mle:
        if any(v <= 0.0 for v in eta_min.get(unit, [])):
            errors.append(f"unit '{unit[0]}': efficiency_at_min_load {_fmt(eta_min[unit])} must be above 0")
        if any(v >= 1.0 for v in min_load.get(unit, [])):
            errors.append(f"unit '{unit[0]}': min_load {_fmt(min_load[unit])} must be below 1 for a "
                          "min_load_efficiency unit (use constant_efficiency for a unit that only runs at full load)")
    if errors:
        raise FlexToolConfigError("min_load_efficiency inputs: " + "; ".join(errors) + ".")


def _has_time_level(value: Any, timesteps: set[str]) -> bool:
    """An ``efficiency`` value with a time level: a map of two or more levels (period+time, stochastic time),
    a map whose level is named ``time`` / ``t``, or an unnamed one keyed by timesteps (a Spine time series is read
    as a map named ``time``)."""
    if not isinstance(value, MapValue):
        return False
    if any(isinstance(v, MapValue) for v in value.values):
        return True
    label = (value.index_name or "").strip().lower()
    if label in ("time", "t"):
        return True
    if label in ("", "x"):
        return any(str(k) in timesteps for k in value.indexes)
    return False


def _coefficient_constraints(data: InputData) -> dict[Arc, list[str]]:
    """``{input arc: the constraints that its constraint_flow_coeff names}``."""
    return {arc: [str(key) for key in value.indexes]
            for arc, _, value in rows(data.values("unit__inputNode", "constraint_flow_coeff")) if isinstance(value, MapValue)}


def _piecewise_w7_items(data: InputData, unit: str, inputs: list[str], remapped: bool,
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
    for r, ud, u, n in data.entities("reserve__upDown__unit__node"):
        if u == unit and ud == "up" and n in on:
            items.append((f"upward reserve '{r}'", n))
    minimum = (with_value(data.values("flowGroup", "min_instant_flow"))
               | with_value(data.values("flowGroup", "min_cumulative_flow")))
    for g, u, n in data.entities("flowGroup__unit__node"):
        if u == unit and n in on and (g,) in minimum:
            items.append((f"flowGroup '{g}' minimum", n))
    if inertia_from_flow:
        has_inertia = with_default(data, "group", "has_inertia")
        node_groups: dict[str, list[str]] = {}
        for g, n in data.entities("group__node"):
            if has_inertia.get((g,)) == "yes":
                node_groups.setdefault(n, []).append(g)
        for (u, n), values in numbers_of(data.values("unit__inputNode", "inertia_constant")).items():
            if u == unit and n in on and any(x != 0.0 for x in values):
                for g in sorted(node_groups.get(n, [])):
                    items.append((f"inertia for group '{g}'", n))
    if remapped:
        return items
    for (u, n, prof), method in with_default(data, "unit__node__profile", "profile_method").items():
        if u == unit and n in on and method in ("lower_limit", "fixed"):
            items.append((f"profile '{prof}' ({method})", n))
    # (a constraint that the scenario leaves out has the default)
    senses, default_sense = with_default(data, "constraint", "sense"), str(data.definition("constraint", "sense").default)
    for (u, n), constraints in _coefficient_constraints(data).items():
        if u == unit and n in on:
            items += [(f"constraint '{cn}'", n) for cn in constraints
                      if senses.get((cn,), default_sense) in ("greater_than", "equal")]
    for (u, n), method in with_default(data, "unit__inputNode", "ramp_method").items():
        if u == unit and n in on and method in ("ramp_limit", "both"):
            items.append(("ramp limit", n))
    return items


def _piecewise_w7_values(data: InputData, inputs: list[str]) -> list[tuple[str, str, str]]:
    """``[(commodity, what, input node)]``: a commodity of an input node of a multi-line piecewise_linear unit with
    a negative ``price`` or ``co2_content`` (a credit under a CO2 price) in some period or step (W7): where the
    input has a negative value, burning it above the curve pays."""
    on = set(inputs)
    negative = {par: {hit.entity[0] for hit in first_bad(data.values("commodity", par), lambda x: x < 0.0)}
                for par in ("price", "co2_content")}
    out: list[tuple[str, str, str]] = []
    for c, n in data.entities("commodity__node"):
        if n not in on:
            continue
        if c in negative["price"]:
            out.append((c, "a negative price", n))
        if c in negative["co2_content"]:
            out.append((c, "a negative co2_content (a credit under a CO2 price)", n))
    return out


def validate_piecewise_linear_inputs(data: InputData, facts: TimeFacts, curves: ParsedCurves) -> None:
    """Check the inputs of ``piecewise_linear`` units (``specs/piecewise_efficiency_final.md`` §5).  *curves*: the
    scenario's ``piecewise_linear_efficiency``.

    Errors (one :class:`FlexToolConfigError` with all of them): E1 a ``piecewise_linear`` unit without
    ``piecewise_linear_efficiency``; E2 / E10 a value that is not a curve or a curve per period (the shape
    resolver's message; a level-1 key that is no period of the database); E3-E8 a curve with a load key that is
    not above 0 and at most 1, a load given twice, no point at load 1, an efficiency not above 0, a fuel use that
    falls, or an incremental heat rate that falls (with the nearest accepted curve) -- per curve E3-E6, then E7, then
    E8 (:func:`flextool.input_derivation._piecewise.parse_piecewise_curves`); E9 a time-varying ``efficiency``;
    E12 no input or no output (``startup_only`` inputs do not count).  E11 (a solve period without a curve) is the
    engine reader's.

    Warnings: W1 a curve whose efficiency rises from the first point to the second (online variables) with a
    ``min_load`` below its first point (none = 0); W7 a multi-line unit with an input item the input can meet by
    burning above the curve (:func:`_piecewise_w7_items`) or an input commodity with a negative price or
    co2_content (:func:`_piecewise_w7_values`).  W3 (auto start-ups) is the classifier's
    (``_process_method.derive_process_method``), W4 :func:`validate_startup_inputs`'.  Values of another method
    are not reported (they are kept for that method): ``efficiency`` / ``efficiency_at_min_load`` without a time
    level on a piecewise_linear unit, and ``piecewise_linear_efficiency`` on a unit of another conversion_method.
    """
    from flextool.engine.input._piecewise_curve import curves_by_unit, piecewise_unit_flags, rises_first, segment

    pw = sorted(unit for (unit,), method in with_default(data, "unit", "conversion_method").items()
                if method == "piecewise_linear")
    if not pw:
        return
    errors: list[str] = []
    for unit in pw:
        if unit not in curves.by_unit:
            errors.append(f"unit '{unit}': conversion_method piecewise_linear needs piecewise_linear_efficiency (a "
                          "map from load share to efficiency)")
    for unit in pw:
        errors.extend(curves.errors(unit, facts.period_names))
    for (unit,), _, value in rows(data.values("unit", "efficiency")):
        if unit in pw and _has_time_level(value, facts.timesteps):
            errors.append(f"unit '{unit}': a piecewise_linear unit cannot have a time-varying efficiency; its "
                          "curve is piecewise_linear_efficiency (efficiency is not used)")
    inputs = _flow_inputs(data)
    outputs = linked(data, "unit__outputNode")
    for unit in pw:
        if not inputs.get(unit) or not outputs.get(unit):
            errors.append(f"unit '{unit}': a piecewise_linear unit needs at least one input and one output")
    if errors:
        raise FlexToolConfigError("piecewise_linear inputs: " + "; ".join(errors) + ".")

    by_unit = curves_by_unit(curves.frame)
    floors = {unit: _min_load_floors(value, facts.period_names)
              for (unit,), _, value in rows(data.values("unit", "min_load"))}
    n_inputs = linked(data, "unit__inputNode")
    # (the constant 0 is no delay)
    delayed = {unit for (unit,), _, delay in rows(data.values("unit", "delay")) if delay != 0}
    # W7 inertia: a unit without online variables (or a solve that leaves them out) counts inertia from its flow.
    startup = with_default(data, "unit", "startup_method")
    min_time = with_default(data, "unit", "minimum_time_method")
    # Only the solves the scenario runs (a solve that no model runs leaves nothing out).
    run = set(facts.used_solves)
    online_left_out = any(v in ("online", "online_ramps")
                          for (solve,), v in with_default(data, "solve", "reduce_unit_detail_method").items() if solve in run)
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
        has_online = (startup.get((unit,)) != "no_startup" or min_time.get((unit,), "none") != "none"
                      or piecewise_unit_flags(by_d.values()).needs_online)
        for item, node in _piecewise_w7_items(data, unit, inputs.get(unit, []), remapped,
                                              inertia_from_flow=not has_online or online_left_out):
            run_warnings.warn("W-0204", (unit, node), details={(unit, node): item})
        for commodity, what, node in _piecewise_w7_values(data, inputs.get(unit, [])):
            run_warnings.warn("W-0204", (unit, node), details={(unit, node): f"commodity '{commodity}' has {what}"})


def warn_existing_not_whole_units(data: InputData, provider) -> None:
    """Print a warning for each unit / connection with integer online variables whose ``existing`` is not a whole
    number of units.

    With ``virtual_unitsize`` set, ``existing`` is the number of units (capacity = existing × virtual_unitsize; the
    ``params._existing`` capacity cascade), so the unit count is ``existing`` itself.  An integer online variable
    (``process_online_integer``: ``startup_method`` ``integer``) counts whole units up to that count, so a count such
    as 2.5 cannot all be online.  Without ``virtual_unitsize`` the entity is one unit of its existing capacity, a
    whole number by construction, so it is not checked.  Nodes and investments have no integer variables, so they
    are not checked either.  Reads the integer set from the Provider (after ``emit_process_method_projections``).
    The input derivation runs once per scenario, so each entity is reported once per run.  Results are unchanged.
    """
    key = "solve_data/process_online_integer"
    if not provider.has(key):
        return
    frame = provider.get(key)
    if frame is None or frame.height == 0:
        return
    integer = {str(x) for x in frame.get_column(frame.columns[0]).to_list()}
    for cls in ("unit", "connection"):
        unitsize = {name: vals[0] for (name,), vals in numbers_of(data.values(cls, "virtual_unitsize")).items()
                    if name in integer and vals[0] > 0.0}
        for (name,), existing in sorted(numbers_of(data.values(cls, "existing")).items()):
            size = unitsize.get(name)
            if size is None:
                continue
            fractional = [e for e in dict.fromkeys(existing) if abs(e - round(e)) > 1e-6 * max(1.0, abs(e))]
            if not fractional:
                continue
            counts = ", ".join(f"{e:g}" for e in fractional)
            run_warnings.warn("W-0205", name, cls=cls,
                              details={name: f"existing {counts} units of virtual_unitsize {size:g} MW"})


def _numbers_in(value: Any) -> Iterator[float]:
    """Every number of a value or of a branch of a map."""
    if isinstance(value, MapValue):
        for under in value.values:
            yield from _numbers_in(under)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield value


def _min_load_floors(value: Any, periods: set[str]) -> dict[str | None, float]:
    """The smallest ``min_load`` of a unit's value per period: ``{period: smallest value}`` for a map whose
    level-1 keys are all periods of ``periods`` (a period map, or a period map of time series), else
    ``{None: smallest value}`` (a constant, a time map or a time series); ``{}`` without a numeric value."""
    if isinstance(value, MapValue) and value.indexes and all(str(k) in periods for k in value.indexes):
        floors = {str(key): min(_numbers_in(under), default=None) for key, under in zip(value.indexes, value.values)}
    else:
        floors = {None: min(_numbers_in(value), default=None)}
    return {period: floor for period, floor in floors.items() if floor is not None}


#: unit__inputNode.startup_input_method values that give the arc a start-up role.
STARTUP_ROLES: tuple[str, ...] = ("startup_and_input", "startup_only")


def startup_only_arcs(data: InputData) -> set[Arc]:
    """The ``unit__inputNode`` arcs with ``startup_input_method`` ``startup_only``: not arcs of the model (the
    engine readers hide them), so the arc checks skip them."""
    return {arc for arc, method in with_default(data, "unit__inputNode", "startup_input_method").items()
            if method == "startup_only"}


def _flow_inputs(data: InputData) -> dict[str, list[str]]:
    """``{unit: its input nodes}`` without the ``startup_only`` arcs; a unit with no other input is left out."""
    only = startup_only_arcs(data)
    inputs = {unit: [node for node in nodes if (unit, node) not in only]
              for unit, nodes in linked(data, "unit__inputNode").items()}
    return {unit: nodes for unit, nodes in inputs.items() if nodes}


def validate_startup_inputs(data: InputData, modelled: InputData, provider) -> None:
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

    Warnings: W1 a start-up role without ``startup_energy`` (or with only zeros): no draw; W3 a start-up node of type ``commodity`` that is
    not a node of a commodity (the draw has no price and no balance: it goes nowhere); W4 a unit whose every
    input is ``startup_only`` and that has no profile (its output costs only the start-up energy); W5 a
    ``startup_and_input`` arc with a ``constraint_flow_coeff`` or in a flow group: the start-up input is not in
    them (v1); W6 a ``min_load_efficiency`` or ``piecewise_linear`` unit whose every input is ``startup_only``
    (its part-load section / curve has no input to draw from).  Flow parameters on a ``startup_only`` arc are
    values of the arc's other methods and are not reported.  *modelled*: *data* with the storages as the engine models
    them (the ``node_type`` of the nodes).
    """
    methods = with_default(data, "unit__inputNode", "startup_input_method")
    roles = {arc: m for arc, m in methods.items() if m in STARTUP_ROLES}
    energy = data.values("unit__inputNode", "startup_energy")
    with_energy = with_value(energy)
    if not roles and not with_energy:
        return
    errors: list[str] = []
    just = sorted(arc for arc in with_energy if methods.get(arc, "just_input") == "just_input")
    if just:
        errors.append("startup_energy is set on arc(s) with startup_input_method just_input, where it has no "
                      f"effect: {', '.join(f'({u}, {n})' for u, n in just)}. Set startup_input_method "
                      "startup_and_input or startup_only, or remove startup_energy.")
    negative = sorted(hit.entity for hit in first_bad(energy, lambda v: v < 0.0))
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
    outputs = set(data.entities("unit__outputNode"))
    flow_coeff_only = sorted(only & numbers_of(data.values("unit__inputNode", "constraint_flow_coeff")).keys())
    if flow_coeff_only:
        errors.append("constraint_flow_coeff is set on startup_only arc(s), which have no flow: "
                      f"{', '.join(f'({u}, {n})' for u, n in flow_coeff_only)}. Remove it, or use "
                      "startup_input_method startup_and_input.")
    named: list[str] = []
    for cls, unit_at, node_at in (("unit__node__profile", 0, 1), ("flowGroup__unit__node", 1, 2),
                                  ("reserve__upDown__unit__node", 2, 3)):
        for byname in data.entities(cls):
            arc = (byname[unit_at], byname[node_at])
            if arc in only and arc not in outputs:
                named.append(f"{cls} ({', '.join(byname)})")
    if named:
        errors.append("these entities name a startup_only arc, which has no flow: "
                      f"{', '.join(sorted(named))}. Remove them, or use startup_input_method startup_and_input.")
    if errors:
        raise FlexToolConfigError("Invalid start-up inputs:\n  " + "\n  ".join(errors))

    draws = {hit.entity for hit in first_bad(energy, lambda v: v != 0.0)}
    for arc in sorted(roles):
        if arc not in draws:
            run_warnings.warn("W-0206", arc, details={arc: f"startup_input_method {roles[arc]}"})
    node_types = with_default(modelled, "node", "node_type")
    commodity_nodes = {node for _commodity, node in data.entities("commodity__node")}
    for u, n in sorted(roles):
        if node_types.get((n,)) == "commodity" and n not in commodity_nodes:
            run_warnings.warn("W-0208", (u, n))
    inputs = linked(data, "unit__inputNode")
    with_profile = {unit for unit, _node, _profile in data.entities("unit__node__profile")}
    curve_units = {unit: method for (unit,), method in with_default(data, "unit", "conversion_method").items()
                   if method in ("min_load_efficiency", "piecewise_linear")}
    for u in sorted(inputs):
        if not all((u, n) in only for n in inputs[u]):
            continue
        if u not in with_profile:
            run_warnings.warn("W-0209", u)
        if u in curve_units:
            run_warnings.warn("W-0210", u, details={u: curve_units[u]})
    groups_of: dict[Arc, list[str]] = {}
    for g, u, n in data.entities("flowGroup__unit__node"):
        groups_of.setdefault((u, n), []).append(g)
    cn_of = _coefficient_constraints(data)
    for arc in sorted(a for a, m in roles.items() if m == "startup_and_input"):
        where = ([f"constraint {cn}" for cn in cn_of.get(arc, [])]
                 + [f"flowGroup {g}" for g in sorted(groups_of.get(arc, []))])
        if where:
            run_warnings.warn("W-0211", arc, details={arc: ", ".join(where)})


def validate_unit_input_shares(data: InputData) -> None:
    """Check ``unit__inputNode.input_share_min`` / ``input_share_max``.

    Runs once per scenario.  Only inputs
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
    inputs = _flow_inputs(data)
    if not inputs:
        return
    share_min = numbers_of(data.values("unit__inputNode", "input_share_min"))
    share_max = numbers_of(data.values("unit__inputNode", "input_share_max"))
    if not share_min and not share_max:
        return
    conv = numbers_of(data.values("unit__inputNode", "conversion_flow_coeff"))
    split_inputs = shares_of(data, "input")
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
                    f"{_fmt(mins)} is outside [0, 1]; re-author or delete it")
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
        # The inputs with a fixed_flow_share have one minimum, which counts times the share.
        live_mins = list(counted_minimums({n: max(share_min.get((unit, n), [0.0])) for n in live}, split_inputs.get(unit, {})).values())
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


def validate_min_share_of_min_load(data: InputData, provider) -> None:
    """Check ``unit__outputNode.min_share_of_min_load`` against the per-unit
    minimum load.

    The minimum load is once per unit on the sum of its outputs
    (``Σ outputs ≥ min_load × online capacity``) and carries no
    coefficient; ``min_share_of_min_load`` is an optional extra floor on one
    output of a multi-output unit.  Runs once per scenario.

    * Error: an explicit ``min_share_of_min_load`` outside [0, 1].
    * Warning: a unit with online variables and ``min_load > 0`` where a
      value below 1 does nothing: on a unit with one output, or 0 on every
      output of a unit with several (the old way to lower or switch off the
      minimum load).  Any other share of a unit with several outputs is a
      choice, the extra floor.
    * Warning: a multi-output online unit whose per-output floors
      ``Σ_k min_share_of_min_load_k · min_load > 1`` or
      ``min_share_of_min_load_k · min_load > max_share_of_capacity_k`` may be
      unable to run while online (static values only; availability and
      time-varying values are not checked).
    (A unit whose outputs all have ``conversion_flow_coeff = 0`` is reported by
    :func:`validate_zero_conversion_coeff`.)
    """
    outputs = linked(data, "unit__outputNode")
    if not outputs:
        return
    cmin = numbers_of(data.values("unit__outputNode", "min_share_of_min_load"))
    bad = [f"unit '{u}' output '{n}': {_fmt(v)}"
           for (u, n), v in sorted(cmin.items())
           if any(x < 0.0 or x > 1.0 for x in v)]
    if bad:
        raise FlexToolConfigError(
            "min_share_of_min_load must lie in [0, 1]:\n  " + "\n  ".join(bad))
    min_load = {unit: max(vals) for (unit,), vals in numbers_of(data.values("unit", "min_load")).items()}
    if not min_load:
        return
    methods = _process_methods(provider)
    online = {p for p, mth in methods.items() if mth in METHOD_LP | METHOD_MIP}
    cmax = numbers_of(data.values("unit__outputNode", "max_share_of_capacity"))
    conv = numbers_of(data.values("unit__outputNode", "conversion_flow_coeff"))
    split_outputs = shares_of(data, "output")
    for unit in sorted(outputs):
        ml = min_load.get(unit, 0.0)
        if ml <= 0.0 or unit not in online:
            continue
        # Without an output whose conversion_flow_coeff is not 0: validate_zero_conversion_coeff reports it.
        live = [n for n in outputs[unit]
                if any(v != 0.0 for v in conv.get((unit, n), [1.0]))]
        given = [max(cmin[(unit, n)]) for n in live if (unit, n) in cmin]
        if given and (max(given) < 1.0 if len(live) < 2 else len(given) == len(live) and max(given) == 0.0):
            run_warnings.warn("W-0214", unit)
        if len(live) < 2:
            continue
        floors = counted_minimums({n: max(cmin.get((unit, n), [0.0])) for n in live}, split_outputs.get(unit, {}))
        total = sum(floors.values()) * ml
        over_cap = [n for n in live
                    if floors[n] * ml > min(cmax.get((unit, n), [1.0])) + 1e-12]
        if total > 1.0 + 1e-9 or over_cap:
            run_warnings.warn("W-0215", unit, details={unit: (
                f"the floors (min_share_of_min_load x min_load) sum to {total:g} of the capacity"
                if total > 1.0 + 1e-9 else "the floors exceed max_share_of_capacity on " + ", ".join(over_cap))})


def _max_flow_unconstrained(data: InputData) -> float:
    cls, name = "model", "max_flow_for_unconstrained_variables"
    for given in numbers_of(data.values(cls, name)).values():
        return max(given)
    default = data.definition(cls, name).default
    return float(default) if isinstance(default, (int, float)) else 1e6


def validate_zero_conversion_coeff(data: InputData) -> None:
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
    * W3: ``max_share_of_capacity`` / ``min_share_of_min_load`` on an output with coefficient 0: no effect.

    A ``startup_only`` input arc (``startup_input_method``) has no flow: it is skipped.
    """
    zero: dict[str, set[Arc]] = {}
    for cls in ("unit__inputNode", "unit__outputNode"):
        zero[cls] = {arc for arc, vals in numbers_of(data.values(cls, "conversion_flow_coeff")).items()
                     if all(v == 0.0 for v in vals)}
    zero["unit__inputNode"] -= startup_only_arcs(data)
    if not zero["unit__inputNode"] and not zero["unit__outputNode"]:
        return
    tied: set[Arc] = set()
    for cls in ("unit__inputNode", "unit__outputNode"):
        tied.update(hit.entity for hit in first_bad(data.values(cls, "constraint_flow_coeff"), lambda v: v != 0.0))
    limiting = (with_value(data.values("flowGroup", "max_instant_flow"))
                | with_value(data.values("flowGroup", "max_cumulative_flow")))
    tied.update((unit, node) for group, unit, node in data.entities("flowGroup__unit__node") if (group,) in limiting)
    tied.update((unit, node) for (unit, node, _profile), method
                in with_default(data, "unit__node__profile", "profile_method").items() if method in ("upper_limit", "fixed"))
    limit = _max_flow_unconstrained(data)
    inputs, outputs = _flow_inputs(data), linked(data, "unit__outputNode")
    reported: set[Arc] = set()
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
    for param in ("max_share_of_capacity", "min_share_of_min_load"):
        for unit, node in sorted(numbers_of(data.values("unit__outputNode", param)).keys() & zero["unit__outputNode"]):
            run_warnings.warn("W-0218", (unit, node), details={(unit, node): param})
