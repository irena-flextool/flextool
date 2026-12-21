"""Part of data version 88 (FlexTool 4.8.0): ``dispatch_realization_method`` ``separate_dispatch`` becomes a market
design, and the ``startup_methods`` members ``linear_fix_in_uc`` / ``integer_fix_in_uc`` their plain counterparts
(``specs/market_simulation/m5/spec.md``).

A solve with ``separate_dispatch`` (in alternative *A*) was a stochastic solve (1) that tied across its forecasts the
units online of the ``_fix_in_uc`` units, followed by an engine-added realization solve that kept them.  It becomes
the design solve of a two-stage market design: in *A* its ``solve_mode`` is ``market_design`` and its
``market_stages`` the two new stage solves ``<solve>_uc`` and ``<solve>_dispatch`` (``_2``, ``_3``, … when the name
is taken); where a scenario takes the solve's ``solve_mode`` from an alternative ranked above *A*, that alternative
gets the design rows too, unless another scenario reads it without the design (then the step names the scenarios it
cannot reproduce: :func:`plan_design_modes`).  Each stage gets a copy of every value of the solve in every alternative (the same precedence in every
scenario), its ``dispatch_realization_method`` ``within_solve`` where the solve had ``separate_dispatch``; the uc stage
fixes ``online`` of the new group ``fix_in_uc`` in *A*.  The group holds every unit and connection with a
``_fix_in_uc`` startup method in some alternative; its membership follows that value through entity alternatives
(active where the value was a ``_fix_in_uc`` member, inactive where it was another one), so a scenario has the
entity in the group exactly when it was a ``_fix_in_uc`` unit there.  ``separate_dispatch`` was ignored on an
investment solve that does not roll (W-0640) and refused on a solve that contains solves: there it becomes
``within_solve``.  Where a scenario has no ``solve_mode`` row of the solve (a single solve), its stages get
``solve_mode`` ``single_solve`` in *A*;
``rolling_duration`` stays on the design solve (it ends the design's clock).  Every
``_fix_in_uc`` value and default becomes ``linear`` / ``integer``, and the members ``separate_dispatch``,
``linear_fix_in_uc`` and ``integer_fix_in_uc`` leave their lists.  The step marks every extension installed before
this part, so a market design has the extensions *complex solves* and *stochastics* it needs.  The v83
behaviour-change marker of the ``separate_dispatch`` solves (the 4.7.0 notice W-0636 about their solve (1)) goes with the method.

``_fix_in_uc`` units also kept their units online in the realization solve FlexTool added after a ``within_solve`` solve
with a ``realized: yes`` branch: a single solve, and a rolling solve in a model with delayed units (``unit.delay``;
without delays a rolling ``within_solve`` solve realized in its own rolls and pinned nothing).  In a database with a
``_fix_in_uc`` value such a solve (no investment solve, not containing or contained in solves) becomes the same
two-stage design in its ``within_solve`` alternatives (``specs/market_simulation/m5b/spec.md``).  A realization that
stays — of a stochastic investment solve, or one the author declared after a stochastic solve — now decides the units
online again: the step prints the ``_fix_in_uc`` entities and those solves.
"""
from __future__ import annotations

from spinedb_api import Array, Map, from_database, to_database

from flextool.update_flextool.db_migration.common import (
    BEHAVIOUR_CHANGE_MARKER_PREFIX,
    _attach_list_defaults,
    _describe_pv,
    _detach_list_defaults,
    _list_members,
    _pdef_or_none,
    plan_scenario_writes,
    scenario_alternatives,
    scenarios_text,
    winning_alternative,
    winning_value,
)
from flextool.update_flextool.db_migration.v83 import (
    V83_SEPARATE_DISPATCH_MARKER,
    _v83_check_members,
    _v83_check_no_references,
)
from flextool.update_flextool.extensions import read_installed, resolve_description

SEPARATE_DISPATCH = "separate_dispatch"
WITHIN_SOLVE = "within_solve"
#: ``startup_methods`` members that go, and the member each value becomes.
FIX_IN_UC = {"linear_fix_in_uc": "linear", "integer_fix_in_uc": "integer"}
#: The group of the units and connections the uc stage fixes the units online of.
GROUP = "fix_in_uc"
#: The suffixes of the uc stage and the realization stage of a migrated solve.
STAGE_SUFFIXES = ("_uc", "_dispatch")
#: The ``solve`` parameters a stage does not copy (the design's and the stage's own market parameters;
#: ``contains_solves``: a migrated solve contains none; ``rolling_duration``: it stays on the design solve, whose
#: clock it ends as it ended the rolls; ``invest_periods`` / ``realized_invest_periods``: a migrated solve rolls or
#: is single without them, and a stage decides no investments, as the rolls of a rolling solve did not).
NOT_COPIED = frozenset(("market_stages", "fixes", "decision_offset", "lead_time", "fixing_duration",
                        "contains_solves", "rolling_duration", "invest_periods", "realized_invest_periods"))
#: The parameters that make a solve an investment solve (``separate_dispatch`` was ignored there).
_INVEST = ("invest_periods", "realized_invest_periods")

_UNIT_STARTUP_OLD = (
    "[choice] Whether the unit has online variables, and of which kind.\n"
    "- `no_startup` (default): the unit has **no** online variables.\n"
    "- `linear`: **any share** of the capacity can be online.\n"
    "- `integer`: only **whole units** are online, a MIP that is slower to solve.\n"
    "- `linear_fix_in_uc`: as `linear`, and a realization solve **keeps** the units online that the stochastic solve "
    "chose.\n"
    "- `integer_fix_in_uc`: as `integer`, and a realization solve **keeps** the units online that the stochastic "
    "solve chose.")
UNIT_STARTUP_TEXT = (
    "[choice] Whether the unit has online variables, and of which kind.\n"
    "- `no_startup` (default): the unit has **no** online variables.\n"
    "- `linear`: **any share** of the capacity can be online.\n"
    "- `integer`: only **whole units** are online, a MIP that is slower to solve.")
_CONNECTION_STARTUP_HEAD = (
    "[choice] Whether the connection has online capacity, and of which kind.\n"
    "- `no_startup` (default): the connection has **no** online capacity.\n"
    "- `linear`: **any share** of the capacity can be online.\n"
    "- `integer`: only **whole units** are online, a MIP that is slower to solve.\n")
_CONNECTION_FIX_IN_UC = (
    "- `linear_fix_in_uc`: as `linear`, and a realization solve **keeps** the online capacity of the stochastic "
    "solve.\n"
    "- `integer_fix_in_uc`: as `integer`, and a realization solve **keeps** the online capacity of the stochastic "
    "solve.\n")
_CONNECTION_TAIL = "- The online capacity **limits** the flows and reserves in both directions, with no minimum load."
_CONNECTION_DC = "\n- It is **not allowed** on the lines of a `dc_power_flow_with_angles` group."
_CONNECTION_STARTUP_OLD = {"base": _CONNECTION_STARTUP_HEAD + _CONNECTION_FIX_IN_UC + _CONNECTION_TAIL,
                           "variants": {"transfer_physics": _CONNECTION_STARTUP_HEAD + _CONNECTION_FIX_IN_UC
                                        + _CONNECTION_TAIL + _CONNECTION_DC}}
#: The ``connection.startup_method`` description; the line on dc power flow needs *transfer physics*
#: (``extensions.DESCRIPTION_VARIANTS`` holds the core text).
CONNECTION_STARTUP_TEXT = {"base": _CONNECTION_STARTUP_HEAD + _CONNECTION_TAIL,
                           "variants": {"transfer_physics": _CONNECTION_STARTUP_HEAD + _CONNECTION_TAIL
                                        + _CONNECTION_DC}}
_DISPATCH_HEAD = (
    "[choice] How a solve with `stochastic_branches` is solved.\n"
    "- `deterministic` (default): the forecasts are **ignored**, and the solve uses the `realized: yes` branch.\n"
    "- `within_solve`: the forecasts are **solved together**, and the `realized: yes` branch is realized.\n")
_DISPATCH_TAIL = "- An **investment solve** ignores it and follows `invest_solve_branching_method`."
_DISPATCH_OLD = (_DISPATCH_HEAD + "- `separate_dispatch`: a stochastic solve **commits** the `_fix_in_uc` units, then a "
                 "realization solve dispatches.\n" + _DISPATCH_TAIL)
DISPATCH_TEXT = _DISPATCH_HEAD + _DISPATCH_TAIL
#: ``{(class, name): (the text step 87 writes, the text of step 88)}``, each possibly with extension variants.
TEXTS: dict[tuple[str, str], tuple[object, object]] = {
    ("unit", "startup_method"): (_UNIT_STARTUP_OLD, UNIT_STARTUP_TEXT),
    ("connection", "startup_method"): (_CONNECTION_STARTUP_OLD, CONNECTION_STARTUP_TEXT),
    ("solve", "dispatch_realization_method"): (_DISPATCH_OLD, DISPATCH_TEXT),
}


def _free_name(taken: set[str], base: str) -> str:
    """*base*, or the first of ``<base>_2``, ``<base>_3``, … not in *taken*."""
    if base not in taken:
        return base
    k = 2
    while f"{base}_{k}" in taken:
        k += 1
    return f"{base}_{k}"


def _names(db, entity_class: str) -> set[str]:
    return {e["name"] for e in db.get_items("entity", entity_class_name=entity_class)}


def _set_value(db, solve: str, name: str, alternative: str, parsed) -> None:
    """Write *parsed* into ``solve`` *name* of *solve* in *alternative*: a row there is updated, else one is added."""
    val, typ = to_database(parsed)
    row = next(iter(db.find_parameter_values(entity_class_name="solve", entity_byname=(solve,),
                                             parameter_definition_name=name, alternative_name=alternative)), None)
    if row is not None:
        db.update_parameter_value(id=row["id"], value=val, type=typ)
    else:
        db.add_parameter_value(entity_class_name="solve", entity_byname=(solve,), parameter_definition_name=name,
                               alternative_name=alternative, value=val, type=typ)


def _solve_values(db, solve: str) -> list:
    return [pv for pv in db.find_parameter_values(entity_class_name="solve", entity_byname=(solve,))]


def _fix_in_uc_values(db) -> list:
    """The ``_fix_in_uc`` values of every definition on ``startup_methods`` (every class and alternative)."""
    out = []
    for pdef in db.get_items("parameter_definition"):
        if pdef["parameter_value_list_name"] != "startup_methods":
            continue
        out += [pv for pv in db.find_parameter_values(entity_class_name=pdef["entity_class_name"],
                                                      parameter_definition_name=pdef["name"])
                if isinstance(pv["parsed_value"], str) and pv["parsed_value"] in FIX_IN_UC]
    return out


def _group_memberships(db, group: str) -> None:
    """``group__unit`` / ``group__connection`` (*group*, E) for every unit and connection E with a ``_fix_in_uc``
    ``startup_method`` in some alternative, active in each alternative where E has a ``startup_method`` value iff
    that value is a ``_fix_in_uc`` member.  Must run before the values are rewritten."""
    for cls in ("unit", "connection"):
        if not db.get_item("entity_class", name=f"group__{cls}") or _pdef_or_none(db, cls, "startup_method") is None:
            continue
        by_entity: dict[str, dict[str, bool]] = {}
        for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name="startup_method"):
            value = pv["parsed_value"]
            if isinstance(value, str):
                by_entity.setdefault(pv["entity_byname"][0], {})[pv["alternative_name"]] = value in FIX_IN_UC
        for entity, by_alt in sorted(by_entity.items()):
            if not any(by_alt.values()):
                continue
            byname = (group, entity)
            db.add_entity(entity_class_name=f"group__{cls}", entity_byname=byname)
            for alternative, active in sorted(by_alt.items()):
                db.add_entity_alternative(entity_class_name=f"group__{cls}", entity_byname=byname,
                                          alternative_name=alternative, active=active)


def _single_solve_realized_window(values: list) -> "set[str] | None":
    """The periods from the first to the last realized period (in ``period_timeset`` order) of a single solve whose
    ``realized_periods`` and ``period_timeset`` (a 1-D map) have one value each, when that is fewer than its periods:
    the window the engine-added realization solve of a single ``separate_dispatch`` solve dispatched.  ``None``
    otherwise (a rolling solve dispatched every period; with values in several alternatives the copies keep every
    period)."""
    by_name: dict[str, list] = {}
    for pv in values:
        by_name.setdefault(pv["parameter_definition_name"], []).append(pv["parsed_value"])
    if any(m != "single_solve" for m in by_name.get("solve_mode", [])):
        return None
    timesets, realized = by_name.get("period_timeset", []), by_name.get("realized_periods", [])
    if len(timesets) != 1 or len(realized) != 1 or not isinstance(timesets[0], Map):
        return None
    if any(isinstance(v, Map) for v in timesets[0].values):
        return None
    periods = [str(k) for k in timesets[0].indexes]
    real = {str(v) for v in (realized[0].values if isinstance(realized[0], Array) else [realized[0]])}
    where = [i for i, period in enumerate(periods) if period in real]
    if not where:
        return None
    window = set(periods[where[0]:where[-1] + 1])
    return window if window != set(periods) else None


def plan_design_modes(methods: dict, modes: dict, alternatives: list[str], scenarios: dict):
    """Where the design solve and its stages get ``solve_mode`` so that every scenario whose method comes from an
    alternative of *alternatives* runs the market design.  Pure.

    *methods* / *modes*: the solve's ``{alternative: value}`` of ``dispatch_realization_method`` / ``solve_mode``.
    A design scenario takes its method from one of *alternatives*.  The design solve has ``market_design`` in
    *alternatives*; where a design scenario takes ``solve_mode`` from an alternative above them, that alternative is
    asked for ``market_design`` as well (a write that would change a scenario without the design is dropped).  The
    stages copy the solve's ``solve_mode`` rows; a design scenario without one asks for ``single_solve`` in its method's
    alternative (a stage without ``solve_mode`` rolls); a scenario that reads ``market_design`` on the planned rows
    without being a design scenario (another method wins over the design's alternative there) runs the stages too and
    keeps their ``solve_mode``; the other scenarios do not run them.  A solve without any ``solve_mode`` row gets
    ``single_solve`` in every alternative of *alternatives*.  Returns ``(design plan, stage plan)``
    (:class:`~.common.ScenarioWritePlan`)."""
    design = {s: m for s, alts in scenarios.items() if (m := winning_alternative(alts, methods)) in alternatives}
    after = {**modes, **{alternative: "market_design" for alternative in alternatives}}
    design_plan = plan_scenario_writes(
        scenarios, {s: (winning_alternative(scenarios[s], after), "market_design") for s in design}, current=after)
    planned = {**after, **design_plan.writes}
    stage_plan = plan_scenario_writes(
        scenarios, {s: (m, "single_solve") for s, m in design.items()
                    if winning_alternative(scenarios[s], modes) is None},
        current=modes, ignored={s for s, alts in scenarios.items() if winning_value(alts, planned) != "market_design"},
        fallback=None if modes else {alternative: "single_solve" for alternative in alternatives})
    return design_plan, stage_plan


def _make_design(db, solve: str, alternatives: list[str], taken: set[str], group: str,
                 scenarios: dict) -> tuple[str, str, list[str]]:
    """Make *solve* the design solve of a two-stage market design in *alternatives*, where its
    ``dispatch_realization_method`` is ``separate_dispatch`` or ``within_solve`` (see the module docstring), and in
    the alternatives :func:`plan_design_modes` adds; returns the names of its uc stage and realization stage and the
    scenarios the plan cannot reproduce."""
    stages = []
    for suffix in STAGE_SUFFIXES:
        stages.append(_free_name(taken, solve + suffix))
        taken.add(stages[-1])
    values = _solve_values(db, solve)
    realized = _single_solve_realized_window(values)
    design_plan, stage_plan = plan_design_modes(
        {pv["alternative_name"]: pv["parsed_value"] for pv in values
         if pv["parameter_definition_name"] == "dispatch_realization_method"},
        {pv["alternative_name"]: pv["parsed_value"] for pv in values if pv["parameter_definition_name"] == "solve_mode"},
        alternatives, scenarios)
    for stage in stages:
        db.add_entity(entity_class_name="solve", name=stage)
        for pv in values:
            name = pv["parameter_definition_name"]
            if name in NOT_COPIED:
                continue
            parsed = pv["parsed_value"]
            if name == "dispatch_realization_method" and parsed == SEPARATE_DISPATCH:
                parsed = WITHIN_SOLVE
            # A choice by its text (a value on a list may be a reference to the list's member).
            val, typ = to_database(parsed) if isinstance(parsed, str) else (pv["value"], pv["type"])
            if name == "period_timeset" and stage == stages[1] and realized is not None:
                # The realization of a single solve dispatched its first to its last realized period only.
                kept = [(k, v) for k, v in zip(parsed.indexes, parsed.values) if str(k) in realized]
                val, typ = to_database(Map([k for k, _ in kept], [v for _, v in kept], index_name=parsed.index_name))
            db.add_parameter_value(entity_class_name="solve", entity_byname=(stage,), parameter_definition_name=name,
                                   alternative_name=pv["alternative_name"], value=val, type=typ)
    for pv in values:
        # The design solve's method is its stages' now.
        if pv["parameter_definition_name"] == "dispatch_realization_method" and \
                pv["parsed_value"] in (SEPARATE_DISPATCH, WITHIN_SOLVE) and pv["alternative_name"] in alternatives:
            db.remove_item("parameter_value", pv["id"])
    for alternative, mode in stage_plan.writes.items():
        # Without solve_mode the solve was a single solve; a stage without one rolls.
        for stage in stages:
            _set_value(db, stage, "solve_mode", alternative, mode)
    for alternative in sorted(set(alternatives) | set(design_plan.writes)):
        _set_value(db, solve, "solve_mode", alternative, "market_design")
        _set_value(db, solve, "market_stages", alternative, Array(list(stages)))
        _set_value(db, stages[0], "fixes", alternative, Map(["online"], [group], index_name="decision_type"))
    return stages[0], stages[1], sorted(set(design_plan.unmet) | set(stage_plan.unmet))


def _solve_values_of(db, parameter: str) -> list:
    """The values of the ``solve`` parameter *parameter* (none when the database lacks it)."""
    if _pdef_or_none(db, "solve", parameter) is None:
        return []
    return list(db.find_parameter_values(entity_class_name="solve", parameter_definition_name=parameter))


def _names_in(value) -> list[str]:
    """The solve names of a ``contains_solves`` / ``model.solves`` value (an array or one name)."""
    if isinstance(value, Array):
        return [str(v) for v in value.values]
    return [str(value)] if isinstance(value, str) else []


def _has_yes(value, depth: int = 1) -> bool:
    if not isinstance(value, Map):
        return False
    if depth == 3:
        return any(str(i).strip().lower() == "yes" for i in value.indexes)
    return any(_has_yes(v, depth + 1) for v in value.values)


def _reaches_realized(branches, timeset, realized) -> bool:
    """Whether a ``realized: yes`` row of the ``stochastic_branches`` map *branches* (period, branch, analysis_time,
    realized → weight) opens a fan that reaches a realized period: a period of *realized* at or after the row's period
    in the ``period_timeset`` *timeset* order (``_realization.designation_reaches_committed_window``, which added the
    realization solve)."""
    if not isinstance(branches, Map):
        return False
    order = [str(k) for k in timeset.indexes] if isinstance(timeset, Map) else []
    real = {str(v) for v in (realized.values if isinstance(realized, Array) else [realized] if realized else [])}
    for period, branch in zip(branches.indexes, branches.values):
        if not _has_yes(branch):
            continue
        period = str(period)
        if period in real or (period in order and real & set(order[order.index(period):])):
            return True
    return False


def _designated(db) -> set[str]:
    """The solves whose ``realized: yes`` designation reaches a realized period in some alternative
    (:func:`_reaches_realized`; each value with the solve's ``period_timeset`` and ``realized_periods`` of any
    alternative)."""
    def by_solve(parameter: str) -> dict[str, list]:
        out: dict[str, list] = {}
        for pv in _solve_values_of(db, parameter):
            out.setdefault(pv["entity_byname"][0], []).append(pv["parsed_value"])
        return out

    timesets, realized = by_solve("period_timeset"), by_solve("realized_periods")
    return {s for s, values in by_solve("stochastic_branches").items()
            if any(_reaches_realized(b, t, r) for b in values for t in timesets.get(s, [None])
                   for r in realized.get(s, []))}


def _declared_realizations(db, stochastic: set[str], modes: dict[str, set]) -> set[str]:
    """The stochastic solves followed in some ``model.solves`` by a solve without ``stochastic_branches`` and with
    their ``solve_mode`` values: the engine takes such a follower as their realization solve when it matches them
    (``_realization.configured_realization_solve``)."""
    out = set()
    if _pdef_or_none(db, "model", "solves") is None:
        return out
    for pv in db.find_parameter_values(entity_class_name="model", parameter_definition_name="solves"):
        order = _names_in(pv["parsed_value"])
        out |= {s for s, follower in zip(order, order[1:])
                if s in stochastic and follower not in stochastic and modes.get(s, set()) == modes.get(follower, set())}
    return out


def migrate_separate_dispatch(db) -> None:
    """The ``separate_dispatch`` and ``_fix_in_uc`` part of step 88 (see the module docstring).  Idempotent (a
    database without those values and members is left as it is); no commit."""
    methods = _solve_values_of(db, "dispatch_realization_method")
    by_solve: dict[str, list[str]] = {}
    within: dict[str, list[str]] = {}
    for pv in methods:
        if pv["parsed_value"] == SEPARATE_DISPATCH:
            by_solve.setdefault(pv["entity_byname"][0], []).append(pv["alternative_name"])
        elif pv["parsed_value"] == WITHIN_SOLVE:
            within.setdefault(pv["entity_byname"][0], []).append(pv["alternative_name"])
    fix_in_uc = _fix_in_uc_values(db)
    # An investment solve decides investments and does not roll (the engine's is_investment_solve): on a rolling
    # solve with invest_periods separate_dispatch acted.
    rolling = {pv["entity_byname"][0] for pv in _solve_values_of(db, "solve_mode")
               if pv["parsed_value"] == "rolling_window"}
    invest = {pv["entity_byname"][0] for name in _INVEST for pv in _solve_values_of(db, name)} - rolling
    nesting = _solve_values_of(db, "contains_solves")
    containing = {pv["entity_byname"][0] for pv in nesting}
    contained = {c for pv in nesting for c in _names_in(pv["parsed_value"])}
    branches = _solve_values_of(db, "stochastic_branches")
    stochastic = {pv["entity_byname"][0] for pv in branches}
    # A within_solve solve whose added realization solve kept the units online of the _fix_in_uc units: a single
    # solve, or a rolling one in a model with delayed units (without them it realized in its own rolls).
    delays = _pdef_or_none(db, "unit", "delay") is not None and any(
        True for _ in db.find_parameter_values(entity_class_name="unit", parameter_definition_name="delay"))
    modes: dict[str, set] = {}
    for pv in _solve_values_of(db, "solve_mode"):
        modes.setdefault(pv["entity_byname"][0], set()).add(pv["parsed_value"])
    # A solve with a realization solve declared after it kept it (that one pinned the units), no added one.
    declared = _declared_realizations(db, stochastic, modes)
    pinned = sorted(s for s in within if fix_in_uc and s in _designated(db) and s not in declared
                    and s not in invest | containing | contained and (s not in rolling or delays))
    designs: dict[str, tuple[str, str, str]] = {}
    plain: list[str] = []
    group = (_free_name(_names(db, "group"), GROUP)
             if pinned or set(by_solve) - invest - containing else None)
    if group is not None:
        db.add_entity(entity_class_name="group", name=group)
        _group_memberships(db, group)
    taken = _names(db, "solve")
    scenarios = scenario_alternatives(db)
    for solve in sorted(set(by_solve) | set(pinned)):
        if solve in by_solve and (solve in invest or solve in containing):
            plain.append(solve)
            for pv in methods:
                if pv["entity_byname"][0] == solve and pv["parsed_value"] == SEPARATE_DISPATCH:
                    val, typ = to_database(WITHIN_SOLVE)
                    db.update_parameter_value(id=pv["id"], value=val, type=typ)
            continue
        alternatives = by_solve.get(solve, []) + (within[solve] if solve in pinned else [])
        designs[solve] = _make_design(db, solve, sorted(alternatives), taken, group, scenarios)
    mixed = sorted(s for s in designs if any(
        pv["entity_byname"][0] == s and pv["parsed_value"] not in
        (SEPARATE_DISPATCH, WITHIN_SOLVE if s in pinned else SEPARATE_DISPATCH, None) for pv in methods))
    for solve, (uc, dispatch, unmet) in designs.items():
        if solve not in pinned:
            why, same = "had dispatch_realization_method separate_dispatch", "Results are the same."
        else:
            why = ("had dispatch_realization_method within_solve" + (" or separate_dispatch" if solve in by_solve
                                                                       else "")
                   + " and a realization solve that kept the units online of the _fix_in_uc units")
            same = ("The realization keeps their units online as before; the stochastic stage ties only those "
                    "across the forecasts (not storage, other units online or reserves)"
                    + (", and a rolling realization now looks ahead with the forecasts." if solve in rolling else "."))
        if unmet:
            same = (f"In {scenarios_text(unmet)} it does not run as before: the solve_mode of {solve} or of its stages "
                    "comes there from an alternative that other scenarios read without the market design; set "
                    f"solve_mode market_design on {solve} (and the stages' solve_mode) in an alternative of those "
                    "scenarios yourself.")
        print(f"v88: solve {solve} {why}; it is now a market design (solve_mode market_design) with the stages {uc} "
              f"(stochastic, fixes the units online of group {group}) and {dispatch} (the realization). {same}")
    if plain:
        print("v88: separate_dispatch did nothing on these investment solves or solves that contain solves; they "
              f"now have within_solve (the same model): {', '.join(plain)}")
    if mixed:
        print("v88: these solves have another dispatch_realization_method in some alternative; in a scenario "
              "where that one wins over the alternative of the market design, check solve_mode (the market design "
              f"is in the alternative of separate_dispatch or within_solve): {', '.join(mixed)}")
    # The realizations that stay: of a stochastic investment solve, or declared after a stochastic solve.
    kept = sorted(((stochastic & invest) | declared) - set(designs))
    rewritten = []
    for pv in fix_in_uc:
        rewritten.append(_describe_pv(pv))
        val, typ = to_database(FIX_IN_UC[pv["parsed_value"]])
        db.update_parameter_value(id=pv["id"], value=val, type=typ)
    if rewritten and kept:
        print("v88: the startup_method members linear_fix_in_uc and integer_fix_in_uc are now linear and integer. The "
              f"realization of the stochastic solves {', '.join(kept)} (of an investment solve, or the solve declared "
              "after them in model.solves as their realization) now decides the units online of these units and "
              "connections again with the realized data, as for linear and integer:")
        for line in rewritten:
            print("  " + line)
    for md in db.get_items("metadata"):
        if md["name"] == BEHAVIOUR_CHANGE_MARKER_PREFIX + V83_SEPARATE_DISPATCH_MARKER:
            db.remove_item("metadata", md["id"])
    _remove_members(db, "startup_methods", FIX_IN_UC)
    _remove_members(db, "dispatch_realization_methods", {SEPARATE_DISPATCH: WITHIN_SOLVE})
    installed = read_installed(db)
    for (cls, name), (old, new) in TEXTS.items():
        pdef = _pdef_or_none(db, cls, name)
        if pdef is not None and (pdef["description"] or "") == resolve_description(old, installed):
            db.update_parameter_definition(id=pdef["id"], description=resolve_description(new, installed))


def _remove_members(db, list_name: str, renames: dict[str, str]) -> None:
    """Remove the members *renames* (old -> the member a default naming it becomes) from the value list *list_name*,
    after the values are rewritten: a default naming one is set to its new member, and nothing may refer to a
    removed member at the commit (``v83._v83_check_no_references``: a member added in the same session can reuse a
    removed id).  No commit."""
    if not db.get_item("parameter_value_list", name=list_name):
        return
    before = _list_members(db, [list_name])
    planned = {i for i, (_lst, v, t) in before.items() if from_database(v, t) in renames}
    if not planned:
        return
    pending = _detach_list_defaults(db, list_name, renames)
    removing = {lv["id"]: lv["parsed_value"] for lv in db.get_items("list_value", parameter_value_list_name=list_name)
                if getattr(lv["id"], "db_id", lv["id"]) in planned}
    _v83_check_no_references(db, list_name, removing, version=88)
    for lv_id in removing:
        db.remove_item("list_value", lv_id)
    _attach_list_defaults(db, pending)
    _v83_check_members(db, list_name, before, removed=planned, version=88)
