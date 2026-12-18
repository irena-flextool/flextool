"""Part of data version 89 (FlexTool 4.9.0): ``dispatch_realization_method`` ``separate_dispatch`` becomes a market
design, and the ``startup_methods`` members ``linear_fix_in_uc`` / ``integer_fix_in_uc`` their plain counterparts
(``specs/market_simulation/m5/spec.md``).

A solve with ``separate_dispatch`` (in alternative *A*) was a stochastic solve (1) that tied across its forecasts the
units online of the ``_fix_in_uc`` units, followed by an engine-added realization solve that kept them.  It becomes
the design solve of a two-stage market design: in *A* its ``solve_mode`` is ``market_design`` and its
``market_stages`` the two new stage solves ``<solve>_uc`` and ``<solve>_dispatch`` (``_2``, ``_3``, … when the name
is taken).  Each stage gets a copy of every value of the solve in every alternative (the same precedence in every
scenario), its ``dispatch_realization_method`` ``within_solve`` where the solve had ``separate_dispatch``; the uc stage
fixes ``online`` of the new group ``fix_in_uc`` in *A*.  The group holds every unit and connection with a
``_fix_in_uc`` startup method in some alternative; its membership follows that value through entity alternatives
(active where the value was a ``_fix_in_uc`` member, inactive where it was another one), so a scenario has the
entity in the group exactly when it was a ``_fix_in_uc`` unit there.  ``separate_dispatch`` was ignored on an
investment solve that does not roll (W-0640) and refused on a solve that contains solves: there it becomes
``within_solve``.  A solve without ``solve_mode`` (a single solve) gets stages with ``solve_mode`` ``single_solve``;
``rolling_duration`` stays on the design solve (it ends the design's clock).  Every
``_fix_in_uc`` value and default becomes ``linear`` / ``integer``, and the members ``separate_dispatch``,
``linear_fix_in_uc`` and ``integer_fix_in_uc`` leave their lists.  A database with a ``separate_dispatch`` value gets
the extensions *complex solves* and *stochastics* when it lacks them.  The v83 behaviour-change marker of the
``separate_dispatch`` solves (the 4.7.0 notice W-0636 about their solve (1)) goes with the method.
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
)
from flextool.update_flextool.db_migration.v83 import (
    V83_SEPARATE_DISPATCH_MARKER,
    _v83_check_members,
    _v83_check_no_references,
)
from flextool.update_flextool.extensions import install_into, read_installed, resolve_description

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
#: The extensions a market design of a migrated solve needs.
EXTENSIONS = ("complex_solves", "stochastics")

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
#: ``{(class, name): (shipped 4.8.0 text, 4.9.0 text)}``, each possibly with extension variants.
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


def install_for_separate_dispatch(db) -> None:
    """Install *complex solves* and *stochastics* in a database that has a ``separate_dispatch`` value but lacks them
    (the market design it becomes needs them), printing what was added.  Runs before the step's definitions so that
    they reach the new extensions.  No commit."""
    if _pdef_or_none(db, "solve", "dispatch_realization_method") is None:
        return
    if not any(pv["parsed_value"] == SEPARATE_DISPATCH for pv in db.find_parameter_values(
            entity_class_name="solve", parameter_definition_name="dispatch_realization_method")):
        return
    if set(EXTENSIONS) <= read_installed(db):
        return
    added = install_into(db, EXTENSIONS)
    if added:
        print(f"v89: added the extension(s) {', '.join(sorted(added))}: a separate_dispatch solve becomes a market "
              "design, which needs them.")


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


def _make_design(db, solve: str, alternatives: list[str], taken: set[str], group: str) -> tuple[str, str]:
    """Make *solve* the design solve of a two-stage market design in *alternatives* (see the module docstring);
    returns the names of its uc stage and realization stage."""
    stages = []
    for suffix in STAGE_SUFFIXES:
        stages.append(_free_name(taken, solve + suffix))
        taken.add(stages[-1])
    values = _solve_values(db, solve)
    realized = _single_solve_realized_window(values)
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
        if pv["parameter_definition_name"] == "dispatch_realization_method" and \
                pv["parsed_value"] == SEPARATE_DISPATCH:
            db.remove_item("parameter_value", pv["id"])
    if not any(pv["parameter_definition_name"] == "solve_mode" for pv in values):
        # A solve without solve_mode was a single solve; a stage without one rolls.
        for stage in stages:
            for alternative in alternatives:
                _set_value(db, stage, "solve_mode", alternative, "single_solve")
    for alternative in alternatives:
        _set_value(db, solve, "solve_mode", alternative, "market_design")
        _set_value(db, solve, "market_stages", alternative, Array(list(stages)))
        _set_value(db, stages[0], "fixes", alternative, Map(["online"], [group], index_name="decision_type"))
    return stages[0], stages[1]


def migrate_separate_dispatch(db) -> None:
    """The ``separate_dispatch`` and ``_fix_in_uc`` part of step 89 (see the module docstring).  Idempotent (a
    database without those values and members is left as it is); no commit."""
    methods = ([] if _pdef_or_none(db, "solve", "dispatch_realization_method") is None else
               list(db.find_parameter_values(entity_class_name="solve",
                                             parameter_definition_name="dispatch_realization_method")))
    by_solve: dict[str, list[str]] = {}
    for pv in methods:
        if pv["parsed_value"] == SEPARATE_DISPATCH:
            by_solve.setdefault(pv["entity_byname"][0], []).append(pv["alternative_name"])
    designs: dict[str, tuple[str, str]] = {}
    plain: list[str] = []
    if by_solve:
        # An investment solve decides investments and does not roll (the engine's is_investment_solve): on a
        # rolling solve with invest_periods separate_dispatch acted.
        rolling = {pv["entity_byname"][0] for pv in db.find_parameter_values(
            entity_class_name="solve", parameter_definition_name="solve_mode")
            if pv["parsed_value"] == "rolling_window"}
        invest = {pv["entity_byname"][0] for name in _INVEST if _pdef_or_none(db, "solve", name) is not None
                  for pv in db.find_parameter_values(entity_class_name="solve", parameter_definition_name=name)
                  } - rolling
        containing = ({pv["entity_byname"][0] for pv in db.find_parameter_values(
            entity_class_name="solve", parameter_definition_name="contains_solves")}
            if _pdef_or_none(db, "solve", "contains_solves") is not None else set())
        group = _free_name(_names(db, "group"), GROUP) if set(by_solve) - invest - containing else None
        if group is not None:
            db.add_entity(entity_class_name="group", name=group)
            _group_memberships(db, group)
        taken = _names(db, "solve")
        for solve in sorted(by_solve):
            if solve in invest or solve in containing:
                plain.append(solve)
                for pv in methods:
                    if pv["entity_byname"][0] == solve and pv["parsed_value"] == SEPARATE_DISPATCH:
                        val, typ = to_database(WITHIN_SOLVE)
                        db.update_parameter_value(id=pv["id"], value=val, type=typ)
                continue
            designs[solve] = _make_design(db, solve, sorted(by_solve[solve]), taken, group)
        mixed = sorted(s for s in designs if any(pv["entity_byname"][0] == s and pv["parsed_value"] not in
                                                 (SEPARATE_DISPATCH, None) for pv in methods))
        for solve, (uc, dispatch) in designs.items():
            print(f"v89: solve {solve} had dispatch_realization_method separate_dispatch; it is now a market design "
                  f"(solve_mode market_design) with the stages {uc} (stochastic, fixes the units online of group "
                  f"{group}) and {dispatch} (the realization). Results are the same.")
        if plain:
            print("v89: separate_dispatch did nothing on these investment solves or solves that contain solves; they "
                  f"now have within_solve (the same model): {', '.join(plain)}")
        if mixed:
            print("v89: these solves have another dispatch_realization_method in some alternative; in a scenario "
                  "where that one wins over the separate_dispatch alternative, check solve_mode (the market design "
                  f"is in the separate_dispatch alternative): {', '.join(mixed)}")
    stochastic = by_solve or (_pdef_or_none(db, "solve", "stochastic_branches") is not None and any(
        True for _ in db.find_parameter_values(entity_class_name="solve", parameter_definition_name="stochastic_branches")))
    rewritten = []
    for pv in _fix_in_uc_values(db):
        rewritten.append(_describe_pv(pv))
        val, typ = to_database(FIX_IN_UC[pv["parsed_value"]])
        db.update_parameter_value(id=pv["id"], value=val, type=typ)
    if rewritten and stochastic:
        # Without stochastic_branches no solve has a realization solve: plain linear / integer is the same model.
        print("v89: the startup_method members linear_fix_in_uc and integer_fix_in_uc are now linear and integer. A "
              "separate_dispatch solve keeps the units online of these units and connections through its market "
              "design (group fix_in_uc); any other realization solve now decides their units online again with the "
              "realized data, as for linear and integer:")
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
    _v83_check_no_references(db, list_name, removing, version=89)
    for lv_id in removing:
        db.remove_item("list_value", lv_id)
    _attach_list_defaults(db, pending)
    _v83_check_members(db, list_name, before, removed=planned, version=89)
