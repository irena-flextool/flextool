"""Data version 86 (FlexTool 4.8.0): ``lifetime_method`` defaults to ``reinvest_choice`` and a per-period existing is a
schedule (written where the old default applied, markers ``lifetime_method_written`` and ``existing_schedule``);
``storage_nested_fix_method`` is ``storage_nested_method`` (with ``follow_quantity`` and
``storage_nested_shortfall_penalty``) and ``fix_storage_periods`` is ``plans_to_lower_solve_periods`` (marker
``nested_storage_start_at_plan_start``: nested storages restart from the upper plan); the group
parameter ``co2_max_nested_method``.  The step :func:`_migrate_v86_schema_batch` is run by ``db_migration``."""
from __future__ import annotations

import json
from dataclasses import dataclass

from spinedb_api import Map, from_database, to_database

from flextool.update_flextool.db_migration.common import (
    _append_list_members,
    _apply_text_edits,
    _commit_step,
    FlexToolMigrationError,
    _ensure_parameter_group,
    _pdef_or_none,
    _rename_or_drop_parameter_definition,
)
from flextool.update_flextool.db_migration.v77 import (
    _V77_NO_SCENARIO,
    _merge_marker_lists,
    _scenario_alternatives,
    _v77_set_marker,
)
from flextool.update_flextool.db_migration.v83 import _v83_write_values


# --- EX-1: lifetime_method default and the existing schedule ----------------------------------------------------

#: The classes whose ``lifetime_method`` default changes.
V86_LIFETIME_CLASSES: tuple[str, ...] = ("unit", "connection", "storage")
V86_OLD_LIFETIME_DEFAULT = "reinvest_automatic"
V86_LIFETIME_DEFAULT = "reinvest_choice"
#: The behaviour-change markers of the step (W-0642, results unchanged; W-0644, results change).
V86_LIFETIME_MARKER = "lifetime_method_written"
V86_SCHEDULE_MARKER = "existing_schedule"
#: ``{class: its existing parameter}``: a period map of it is a schedule.
V86_EXISTING: dict[str, str] = {"unit": "existing", "connection": "existing", "storage": "number_of_existing_storages"}
#: The parameters that, beside a period map of the existing, put an entity in the ``existing_schedule`` marker (any
#: non-null value; ``net_salvage_value`` only when not zero).
V86_SCHEDULE_PARTNERS: tuple[str, ...] = ("lifetime_technical", "age_at_model_start", "build_year", "net_salvage_value")


@dataclass(frozen=True)
class LifetimePlan:
    """Where v86 writes ``lifetime_method``.  ``writes``: ``(entity, alternative)``; ``undecided``: ``(entity,
    alternative, scenarios, winners)``: a scenario of *scenarios* takes the entity's method from an alternative of
    *winners*, ranked below *alternative*, which a write would override."""
    writes: tuple = ()
    undecided: tuple = ()


def plan_lifetime_method(lifetimes, methods, scenarios, nulls=frozenset()) -> LifetimePlan:
    """Where to write the old default ``lifetime_method`` of one class so that results stay unchanged (D12).  Pure.

    *lifetimes*: ``{(entity, alternative)}`` holding a non-null ``lifetime_technical``; *methods*: ``{(entity,
    alternative)}`` holding a non-null ``lifetime_method``; *nulls*: those holding a null one (it reads the default);
    *scenarios*: ``{scenario: [alternative, ...]}`` lowest rank first.

    A null method row of an entity with a ``lifetime_technical`` gets the old default (it read it: the same
    results in every scenario).  Then each ``(entity, A)`` of *lifetimes* without a method in A gets a write, unless
    in a scenario holding A the method that wins (the highest-ranked alternative with a method row) is the user's
    and ranked below A: a write in A would override it there.  A method ranked above A wins whatever A holds.  An
    entity without a ``lifetime_technical`` gets nothing: without one the capacity never ends, whatever the method
    (``engine/input/_lifetime_roles.resolve_lifetime_method``)."""
    lived = {e for e, _a in lifetimes}
    null_writes = sorted(key for key in nulls if key[0] in lived and key not in methods)
    held = set(methods) | set(null_writes)
    writes, undecided = list(null_writes), []
    for entity, alternative in sorted(lifetimes):
        if (entity, alternative) in held:
            continue
        conflicts = {}
        for s, alts in sorted(scenarios.items()):
            if alternative not in alts:
                continue
            winner = next((b for b in reversed(alts) if (entity, b) in held), None)
            if (winner is not None and (entity, winner) in methods
                    and alts.index(winner) < alts.index(alternative)):
                conflicts[s] = winner
        if conflicts:
            undecided.append((entity, alternative, tuple(conflicts), tuple(dict.fromkeys(conflicts.values()))))
        else:
            writes.append((entity, alternative))
    return LifetimePlan(writes=tuple(sorted(writes)), undecided=tuple(undecided))


def _keys(db, cls: str, name: str) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """``(non-null, null)`` ``(entity, alternative)`` keys of the values of *cls*.*name*."""
    full, null = set(), set()
    for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name):
        (null if pv["parsed_value"] is None else full).add((pv["entity_byname"][0], pv["alternative_name"]))
    return full, null


def _scenarios_text(scenarios) -> str:
    """``scenario S takes`` / ``scenarios S1, S2 take`` / ``the database (it has no scenarios) takes``."""
    if tuple(scenarios) == (_V77_NO_SCENARIO,):
        return "the database (it has no scenarios) takes"
    return f"scenario {scenarios[0]} takes" if len(scenarios) == 1 else f"scenarios {', '.join(scenarios)} take"


def _v86_lifetime_method_written(db) -> None:
    """Write the old default ``lifetime_method`` where an entity with a ``lifetime_technical`` relied on it
    (:func:`plan_lifetime_method`, per class of :data:`V86_LIFETIME_CLASSES`), then make ``reinvest_choice`` the
    default.  A class whose default is already ``reinvest_choice`` is skipped (also a rerun of the step).  The writes
    and the undecided pairs go into the marker ``lifetime_method_written`` (``{"since": 86, "writes": [[class,
    entity, alternative], ...], "undecided": [[class, entity, alternative, [scenario, ...]], ...]}``; writes merged,
    undecided replaced).  Idempotent; no commit."""
    scenarios = None
    written: list[tuple[str, str, str, str]] = []
    undecided: list[list] = []
    processed = False
    for cls in V86_LIFETIME_CLASSES:
        pdef = _pdef_or_none(db, cls, "lifetime_method")
        if pdef is None:
            continue
        old = (from_database(pdef["default_value"], pdef["default_type"]) if pdef["default_type"] != "list_value_ref"
               else pdef["parsed_value"]) if pdef["default_value"] is not None else None
        old = old if old is not None else V86_OLD_LIFETIME_DEFAULT
        if old == V86_LIFETIME_DEFAULT:
            continue
        processed = True
        if scenarios is None:
            scenarios = _scenario_alternatives(db)
        lifetimes = (_keys(db, cls, "lifetime_technical")[0]
                     if _pdef_or_none(db, cls, "lifetime_technical") is not None else set())
        methods, nulls = _keys(db, cls, "lifetime_method")
        plan = plan_lifetime_method(lifetimes, methods, scenarios, nulls)
        _v83_write_values(db, cls, "lifetime_method", [(e, a, old) for e, a in plan.writes])
        written.extend((cls, e, a, old) for e, a in plan.writes)
        for entity, alternative, in_scenarios, winners in plan.undecided:
            print(f"v86: lifetime_method not written for {cls} {entity} [{alternative}]: "
                  f"{_scenarios_text(in_scenarios)} its lifetime_method from {', '.join(winners)}, which {alternative} "
                  f"would override. Set lifetime_method in {alternative} yourself ({old} keeps the results).")
            undecided.append([cls, entity, alternative, list(in_scenarios)])
        val, typ = to_database(V86_LIFETIME_DEFAULT)
        db.update_parameter_definition(id=pdef["id"], default_value=val, default_type=typ)
    if written:
        print("v86: lifetime_method written where the old default applied (results unchanged):")
        for cls, entity, alternative, method in written:
            print(f"  {cls} {entity} [{alternative}]{'' if method == V86_OLD_LIFETIME_DEFAULT else ': ' + method}")
    if processed:
        _merge_marker_lists(db, V86_LIFETIME_MARKER, 86, "writes", [[c, e, a] for c, e, a, _m in written], undecided)


def _is_nonzero(value) -> bool:
    """A value other than 0 (any leaf of a map; a value that is not a number counts as not zero)."""
    leaves = getattr(value, "values", None)
    if leaves is not None:
        return any(_is_nonzero(v) for v in leaves)
    try:
        return float(value) != 0.0
    except (TypeError, ValueError):
        return True


def schedule_entities(db) -> list[str]:
    """The units, connections and storages with a period map of their existing (:data:`V86_EXISTING`) in some
    alternative and, in some alternative, a ``lifetime_technical``, an ``age_at_model_start``, a ``build_year`` or a
    non-zero ``net_salvage_value`` (alternatives are not combined per scenario: broader than the change)."""
    names: set[str] = set()
    for cls, existing in V86_EXISTING.items():
        if _pdef_or_none(db, cls, existing) is None:
            continue
        mapped = {pv["entity_byname"][0] for pv in db.find_parameter_values(
            entity_class_name=cls, parameter_definition_name=existing) if isinstance(pv["parsed_value"], Map)}
        if not mapped:
            continue
        partnered: set[str] = set()
        for name in V86_SCHEDULE_PARTNERS:
            if _pdef_or_none(db, cls, name) is None:
                continue
            partnered |= {pv["entity_byname"][0] for pv in db.find_parameter_values(
                entity_class_name=cls, parameter_definition_name=name)
                if pv["parsed_value"] is not None
                and (name != "net_salvage_value" or _is_nonzero(pv["parsed_value"]))}
        names |= mapped & partnered
    return sorted(names)


def _v86_schedule_marker(db) -> None:
    """The marker ``existing_schedule`` (``{"since": 86, "entities": [...]}``, :func:`schedule_entities`) when it
    names any.  No value is rewritten; idempotent."""
    entities = schedule_entities(db)
    if entities:
        _v77_set_marker(db, V86_SCHEDULE_MARKER, json.dumps({"since": 86, "entities": entities}))


def _v86_lifetime_text_edits() -> dict[tuple[str, str], tuple[tuple[str, str], ...]]:
    """``{(class, name): ((old part, new part), ...)}``: the descriptions of the existing capacity and of its
    lifetime, age and salvage (``existing`` of unit and connection, ``number_of_existing_storages`` of storage)."""
    out: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {}
    for cls, ex in (("unit", "existing"), ("connection", "existing"), ("storage", "number_of_existing_storages")):
        constant, per_period = f"a constant {ex}", f"a per-period {ex}"
        out[(cls, "age_at_model_start")] = (
            ("and is then replaced.", f"and is then replaced. Only for {constant}: with {per_period} the age is not "
                                      "used (a warning)."),)
        out[(cls, "build_year")] = (
            ("Not with age_at_model_start.", f"Not with age_at_model_start. Only for {constant}: with {per_period} it "
                                             "is not used (a warning)."),)
        out[(cls, "lifetime_method")] = (
            ("reinvest_automatic (default):", "reinvest_automatic:"),
            ("(existing capacity too,", f"({constant} too,"),
            ("reinvest_choice:", "reinvest_choice (default):"),
            ("for each year it is in service.", "for each year it is in service. Without lifetime_technical the "
                                                "capacity never reaches an end of life, whatever the method. "
                                                f"{per_period[0].upper()}{per_period[1:]} is a schedule that no "
                                                "method ends or replaces: the method applies to the rest."))
        out[(cls, "lifetime_technical")] = (
            ("for existing capacity it counts from the model start minus age_at_model_start (or model.start_year - "
             "build_year).",
             f"for {constant} it counts from the model start minus age_at_model_start (or model.start_year - "
             f"build_year). {per_period[0].upper()}{per_period[1:]} is a schedule that it never ends."),
            ("and has no payback_time, and when lifetime_method is reinvest_choice or no_reinvestment (also for "
             "existing capacity without investment).",
             "and has no payback_time. Without it the capacity never reaches an end of life, whatever "
             "lifetime_method."))
        out[(cls, "net_salvage_value")] = (
            ("(the investment in existing capacity is sunk).",
             f"(the investment in existing capacity is sunk); {per_period} is a schedule without a salvage value."),)
    schedule = ("lifetime and age never end it, it is never replaced and has no salvage value, and it must give every "
                "period of each solve.")
    for cls in ("unit", "connection"):
        out[(cls, "existing")] = (
            ("Constant or period.", "Constant or period. A constant is the existing capacity at the model start: it "
                                    "ends at the end of its life (lifetime_technical minus its age, from "
                                    "age_at_model_start or build_year, rounded by end_of_life_method; with "
                                    "lifetime_method reinvest_automatic it is then replaced). A period map is the "
                                    f"existing capacity of each period, a schedule: {schedule}"),)
    out[("storage", "number_of_existing_storages")] = (
        ("Constant or period.", "Constant or period. A constant is the count at the model start: the storage capacity "
                                "ends at the end of its life (lifetime_technical minus its age, from "
                                "age_at_model_start or build_year, rounded by end_of_life_method; with lifetime_method "
                                "reinvest_automatic it is then replaced). A period map is the count of each period, a "
                                f"schedule: {schedule} A built-in storage's flow capacity follows the same count."),)
    return out


def _v86_lifetime_method_and_schedule(db) -> None:
    """EX-1 (D10, D12): the ``lifetime_method`` writes and default (:func:`_v86_lifetime_method_written`), the
    ``existing_schedule`` marker and the descriptions (:func:`_v86_lifetime_text_edits`).  Idempotent; no commit."""
    _v86_lifetime_method_written(db)
    _v86_schedule_marker(db)
    _apply_text_edits(db, _v86_lifetime_text_edits())


# --- SL-1: the storage plan renames, follow_quantity and its penalty ---------------------------------------------

V86_OLD_NESTED_LIST = "storage_nested_fix_method"
V86_NESTED_LIST = "storage_nested_method"
#: The members of ``storage_nested_method`` (the first four keep their names and order; v86 appends the last).
V86_NESTED_MEMBERS: tuple[str, ...] = ("fix_nothing", "fix_quantity", "fix_price", "fix_usage", "follow_quantity")
#: ``(class, old name, new name)`` of the definitions v86 renames (also in ``common._DEFINITION_RENAMES``).
V86_RENAMES: tuple[tuple[str, str, str], ...] = (
    ("storage", "storage_nested_fix_method", "storage_nested_method"),
    ("solve", "fix_storage_periods", "plans_to_lower_solve_periods"),
)
_SHORTFALL_TEXT = (
    "[CUR/MWh] Cost of each MWh below the planned level at the end of a lower solve.\n"
    "- **Works only** with `storage_nested_method` `follow_quantity`.\n"
    "- **No value** means half the `penalty_up` of the storage's node.\n"
    "- Constant or period.")
_PLANS_TEXT = ("[name] Periods for which this solve hands its plans to the solves it contains: the planned storage levels of "
               "the storages with a storage_nested_method, and the planned CO2 of the groups with co2_max_nested_method "
               "cap_from_upper_level.\n"
               "\n"
               "In a stochastic solve its steps in these periods are shared by all forecasts. Array, or a 2-D map that "
               "splits the solve like realized_periods.")
_V86_STORAGE_TEXT_EDITS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("storage", "storage_nested_method"): (
        ("makes this storage a long-term storage whose planned level the upper-level solve hands to the lower-level "
         "solves it contains (at the steps of its fix_storage_periods).",
         "how this storage follows the plan that the upper-level solve hands to the lower-level solves it contains "
         "(for the periods of its plans_to_lower_solve_periods). fix_nothing (default): not at all."),
        ("(interpolated inside an upper step).",
         "(interpolated inside an upper step). follow_quantity: at least the planned level; each MWh below it at a "
         "horizon end costs storage_nested_shortfall_penalty, and the level is never below the plan at the end of "
         "the model (and at each period end for storages bound over periods)."),
        ("where neither a realised level nor fix_start applies.",
         "where neither a realised level nor fix_start applies. From a solve with representative periods, "
         "fix_quantity and follow_quantity follow the plan of a storage with a *_blended_weights "
         "storage_binding_method."),
        ("where neither a realised level nor fix_start applies.",
         "where neither a realised level nor fix_start applies, and also over a realised level where the upper "
         "solve's plan restarts (fix_quantity, follow_quantity, fix_usage): at the start of a period for "
         "bind_within_period, at the start of the upper solve for bind_within_solve in a rolling solve.")),
    ("solve", "plans_to_lower_solve_periods"): (
        ("[name] Array of periods where the storage_values are fixed when the node has "
         "storage_include_solve_fix_method is set", _PLANS_TEXT),),
}


def _v86_nested_list(db) -> None:
    """The value list ``storage_nested_fix_method`` is ``storage_nested_method``, renamed in place by id (its
    members, the definition's reference, its list default and every value stay valid), then given
    ``follow_quantity``."""
    old = db.get_item("parameter_value_list", name=V86_OLD_NESTED_LIST)
    if old:
        _item, error = db.update_item("parameter_value_list", id=old["id"], name=V86_NESTED_LIST)
        if error:
            raise FlexToolMigrationError(
                f"The version 86 upgrade renames the value list {V86_OLD_NESTED_LIST} to {V86_NESTED_LIST}, but the "
                f"database cannot take the new name ({error}). Rename or remove your own value list "
                f"{V86_NESTED_LIST} and upgrade again. The file was restored from the backup.")
    if db.get_item("parameter_value_list", name=V86_NESTED_LIST):
        _append_list_members(db, V86_NESTED_LIST, V86_NESTED_MEMBERS)


def _v86_shortfall_definition(db) -> None:
    """The definition ``storage.storage_nested_shortfall_penalty`` where the database has the class and lacks it."""
    if (db.get_item("entity_class", name="storage")
            and _pdef_or_none(db, "storage", "storage_nested_shortfall_penalty") is None):
        _ensure_parameter_group(db, "storage", "a598c7", 30)
        db.add_parameter_definition(entity_class_name="storage", name="storage_nested_shortfall_penalty",
                                    parameter_type_list=("float", "1d_map"), parameter_group_name="storage",
                                    description=_SHORTFALL_TEXT)


#: The behaviour-change marker of nested storages that now restart from the upper solve's plan (W-0652, NS-1).
V86_PLAN_START_MARKER = "nested_storage_start_at_plan_start"


#: The ``storage_nested_method`` members that fix the lower solve by the upper's level (a restart can move them).
V86_RESTART_METHODS = frozenset(("fix_quantity", "fix_usage", "follow_quantity"))
#: The ``storage_binding_method`` members whose storage restarts in a rolling lower solve: at a period start
#: (bind_within_period; bind_within_timeblock is used as it there) or at the upper solve's first step
#: (bind_within_solve); the *_blended_weights forms are the same in a solve without representative periods.
V86_RESTART_BINDINGS = frozenset(("bind_within_period", "bind_within_period_blended_weights", "bind_within_timeblock",
                                  "bind_within_solve", "bind_within_solve_blended_weights"))


def plan_start_storages(nested, binding, contains, modes, handed, scenarios,
                        binding_default: str = "bind_forward_only", mode_default: str = "single_solve") -> list[str]:
    """The storages that can restart from the upper solve's plan in some scenario (NS-1).  Pure.

    *nested* / *binding*: ``{(storage, alternative): value}`` of ``storage_nested_method`` /
    ``storage_binding_method``; *contains*: ``{(solve, alternative): [contained solve, ...]}``; *modes*: ``{(solve,
    alternative): solve_mode}``; *handed*: ``{(solve, alternative)}`` with a non-empty plans_to_lower_solve_periods;
    *scenarios*: ``{scenario: [alternative, ...]}`` lowest rank first.  In a scenario, a storage can restart when the
    winning nested method is in :data:`V86_RESTART_METHODS`, the winning binding method (else the default) in
    :data:`V86_RESTART_BINDINGS`, and a solve that hands plans contains a rolling_window solve: the engine restarts
    only in a rolling lower solve (``_nested_storage._route_nested_start``)."""
    from flextool.update_flextool.db_migration.v77 import _v77_winner

    def win(table, key, alts, default=None):
        where = _v77_winner(alts, table, key)
        return table[(key, where)] if where is not None else default

    storages = sorted({e for e, _a in nested})
    solves = sorted({e for e, _a in contains})
    out: set[str] = set()
    for alts in scenarios.values():
        hands_to_rolling = any(
            _v77_winner(alts, {k: True for k in handed}, u) is not None
            and any(win(modes, low, alts, mode_default) == "rolling_window" for low in win(contains, u, alts, ()))
            for u in solves)
        if not hands_to_rolling:
            continue
        out |= {st for st in storages if win(nested, st, alts) in V86_RESTART_METHODS
                and win(binding, st, alts, binding_default) in V86_RESTART_BINDINGS}
    return sorted(out)


def _v86_plan_start_marker(db) -> None:
    """The marker ``nested_storage_start_at_plan_start`` (``{"since": 86, "storages": [...]}``): the storages that can
    restart from the upper solve's plan in some scenario (:func:`plan_start_storages`, read after the rename): they
    now start from the upper solve's plan where it restarts, also over a carried level.  A run names the storages
    whose level jumps.  No value is rewritten; idempotent."""
    if not (db.get_item("entity_class", name="solve") and db.get_item("entity_class", name="storage")):
        return

    def table(cls, name):
        return {(pv["entity_byname"][0], pv["alternative_name"]): pv["parsed_value"]
                for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name)
                if pv["parsed_value"] is not None}

    def default(cls, name, fallback):
        pdef = _pdef_or_none(db, cls, name)
        return pdef["parsed_value"] if pdef is not None and pdef["default_value"] is not None else fallback

    contains = {k: [str(x) for x in getattr(v, "values", [v])] for k, v in table("solve", "contains_solves").items()}
    if not contains:
        return
    handed = {k for k, v in table("solve", "plans_to_lower_solve_periods").items() if len(getattr(v, "values", [v]))}
    storages = plan_start_storages(
        table("storage", V86_NESTED_LIST), table("storage", "storage_binding_method"), contains,
        table("solve", "solve_mode"), handed, _scenario_alternatives(db),
        binding_default=default("storage", "storage_binding_method", "bind_forward_only"),
        mode_default=default("solve", "solve_mode", "single_solve"))
    if storages:
        _v77_set_marker(db, V86_PLAN_START_MARKER, json.dumps({"since": 86, "storages": storages}))


def _v86_storage_plan_renames(db) -> None:
    """SL-1 (D18-D20): ``storage.storage_nested_fix_method`` is ``storage_nested_method`` and
    ``solve.fix_storage_periods`` is ``plans_to_lower_solve_periods`` (values move with the definition), the value
    list renamed with them and given ``follow_quantity``, the new ``storage.storage_nested_shortfall_penalty``, and
    the descriptions.  Results unchanged: no marker.  Idempotent; no commit."""
    for cls, old, new in V86_RENAMES:
        _rename_or_drop_parameter_definition(db, cls, old, new)
    _v86_nested_list(db)
    _v86_shortfall_definition(db)
    _apply_text_edits(db, _V86_STORAGE_TEXT_EDITS)


# --- CO2-H: co2_max_nested_method ------------------------------------------------------------------------------

V86_CO2_LIST = "co2_max_nested_methods"
V86_CO2_MEMBERS: tuple[str, ...] = ("evenly_over_time", "cap_from_upper_level")
V86_CO2_DEFAULT = "evenly_over_time"
_CO2_METHOD_TEXT = (
    "[choice] How a rolling solve splits the group's co2_max_period and co2_max_total over its rolls.\n"
    "\n"
    "- evenly_over_time (default): each roll may use the part of the limit its horizon reaches by hours, minus "
    "what earlier rolls emitted; nothing is taken from an upper solve. This is also what any rolling solve "
    "without a plan uses.\n"
    "- cap_from_upper_level: each roll may use the CO2 that the solve containing it planned up to the roll's "
    "horizon end, plus that solve's unused allowance spread by hours, minus what earlier rolls emitted; for the "
    "periods of that solve's plans_to_lower_solve_periods.\n"
    "\n"
    "A solve with representative periods cannot hand such a plan.")
_V86_CO2_TEXT_EDITS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("group", "co2_max_period"): (
        ("minus what earlier rolls already emitted in that period.",
         "minus what earlier rolls already emitted in that period (co2_max_nested_method)."),),
    ("group", "co2_max_total"): (
        ("pass the remaining budget on.", "pass the remaining budget on (co2_max_nested_method)."),),
}


def _v86_co2_max_nested_method(db) -> None:
    """CO2-H (D16, D18): the value list ``co2_max_nested_methods`` and the definition ``group.co2_max_nested_method``
    (default ``evenly_over_time``, today's rule; no value written), and the descriptions of ``co2_max_period`` and
    ``co2_max_total``.  Results unchanged: no marker.  An existing definition keeps its fields.  Idempotent; no
    commit."""
    if not db.get_item("entity_class", name="group"):
        return
    if not db.get_item("parameter_value_list", name=V86_CO2_LIST):
        db.add_parameter_value_list(name=V86_CO2_LIST)
    _append_list_members(db, V86_CO2_LIST, V86_CO2_MEMBERS)
    if _pdef_or_none(db, "group", "co2_max_nested_method") is None:
        _ensure_parameter_group(db, "emission", "8cbb8a", 45)
        val, typ = to_database(V86_CO2_DEFAULT)
        db.add_parameter_definition(entity_class_name="group", name="co2_max_nested_method",
                                    parameter_type_list=("str",), parameter_value_list_name=V86_CO2_LIST,
                                    parameter_group_name="emission", default_value=val, default_type=typ,
                                    description=_CO2_METHOD_TEXT)
    _apply_text_edits(db, _V86_CO2_TEXT_EDITS)


def v86_head_additions() -> tuple[set[tuple[str, str]], dict[str, tuple[str, ...]]]:
    """``(definitions, list members)`` the v86 step adds: what a database at 86 must have (on the classes it has)."""
    return ({("storage", "storage_nested_method"), ("solve", "plans_to_lower_solve_periods"),
             ("storage", "storage_nested_shortfall_penalty"), ("group", "co2_max_nested_method")},
            {V86_NESTED_LIST: V86_NESTED_MEMBERS, V86_CO2_LIST: V86_CO2_MEMBERS})


def _v86_definitions(db) -> None:
    """The v86 definitions and list members a database at 86 lacks (``head._refresh_head_schema``): the added
    definitions and lists of SL-1 and CO2-H, and a renamed definition the database lacks as the shipped schema has it
    (:func:`v85._shipped_definition`); an existing definition keeps its fields, no value is written.  Idempotent."""
    from flextool.update_flextool.db_migration.v85 import _shipped_definition

    if db.get_item("parameter_value_list", name=V86_NESTED_LIST):
        _append_list_members(db, V86_NESTED_LIST, V86_NESTED_MEMBERS)
    for cls, _old, new in V86_RENAMES:
        if db.get_item("entity_class", name=cls) and _pdef_or_none(db, cls, new) is None:
            shipped = _shipped_definition(db, cls, new)
            if shipped is not None:
                db.add_parameter_definition(entity_class_name=cls, name=new, **shipped)
    _v86_shortfall_definition(db)
    _v86_co2_max_nested_method(db)


def _migrate_v86_schema_batch(db) -> None:
    """All schema changes of database version 86 (v85 -> v86), in one step committed at the end; each part is
    idempotent: EX-1 (lifetime_method and the existing schedule), SL-1 (the storage plan renames), NS-1 (the
    marker of nested storages that restart from the upper plan), CO2-H (co2_max_nested_method)."""
    _v86_lifetime_method_and_schedule(db)
    _v86_storage_plan_renames(db)
    _v86_plan_start_marker(db)
    _v86_co2_max_nested_method(db)
    _commit_step(db, "v86: lifetime_method defaults to reinvest_choice (reinvest_automatic written where the old "
                     "default applied); storage_nested_method and plans_to_lower_solve_periods renamed; "
                     "co2_max_nested_method")
