"""Data version 88 (FlexTool 4.8.0, after data versions 85, 86 and 87): database extensions and market stages.  One
step, :func:`_migrate_v88_schema_batch`.  First every extension (``extensions.EXTENSIONS``) is marked installed,
written at data version 88: an upgraded database has every extension, as it had every parameter before, so an
existing user sees no change.  From 88 on a step part of an extension runs only when the database's installed list
has it (``common.extension_installed``).  Then the market stages, each part in its extension.  In *complex solves*:
the ``solve_mode`` member ``market_design``, the definitions ``solve.market_stages`` (the stages of a market design),
``decision_offset``, ``lead_time``, ``fixing_duration`` and ``fixes`` (the timing and the fixes of a stage), and the
``solve_mode`` description naming ``market_design`` (where it is the text step 87 writes).  In *reserves*: the value
list ``realization_release_methods`` and the definition ``reserve.realization_release_method`` (whether the
realization of a market design releases the reserve; default ``keep``).  Every database: ``dispatch_realization_method``
``separate_dispatch`` becomes a two-stage market design and the ``startup_methods`` members ``linear_fix_in_uc`` /
``integer_fix_in_uc`` their plain counterparts (:mod:`.v88_separate_dispatch`; the results stay the same).  The step is
run by ``db_migration``."""
from __future__ import annotations

from flextool.update_flextool.extensions import (
    FIRST_VERSION,
    extension_names,
    read_installed,
    resolve_description,
    write_installed,
)
from spinedb_api import to_database

from flextool.update_flextool.db_migration.common import (
    _append_list_members,
    _commit_step,
    _ensure_parameter_group,
    _import_value_lists_checked,
    _pdef_or_none,
    _replace_text_pairs,
    extension_installed,
)
from flextool.update_flextool.db_migration.v88_separate_dispatch import migrate_separate_dispatch

#: The extension of the market-stage items of the step.
V88_EXTENSION = "complex_solves"

_MARKET_STAGES_TEXT = (
    "[name] Market stages of a `market_design` solve, in the order they run at one clock time.\n"
    "- A stage is a `rolling_window` or `single_solve` solve (no `solve_mode`: it rolls), not in `model.solves`.\n"
    "- The **last** stage is the realization: it fixes everything and has no `lead_time`.\n"
    "- Array.")
_DECISION_OFFSET_TEXT = (
    "[hours] First decision time of a market stage, from the first step of its market design.\n"
    "- An offset of 12 is 12:00 only if the timeline **starts at midnight**.\n"
    "- **No value** means 0.\n"
    "- Constant.")
_LEAD_TIME_TEXT = (
    "[hours] Time from a market stage's decision to the start of the delivery it fixes.\n"
    "- **No value** means 0: the delivery starts at the decision.\n"
    "- The **last** stage has none.\n"
    "- Constant.")
_FIXING_DURATION_TEXT = (
    "[hours] How long the fixes of a market stage hold from the delivery start.\n"
    "- **No value** means the stage's `rolling_solve_jump`.\n"
    "- It must be **at least** the `rolling_solve_jump`, so that the fixes leave no gap.\n"
    "- Constant.")
_FIXES_FIRST = "[name] What a market stage fixes for the later stages: a group of entities or **all** per decision type.\n"
_FIXES_LAST = ("- **No value** means every decision type for **all**, and an empty map fixes nothing.\n"
               "- Index: decision type, value: group name or **all**.")
#: The ``fixes`` description: the reserve decision type needs the extension reserves (the core text is the base,
#: in ``extensions.DESCRIPTION_VARIANTS``).
_FIXES_TEXT = {"base": _FIXES_FIRST + "- Decision types: `online` and `flow`.\n" + _FIXES_LAST,
               "variants": {"reserves": _FIXES_FIRST + "- Decision types: `online`, `reserve` and `flow`.\n"
                                        + _FIXES_LAST}}

#: ``(name, description, type list)`` of the step's ``solve`` definitions (parameter group ``solve_advanced``); a
#: description with variants is written as the variant of the database's installed extensions.
V88_DEFINITIONS: tuple[tuple[str, "str | dict", tuple[str, ...]], ...] = (
    ("market_stages", _MARKET_STAGES_TEXT, ("array",)),
    ("decision_offset", _DECISION_OFFSET_TEXT, ("float",)),
    ("lead_time", _LEAD_TIME_TEXT, ("float",)),
    ("fixing_duration", _FIXING_DURATION_TEXT, ("float",)),
    ("fixes", _FIXES_TEXT, ("1d_map",)),
)
_GROUP = ("solve_advanced", "b56f6f", 87)

#: The list member the step adds.
V88_LIST_MEMBERS: dict[str, tuple[str, ...]] = {"solve_mode": ("market_design",)}

_SOLVE_MODE_OLD = (
    "[choice] Whether the solve is one problem or a sequence of rolling windows.\n"
    "- `single_solve` (default): the solve is **one** problem.\n"
    "- `rolling_window`: the solve is a sequence of **rolls**, set by the `rolling_...` parameters.")
#: The ``solve_mode`` description of a database with complex solves (the core text is :data:`_SOLVE_MODE_OLD`, in
#: ``extensions.DESCRIPTION_VARIANTS``).
SOLVE_MODE_TEXT = (
    "[choice] Whether the solve is one problem, a sequence of rolling windows or a market design.\n"
    "- `single_solve` (default): the solve is **one** problem.\n"
    "- `rolling_window`: the solve is a sequence of **rolls**, set by the `rolling_...` parameters.\n"
    "- `market_design`: the solve runs the **market stages** of `market_stages` on one clock.")
V88_TEXTS: dict[tuple[str, str], tuple[str, str]] = {("solve", "solve_mode"): (_SOLVE_MODE_OLD, SOLVE_MODE_TEXT)}

#: The extension of the reserve release items.
V88_RESERVE_EXTENSION = "reserves"
#: The value list of ``reserve.realization_release_method`` and its members, in order.
RELEASE_LIST = ("realization_release_methods", ("keep", "release"))
RELEASE_TEXT = (
    "[choice] Whether the realization of a market design keeps or releases the reserve that earlier stages fixed.\n"
    "- `keep` (default): the realization **holds** the fixed awards and meets the requirement.\n"
    "- `release`: at its realized steps the requirement and the awards go, so the capacity **produces energy**.\n"
    "- Only the last market stage releases, and other solves ignore it.")
_RESERVE_GROUP = ("reserve", "7aaeb0", 40)


def _v88_solve_definitions(db) -> None:
    """The market-stage definitions and list member a database with complex solves lacks (an existing definition keeps its
    fields; no value is written).  Idempotent; no commit."""
    if not extension_installed(db, V88_EXTENSION) or not db.get_item("entity_class", name="solve"):
        return
    for name, text, types in V88_DEFINITIONS:
        if _pdef_or_none(db, "solve", name) is not None:
            continue
        _ensure_parameter_group(db, *_GROUP)
        db.add_parameter_definition(entity_class_name="solve", name=name, parameter_type_list=types,
                                    parameter_group_name=_GROUP[0],
                                    description=resolve_description(text, read_installed(db)))
    for name, members in V88_LIST_MEMBERS.items():
        if db.get_item("parameter_value_list", name=name):
            _append_list_members(db, name, members)


def _v88_reserve_definitions(db) -> None:
    """The value list ``realization_release_methods`` and the definition ``reserve.realization_release_method`` a
    database with reserves lacks (an existing definition keeps its fields; no value is written).  Idempotent; no
    commit."""
    if not extension_installed(db, V88_RESERVE_EXTENSION) or not db.get_item("entity_class", name="reserve"):
        return
    name, members = RELEASE_LIST
    _import_value_lists_checked(db, [[name, member] for member in members])
    if _pdef_or_none(db, "reserve", "realization_release_method") is not None:
        return
    _ensure_parameter_group(db, *_RESERVE_GROUP)
    default_value, default_type = to_database(members[0])
    db.add_parameter_definition(entity_class_name="reserve", name="realization_release_method",
                                parameter_type_list=("str",), default_value=default_value, default_type=default_type,
                                parameter_value_list_name=name, parameter_group_name=_RESERVE_GROUP[0],
                                description=RELEASE_TEXT)


def _v88_definitions(db) -> None:
    """The market-stage definitions and list members a database lacks, each of an extension it has.  Idempotent; no
    commit."""
    _v88_solve_definitions(db)
    _v88_reserve_definitions(db)


def _v88_mark_installed(db) -> None:
    """Every extension of this FlexTool in the installed list, at data version 88 (a name already there keeps its
    entry).  Idempotent; no commit."""
    write_installed(db, extension_names(), version=FIRST_VERSION)


def _v88_market_stages(db) -> None:
    """The market-simulation part of step 88, after the extensions are marked installed; each piece is idempotent and
    runs only with its extension: with complex solves the market-stage definitions and ``solve_mode`` member, then
    the ``solve_mode`` description naming ``market_design`` (by text alone: a description the user edited is kept);
    with reserves the reserve release list and definition.  Last the ``separate_dispatch`` solves become market
    designs (:mod:`.v88_separate_dispatch`).  No commit."""
    _v88_definitions(db)
    if extension_installed(db, V88_EXTENSION):
        _replace_text_pairs(db, V88_TEXTS)
    migrate_separate_dispatch(db)


def _migrate_v88_schema_batch(db) -> None:
    """All schema changes of database version 88 (v87 -> v88), in one step committed at the end: every extension
    marked installed, then the market stages (:func:`_v88_market_stages`, whose parts are gated on the extensions).
    Idempotent."""
    _v88_mark_installed(db)
    _v88_market_stages(db)
    _commit_step(db, "v88: every extension marked installed; market stages (solve_mode market_design, "
                     "solve.market_stages, decision_offset, lead_time, fixing_duration, fixes; "
                     "reserve.realization_release_method); separate_dispatch solves become market designs, "
                     "startup_method _fix_in_uc members their plain ones")
