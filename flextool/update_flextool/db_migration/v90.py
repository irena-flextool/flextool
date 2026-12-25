"""Data version 90 (the release after FlexTool 4.8.1): the definitions of an upgraded database get the value types and
the parameter group of the shipped schema.

Several steps added a definition without its type list, or widened the shipped schema without widening the definitions
of the databases, so an upgraded database had definitions that a new one has not.  The effect: Spine Toolbox marked a
legal value (a period + time ``penalty_up``) as a wrong type, and the Excel export of FlexTool 4.8.1 and older left a
value out whose type list was empty.  One step, :func:`_migrate_v90_schema_batch`, made of one part per table; a
further change of the same release is a row in a table or a part of its own.  No value is read or rewritten: results
unchanged, no marker.  The step is run by ``db_migration``."""
from __future__ import annotations

from flextool.update_flextool.db_migration.common import _commit_step, _ensure_parameter_group, _pdef_or_none
from flextool.update_flextool.db_migration.v77 import _v77_union_types

_PRE_BUILT = "constraint_cumulative_pre_built_capacity_coeff"
_TO_PERIOD_TIME = ("float", "1d_map", "2d_map")
_TO_STOCHASTIC = ("float", "1d_map", "2d_map", "3d_map")
#: ``{(class, name): value types}``: the shipped type lists that an upgraded database lacks in whole (the first six) or
#: in part.  A union: a type the database already allows stays.
V90_TYPES: dict[tuple[str, str], tuple[str, ...]] = {
    ("group", "use_for_representative_periods"): ("str",),
    ("reserve__upDown__group", "reserve_duration"): ("float",),
    ("timeset", "timeset_weights"): ("1d_map",),
    ("unit", _PRE_BUILT): ("1d_map",),
    ("connection", _PRE_BUILT): ("1d_map",),
    ("storage", "constraint_energy_cumulative_pre_built_capacity_coeff"): ("1d_map",),
    ("connection", "availability"): _TO_PERIOD_TIME,
    ("connection", "other_operational_cost"): _TO_PERIOD_TIME,
    ("group", "co2_price"): _TO_PERIOD_TIME,
    ("storage", "storage_state_reference_value"): _TO_PERIOD_TIME,
    ("node", "penalty_up"): _TO_STOCHASTIC,
    ("node", "penalty_down"): _TO_STOCHASTIC,
    ("unit", "availability"): _TO_STOCHASTIC,
    ("storage", "availability"): _TO_STOCHASTIC,
    ("reserve__upDown__group", "reservation"): _TO_STOCHASTIC,
    ("unit__inputNode", "other_operational_cost"): _TO_STOCHASTIC,
    ("unit__outputNode", "other_operational_cost"): _TO_STOCHASTIC,
}

#: The parameter group these definitions had in an upgraded database.
V90_OLD_GROUP = "solve_advanced"
#: ``{(class, name): its group in the shipped schema}``.
V90_GROUPS: dict[tuple[str, str], str] = {
    ("group", "include_stochastics"): "model",
    ("group", "new_stepduration"): "timeline",
    ("timeset", "timeset_weights"): "timeline",
}
_GROUP_LOOKS: dict[str, tuple[str, int]] = {"model": ("a3a3a3", 80), "timeline": ("c2b870", 90)}


def _v90_types(db) -> None:
    """The type lists of :data:`V90_TYPES`.  A definition the database lacks (of an extension that is not installed, or
    deleted by the user) stays away.  Idempotent; no commit."""
    for (cls, name), types in V90_TYPES.items():
        pdef = _pdef_or_none(db, cls, name)
        if pdef is None:
            continue
        union = _v77_union_types(pdef["parameter_type_list"], types)
        if set(pdef["parameter_type_list"] or ()) != set(union):
            db.update_parameter_definition(id=pdef["id"], parameter_type_list=union)


def _v90_groups(db) -> None:
    """The parameter groups of :data:`V90_GROUPS`, where the definition is in the old one or in none (a group the user
    chose stays).  Idempotent; no commit."""
    for (cls, name), group in V90_GROUPS.items():
        pdef = _pdef_or_none(db, cls, name)
        if pdef is not None and pdef["parameter_group_name"] in (V90_OLD_GROUP, None):
            _ensure_parameter_group(db, group, *_GROUP_LOOKS[group])
            db.update_parameter_definition(id=pdef["id"], parameter_group_name=group)


def _migrate_v90_schema_batch(db) -> None:
    """All schema changes of database version 89 -> 90, committed at the end: the value types (:func:`_v90_types`) and
    the parameter groups (:func:`_v90_groups`) of the shipped schema.  Idempotent."""
    _v90_types(db)
    _v90_groups(db)
    _commit_step(db, "v90: value types and parameter groups of an upgraded database as in the shipped schema")
