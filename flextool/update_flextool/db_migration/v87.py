"""Data version 87 (FlexTool 4.9.0): one step, :func:`_migrate_v87_schema_batch`, made of one part per feature.  The
parts so far: the compliance fees of the priced limits on user constraints (``constraint.fee_above`` /
``fee_below``).  The step is run by ``db_migration``."""
from __future__ import annotations

from flextool.update_flextool.db_migration.common import _commit_step, _ensure_parameter_group, _pdef_or_none


# --- PL: priced limits (compliance fees) --------------------------------------------------------------------------

#: The fee value types: a constant, a period or time map, a period + time map or a tier ladder (a map over ``tier``
#: of price and quantity), a period + tier ladder.
_FEE_TYPES: tuple[str, ...] = ("float", "1d_map", "2d_map", "3d_map")

_FEE_SHAPES = (
    "Constant, period, time or period + time (time only on a constraint with a row per time step), or a fee "
    "ladder: a map over 'tier' of price and quantity, optionally under 'period'. A ladder's prices must not "
    "decrease from one tier to the next; each tier's quantity is in the constraint's own unit (per year on a period "
    "row); beyond a finite last tier the side is hard. Not set or inf: no fee. 0: free (on a hard side, with a "
    "warning). A negative fee is an error.")
_FEE_ABOVE_TEXT = (
    "[CUR per unit of the constraint] Compliance fee for the left side of the user constraint going above its "
    "constant: the row may exceed the constant at this price per unit of excess, per hour on a row per time step and "
    "per year on a period row. On a less_than or equal constraint it makes the limit soft; on a greater_than "
    "constraint it prices going above the target. " + _FEE_SHAPES)
_FEE_BELOW_TEXT = (
    "[CUR per unit of the constraint] Compliance fee for the left side of the user constraint staying below its "
    "constant: the row may fall short of the constant at this price per unit of shortfall, per hour on a row per "
    "time step and per year on a period row (e.g. an alternative compliance payment of a renewable portfolio "
    "standard). On a greater_than or equal constraint it makes the limit soft; on a less_than constraint it prices "
    "staying below the target. " + _FEE_SHAPES)

#: ``(class, name, description, parameter group, group colour, group priority)`` of each fee definition.
V87_FEE_DEFINITIONS: tuple[tuple[str, str, str, str, str, int], ...] = (
    ("constraint", "fee_above", _FEE_ABOVE_TEXT, "constraint", "a36784", 70),
    ("constraint", "fee_below", _FEE_BELOW_TEXT, "constraint", "a36784", 70),
)


def _v87_priced_limits_definitions(db) -> None:
    """The fee definitions of the priced limits (no default, no value written; results unchanged without a fee).  An
    existing definition keeps its fields.  Idempotent; no commit."""
    for cls, name, text, group, colour, priority in V87_FEE_DEFINITIONS:
        if not db.get_item("entity_class", name=cls) or _pdef_or_none(db, cls, name) is not None:
            continue
        _ensure_parameter_group(db, group, colour, priority)
        db.add_parameter_definition(entity_class_name=cls, name=name, parameter_type_list=_FEE_TYPES,
                                    parameter_group_name=group, description=text)


# --- the step ---------------------------------------------------------------------------------------------------

def v87_head_additions() -> tuple[set[tuple[str, str]], dict[str, tuple[str, ...]]]:
    """``(definitions, list members)`` the v87 step adds: what a database at 87 must have (on the classes it has)."""
    return {(cls, name) for cls, name, *_rest in V87_FEE_DEFINITIONS}, {}


def _v87_definitions(db) -> None:
    """The v87 definitions a database at 87 lacks (``head._refresh_head_schema``); an existing definition keeps its
    fields, no value is written.  Idempotent."""
    _v87_priced_limits_definitions(db)


def _migrate_v87_schema_batch(db) -> None:
    """All schema changes of database version 87 (v86 -> v87), in one step committed at the end; each part is
    idempotent: PL (the compliance fees of the priced limits)."""
    _v87_priced_limits_definitions(db)
    _commit_step(db, "v87: compliance fees fee_above / fee_below on user constraints")
