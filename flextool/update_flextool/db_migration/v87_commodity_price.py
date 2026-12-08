"""Data version 87 (FlexTool 4.9.0), the stochastic commodity price part: ``commodity.price`` also takes a
stochastic-time map (branch → analysis_time → time).  Run by :func:`v87._migrate_v87_schema_batch`."""
from __future__ import annotations

from flextool.update_flextool.db_migration.common import _apply_text_edits, _pdef_or_none
from flextool.update_flextool.db_migration.v77 import _v77_union_types

#: The type list ``commodity.price`` is widened to (a union: a type the database already allows stays).
V87_COMMODITY_PRICE_TYPES: tuple[str, ...] = ("float", "1d_map", "3d_map")

_V87_COMMODITY_PRICE_TEXT_EDITS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("commodity", "price"): (
        ("Price of the commodity. Constant, period or time.",
         "Price of the commodity. Constant, period, time or stochastic time. A stochastic-time price is read "
         "per forecast when a node of the commodity is in a group with include_stochastics; otherwise every "
         "forecast reads the price of the realized branch."),),
    ("group", "include_stochastics"): (
        ("Includes the stochastic branches to be used for the nodes/units/connections in this group",
         "Includes the stochastic branches to be used for the nodes/units/connections in this group (a node of a "
         "commodity in the group also makes the commodity's stochastic-time price per forecast)"),),
}


def _v87_scp_commodity_price(db) -> None:
    """``commodity.price``: the type list gains ``3d_map`` (stochastic time) and the description says so; the
    description of ``group.include_stochastics`` names the commodity price (a description the user edited keeps its
    other text).  No value is rewritten; results unchanged: no marker.
    Idempotent; no commit."""
    pdef = _pdef_or_none(db, "commodity", "price")
    if pdef is not None:
        union = _v77_union_types(pdef["parameter_type_list"], V87_COMMODITY_PRICE_TYPES)
        if tuple(pdef["parameter_type_list"] or ()) != union:
            db.update_parameter_definition(id=pdef["id"], parameter_type_list=union)
    _apply_text_edits(db, _V87_COMMODITY_PRICE_TEXT_EDITS)
