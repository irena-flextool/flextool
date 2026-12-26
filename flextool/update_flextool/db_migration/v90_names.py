"""Part of data version 90: new names of parameters and choices.  Only names and descriptions change, no value.

A CO2 limit is *annual* (per year in each period) or *cumulative* (over the periods that the scenario solves), like the
cumulative limits of investments and price ladders: ``group.co2_max_period`` is ``co2_max_annual`` and ``co2_max_total``
``co2_max_cumulative``, their fees and the choices of ``group.co2_method`` with them (:data:`V90_CO2_CHOICES`).

The two shares of a unit's output say what they are shares of: ``unit__outputNode.capacity_max_coeff`` is
``max_share_of_capacity`` and ``capacity_min_coeff`` ``min_share_of_min_load``.

:func:`rename_v90` is called by ``v90._migrate_v90_schema_batch``, before the parts that look a definition up by its new
name."""
from __future__ import annotations

from spinedb_api import to_database

from flextool.update_flextool.db_migration.common import (
    _DEFINITION_RENAMES,
    _append_list_members,
    _commit_step,
    _pdef_or_none,
    _rename_list_members,
    _rename_values,
    _replace_text_pairs,
)
from flextool.update_flextool.db_migration.v87 import V87_CO2_FEE_DEFINITIONS

#: ``(class, old name, new name)`` of the definitions version 90 renames.
V90_RENAMES: tuple[tuple[str, str, str], ...] = tuple(
    (cls, old, new) for version, cls, old, _cls, new in _DEFINITION_RENAMES if version == 90)

_CO2_METHOD = ("group", "co2_method")
_CO2_LIST = "co2_methods"
#: ``{old: new}``: the choices of ``group.co2_method`` that version 90 renames.
V90_CO2_CHOICES: dict[str, str] = {
    "period": "annual",
    "total": "cumulative",
    "price_period": "price_annual",
    "price_total": "price_cumulative",
    "period_total": "annual_cumulative",
    "price_period_total": "price_annual_cumulative",
}

_FEE_TEXTS = {name: text for _cls, name, text, _types in V87_CO2_FEE_DEFINITIONS}


def _fee_text(old: str, new: str) -> tuple[str, str]:
    text = _FEE_TEXTS[f"fee_above_{old}"]
    return text, text.replace(f"`{old}`", f"`{new}`")


#: ``{(class, new name): (old shipped text, new text)}`` (a description the user edited is kept).
V90_NAME_TEXTS: dict[tuple[str, str], tuple[str, str]] = {
    ("group", "co2_max_annual"): (
        "[tCO2/a] Largest annual CO2 emissions of the group in each period.\n"
        "- **Works only** with a `co2_method` that has `period`.\n"
        "- A rolling solve **splits** it over its rolls by `co2_max_nested_method`.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period.",
        "[tCO2/a] Largest annual CO2 emissions of the group in each period.\n"
        "- **Works only** with a `co2_method` that has `annual`.\n"
        "- A rolling solve **splits** it over its rolls by `co2_max_nested_method`.\n"
        "- `inf` means **no limit** in that period.\n"
        "- Constant or period."),
    ("group", "co2_max_cumulative"): (
        "[tCO2] Largest CO2 emissions of the group over the whole model horizon.\n"
        "- **Works only** with a `co2_method` that has `total`.\n"
        "- Each period counts its annual emissions times its **`years_represented`**.\n"
        "- Rolling solves and chains **pass the remaining budget** on (`co2_max_nested_method`).\n"
        "- Constant.",
        "[tCO2] Largest CO2 emissions of the group over all the periods that the scenario solves.\n"
        "- **Works only** with a `co2_method` that has `cumulative`.\n"
        "- Each period counts its annual emissions times its **`years_represented`**.\n"
        "- Solves **share** the limit by years, and what is unused moves on.\n"
        "- Per period, it is the total **up to its end**, and `inf` means no limit there.\n"
        "- Constant or period."),
    ("group", "fee_above_co2_max_annual"): _fee_text("co2_max_period", "co2_max_annual"),
    ("group", "fee_above_co2_max_cumulative"): _fee_text("co2_max_total", "co2_max_cumulative"),
    _CO2_METHOD: (
        "[choice] Which CO2 price and limits apply to the group's emissions.\n"
        "- `none` (default): the group has **no** CO2 price or limit.\n"
        "- `price`: the emissions pay **`co2_price`**.\n"
        "- `period`: the emissions stay within **`co2_max_period`**.\n"
        "- `total`: the emissions stay within **`co2_max_total`**.\n"
        "- `price_period`, `price_total`, `period_total`, `price_period_total`: the **combinations** of these.",
        "[choice] Which CO2 price and limits apply to the group's emissions.\n"
        "- `none` (default): the group has **no** CO2 price or limit.\n"
        "- `price`: the emissions pay **`co2_price`**.\n"
        "- `annual`: the emissions of a year stay within **`co2_max_annual`** in each period.\n"
        "- `cumulative`: the emissions of all solved periods stay within **`co2_max_cumulative`**.\n"
        "- `price_annual`, `price_cumulative`, `annual_cumulative`, `price_annual_cumulative`: the **combinations** "
        "of these."),
}


def _free_name(db, cls: str, name: str) -> str:
    """``<name>_own``, or with ``_2``, ``_3``, … the first that *cls* does not have."""
    candidate, n = f"{name}_own", 1
    while _pdef_or_none(db, cls, candidate) is not None:
        n += 1
        candidate = f"{name}_own_{n}"
    return candidate


def _rename_definitions(db) -> None:
    """The definitions of :data:`V90_RENAMES`, renamed by id: the values, types, default, value list and parameter group
    move along.  A definition that has a new name already is the user's own (the renames are one commit, so no killed
    run leaves both): it is kept under another name (:func:`_free_name`), which is printed, and committed first (a
    commit cannot pass a name from one definition to another).  Idempotent."""
    present = [(cls, old, new) for cls, old, new in V90_RENAMES if _pdef_or_none(db, cls, old) is not None]
    set_aside = False
    for cls, old, new in present:
        own = _pdef_or_none(db, cls, new)
        if own is not None:
            kept = _free_name(db, cls, new)
            db.update_parameter_definition(id=own["id"], name=kept)
            print(f"v90: {cls} {old} is now {new}; your own parameter {new} is kept as {kept}.")
            set_aside = True
    if set_aside:
        _commit_step(db, "v90: the user's own parameters with a new name of FlexTool's set aside")
    for cls, old, new in present:
        db.update_parameter_definition(id=_pdef_or_none(db, cls, old)["id"], name=new)


def _rename_co2_choices(db) -> None:
    """The choices :data:`V90_CO2_CHOICES` in the list ``co2_methods`` and in the list of ``group.co2_method`` when that
    is the user's own, and in the values and the default of ``co2_method``.  A list of the user's own that another
    parameter uses too gets the new names beside the old ones, which that parameter may hold.  Idempotent."""
    _rename_list_members(db, 90, _CO2_LIST, V90_CO2_CHOICES)
    pdef = _pdef_or_none(db, *_CO2_METHOD)
    if pdef is None or pdef["parameter_value_list_name"] == _CO2_LIST:
        return
    own = pdef["parameter_value_list_name"]
    if own is not None:
        if [d["id"] for d in db.get_items("parameter_definition") if d["parameter_value_list_name"] == own] == [pdef["id"]]:
            _rename_list_members(db, 90, own, V90_CO2_CHOICES)
            return
        members = {lv["parsed_value"] for lv in db.find_list_values(parameter_value_list_name=own)}
        _append_list_members(db, own, [new for old, new in V90_CO2_CHOICES.items() if old in members])
    _rename_values(db, *_CO2_METHOD, V90_CO2_CHOICES)
    if pdef["parsed_value"] in V90_CO2_CHOICES:
        value, kind = to_database(V90_CO2_CHOICES[pdef["parsed_value"]])
        db.update_parameter_definition(id=pdef["id"], default_value=value, default_type=kind)


def rename_v90(db) -> None:
    """The renames of version 90 and the descriptions with the new names (:data:`V90_NAME_TEXTS`).  Idempotent."""
    _rename_definitions(db)
    _rename_co2_choices(db)
    _replace_text_pairs(db, V90_NAME_TEXTS)
