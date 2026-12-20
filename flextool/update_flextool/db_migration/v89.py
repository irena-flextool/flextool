"""Data version 89 (FlexTool 4.8.1): ``storage.invest_forced`` removed.  The parameter was documented as forcing exactly
this much new storage capacity in a period but no part of the model read it.  One step,
:func:`_migrate_v89_schema_batch`: each value of ``invest_forced`` (a constant or a period map, as stored) is written
to ``invest_min_period`` and ``invest_max_period`` of the same storage and alternative, which say the same thing
(the storage's ``invest_method`` needs period limits for them to apply).  Where that alternative already has a value
of one of the two, the value there is kept and a printed notice names the storage.  Then the definition is removed
with its values.  The step is run by ``db_migration``."""
from __future__ import annotations

from flextool.update_flextool.db_migration.common import _commit_step, _pdef_or_none, _remove_items_bounded

#: The removed definition and the definitions that take its value.
V89_REMOVED = ("storage", "invest_forced")
V89_TARGETS: tuple[str, ...] = ("invest_min_period", "invest_max_period")


def _v89_invest_forced(db) -> None:
    """Move ``storage.invest_forced`` to ``invest_min_period`` / ``invest_max_period`` and remove it (see the module
    docstring).  Idempotent: without the definition nothing is done.  No commit."""
    cls, name = V89_REMOVED
    pdef = _pdef_or_none(db, cls, name)
    if pdef is None:
        return
    targets = [t for t in V89_TARGETS if _pdef_or_none(db, cls, t) is not None]
    taken = {target: {(tuple(pv["entity_byname"]), pv["alternative_name"])
                      for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=target)}
             for target in targets}
    moved: list[str] = []
    for pv in sorted(db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name),
                     key=lambda pv: (pv["entity_byname"], pv["alternative_name"])):
        key = (tuple(pv["entity_byname"]), pv["alternative_name"])
        notes = []
        for target in targets:
            if key in taken[target]:
                notes.append(f"its {target} kept")
                continue
            db.add_parameter_value(entity_class_name=cls, entity_byname=key[0], parameter_definition_name=target,
                                   alternative_name=key[1], value=pv["value"], type=pv["type"])
        moved.append(f"  storage {'/'.join(key[0])} [{key[1]}]" + (f": {', '.join(notes)}" if notes else ""))
    if moved:
        print("v89: storage invest_forced is removed (no part of the model read it); its value is now "
              "invest_min_period and invest_max_period (they apply with an invest_method that has period limits), "
              "except where the same alternative already had a value there, which is kept:")
        for line in moved:
            print(line)
    _remove_items_bounded(db, "parameter_definition", [pdef["id"]], "v89: removed storage.invest_forced")


def _migrate_v89_schema_batch(db) -> None:
    """All schema changes of database version 88 -> 89, committed at the end: ``storage.invest_forced`` moved to
    ``invest_min_period`` / ``invest_max_period`` and removed (:func:`_v89_invest_forced`).  Idempotent."""
    _v89_invest_forced(db)
    _commit_step(db, "v89: storage.invest_forced moved to invest_min_period / invest_max_period and removed")
