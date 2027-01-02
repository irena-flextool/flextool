"""The helpers the migration steps share: commits, bounded removals, definitions, value lists, texts, per-scenario
resolution."""
import functools
import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

from spinedb_api import Map, from_database, import_data, SpineDBAPIError, to_database
from spinedb_api.exception import NothingToCommit

from flextool._resources import package_data_path


def _pre_v26_template(name: str) -> str:
    """Return the absolute filesystem path of a bundled pre-v26 template JSON."""
    return str(package_data_path(f"schemas/pre_v26/{name}"))


def _commit_step(db, message):
    """Commit a migration step, tolerating the no-op case.

    spinedb_api raises ``NothingToCommit`` when ``add_update_item`` /
    ``update_item`` calls produced zero net changes — typically because
    the requested rows already exist with identical fields (a step that
    has been hand-applied or carried in by an earlier partial migration
    that never bumped ``model.version``).  Treating that signal as
    fatal would abort the rest of the migration mid-chain.  Log and
    continue so subsequent steps still run.  The version stamp is not
    committed here on its own: :func:`_stage_version` puts it in the
    session and the next commit carries it.
    """
    try:
        transformations, _info = db.commit_session(message)
    except NothingToCommit:
        logging.info("Migration step idempotent (no changes): %s", message)
        return
    _reread_transformed(db, transformations)


def _reread_transformed(db, transformations) -> None:
    """Make the open session read what spinedb_api's commit wrote behind it.

    Every commit runs spinedb_api's compatibility transformations on the file: while a class has an ``is_active``
    definition bound to a list with ``yes``, they set its ``active_by_default`` from that definition's default (0
    unless it is ``yes``) and turn its ``is_active`` values into ``entity_alternative`` rows.  The open mapping keeps
    what it read before.  On a file from before the SpineDB entity schema (v3.0.0 .. v3.5.1) that is 1 for
    ``constraint`` and the two reserve classes while the file holds 0, and v56 would decide on the 1 (item 1023).
    The item types the transformations changed are reset, so the next step reads the file; the commit has just
    written every change of the session, so nothing is lost.
    """
    changed = set()
    for item_type, (added, updated, removed) in transformations:
        if item_type == "entity_class":
            if any(db.get_item("entity_class", id=x["id"]).get("active_by_default") != x["active_by_default"]
                   for x in updated):
                changed.add(item_type)
        elif added or updated or removed:
            changed.add(item_type)
    if changed:
        db.reset(*changed)


#: The most runs of consecutive ids one commit deletes from a table.  spinedb_api deletes the removed rows of a table
#: in one ``DELETE ... WHERE id >= ? AND id <= ? OR ...`` statement, one term and two bound variables per run.  SQLite
#: refuses an expression deeper than 1000 (``Expression tree is too large``) and, before 3.32, more than 999 bound
#: variables: the scattered values of a large database exceed both.
_MAX_REMOVED_RANGES = 400


def _id_runs(ids) -> list[list[int]]:
    """The runs of consecutive integers in *ids*, in order."""
    runs: list[list[int]] = []
    for i in sorted(set(ids)):
        if runs and i == runs[-1][-1] + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def _pending_removed_db_ids(db, item_type: str) -> set[int]:
    """The database ids of the *item_type* rows removed in the session and not yet committed (what the next commit
    deletes)."""
    from spinedb_api.mapped_item_status import Status
    from spinedb_api.temp_id import resolve

    return {resolve(item["id"]) for item in db.mapped_table(item_type).values()
            if item.status == Status.to_remove and item.has_valid_id}


#: What spinedb_api removes with an item (item type -> (dependent item type, the fields that refer to the item)), the
#: dependents that can be many.  A dependent not listed here (a dimension row, a type-list row) shares the item's id
#: in its DELETE or is one of a few per item.
_REMOVAL_CASCADES: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "entity_class": (("entity", ("class_id",)), ("parameter_definition", ("entity_class_id",))),
    "entity": (("entity", ("element_id_list",)), ("parameter_value", ("entity_id",)),
               ("entity_alternative", ("entity_id",)), ("entity_metadata", ("entity_id",)),
               ("entity_group", ("entity_id", "member_id")), ("entity_location", ("entity_id",))),
    "parameter_definition": (("parameter_value", ("parameter_definition_id",)),),
    "parameter_value": (("parameter_value_metadata", ("parameter_value_id",)),),
}


def _remove_items_bounded(db, item_type: str, ids, message: str) -> None:
    """Remove the *item_type* items *ids* so that no commit deletes more than :data:`_MAX_REMOVED_RANGES` runs of
    ids from one table.

    When they fit beside the removals the session already holds, they are only removed (the caller's commit deletes
    them, as a plain ``remove_items``).  Otherwise the session is committed first and the items are removed and
    committed in batches, each commit named *message* with its batch number.  What cascades from an item
    (:data:`_REMOVAL_CASCADES`) is removed first, the same way.  The result is that of ``remove_items``.
    """
    from spinedb_api.temp_id import resolve

    def key(id_):
        # The database id; an item added in this session (no database id yet) is its own key.
        db_id = resolve(id_)
        return id_ if db_id is None else db_id

    by_key = {key(i): i for i in ids}
    if not by_key:
        return
    for child_type, refs in _REMOVAL_CASCADES.get(item_type, ()):
        children = [x["id"] for x in db.get_items(child_type)
                    if any((key(x[ref]) in by_key) if not ref.endswith("_list") else
                           any(key(e) in by_key for e in x[ref]) for ref in refs)]
        _remove_items_bounded(db, child_type, children, message)
    in_db = {k for k in by_key if isinstance(k, int)}
    if len(_id_runs(_pending_removed_db_ids(db, item_type) | in_db)) <= _MAX_REMOVED_RANGES:
        db.remove_items(item_type, *by_key.values())
        return
    # An item added in this session deletes no row.
    db.remove_items(item_type, *(i for k, i in by_key.items() if not isinstance(k, int)))
    _commit_step(db, f"{message} (before removing {len(in_db)} {item_type} items in batches)")
    runs = _id_runs(in_db)
    batches = [runs[i:i + _MAX_REMOVED_RANGES] for i in range(0, len(runs), _MAX_REMOVED_RANGES)]
    for n, batch in enumerate(batches, start=1):
        db.remove_items(item_type, *(by_key[k] for run in batch for k in run))
        _commit_step(db, f"{message} (removed {item_type} items, batch {n}/{len(batches)})")


# --- extensions -------------------------------------------------------------------------------------------------
# A database from data version 88 (``extensions.FIRST_VERSION``) on has only core and the extensions its installed
# list names.  A step part of an extension runs only when the list has it (:func:`extension_installed`), and the
# shared adders below never write an item of an extension the list lacks.  Below 88 every database is full (step 88
# marks every extension installed), so nothing is skipped there.


def _staged_version(db) -> int:
    """The ``model.version`` of the session (the stamp :func:`runner._stage_version` staged after the last step)."""
    from flextool.update_flextool.data_version import db_data_version

    return db_data_version(db)


def uninstalled_now(db):
    """The schema items of the extensions the database lacks (``extensions.SchemaItems``), or ``None`` below data
    version 88, where every database has every extension."""
    from flextool.update_flextool.extensions import FIRST_VERSION, read_installed, uninstalled_items

    if _staged_version(db) < FIRST_VERSION:
        return None
    return uninstalled_items(read_installed(db))


def extension_installed(db, name: str, requires=()) -> bool:
    """Whether a step part of the extension *name* runs on the database: always below data version 88, else when its
    installed list has *name*.  An installed extension that lacks one of the definitions ``(class, name)`` of
    *requires* stops the migration (:class:`FlexToolMigrationError` naming it): the step would otherwise leave the
    extension half migrated.  It never infers the answer from which definitions happen to be there."""
    from flextool.update_flextool.extensions import FIRST_VERSION, read_installed

    if _staged_version(db) >= FIRST_VERSION and name not in read_installed(db):
        return False
    missing = [f"{cls}.{par}" for cls, par in requires
               if not db.get_item("parameter_definition", entity_class_name=cls, name=par)]
    if missing:
        raise FlexToolMigrationError(
            f"The database has the extension {name}, but not its parameter definition {', '.join(missing)}: it was "
            "deleted by hand.  The migration stops; add the definition back (e.g. from a copy of the database "
            "before the deletion) and migrate again.")
    return True


def _uninstalled_definition(skip, cls: str, name: str) -> bool:
    return skip is not None and (cls in skip.classes or (cls, name) in skip.definitions)


def _installed_definition_rows(db, rows):
    """*rows* ``[class, name, ...]`` without the definitions of uninstalled extensions."""
    skip = uninstalled_now(db)
    return [row for row in rows if not _uninstalled_definition(skip, row[0], row[1])]


def _installed_list_rows(db, rows):
    """Value-list rows ``[list, value]`` without the entries of uninstalled extensions."""
    skip = uninstalled_now(db)
    return [row for row in rows if skip is None or (row[0], row[1]) not in skip.value_list_entries]


def _ensure_parameter_group(db, name, color, priority):
    """Get-or-create a ``parameter_group`` so a new parameter can be
    attached to it.

    Every parameter must belong to a parameter_group or it is dropped from
    group-filtered tabular exports (v69 invariant, guarded by
    tests/test_parameter_group_coverage.py).  Real DBs always carry the
    standard groups (created in v44, recoloured in v45), but a DB built
    from scratch at a version above v44 — e.g. the minimal fixtures the
    migration tests seed — never ran v44 and so has no parameter_groups.
    Use the non-raising ``get_item`` (``db.item`` raises SpineDBAPIError
    when absent); the create only fires on such group-less DBs and must
    mirror v44/v45's canonical colour/priority for the group.  A group of an extension the database lacks is not
    created (:func:`uninstalled_now`).
    """
    skip = uninstalled_now(db)
    if skip is not None and name in skip.parameter_groups:
        return
    if not db.get_item("parameter_group", name=name):
        db.add_update_item(
            "parameter_group",
            name=name,
            color=color,
            priority=priority,
        )


#: The fixed start of the INFO record :func:`_already_applied` writes.
ALREADY_APPLIED_PREFIX = "Migration step already applied:"


def _already_applied(version: int, what: str) -> bool:
    """Log that step *version* finds its effect *what* already in the database and return ``True``.

    That happens on a rerun of the step after a migration was killed during or right after it (the stamp lags by one
    step, :func:`_stage_version`); a clean migration never logs it.
    """
    logging.info("%s v%d %s", ALREADY_APPLIED_PREFIX, version, what)
    return True


def _rename_or_drop_parameter_definition(db, entity_class_name, old_name, new_name, description=None):
    """Collision-safe parameter_definition rename within an entity class.

    Renames ``old_name`` -> ``new_name`` on ``entity_class_name`` via
    ``update_parameter_definition``.  If ``new_name`` is *already present*
    (an interrupted/re-run migration can leave the rename target in place
    while the source name is re-introduced by a template re-apply), the
    bare rename would hit spinedb_api's unique-name constraint and abort
    the whole migration.  In that case the stale ``old_name`` definition
    is removed instead, so the step converges to a single, correctly-named
    definition.  A no-op when ``old_name`` is absent.
    """
    def _find(name):
        # db.item raises SpineDBAPIError when there is no match; treat that
        # as "absent" rather than propagating.
        try:
            return db.item(parameter_definitions, entity_class_name=entity_class_name, name=name)
        except SpineDBAPIError:
            return None

    parameter_definitions = db.mapped_table("parameter_definition")
    old = _find(old_name)
    if not old:
        return
    new = _find(new_name)
    if new:
        # Target already exists (carried in by a prior partial migration);
        # the rename would collide.  Drop the stale source definition.
        _remove_items_bounded(db, "parameter_definition", [old["id"]],
                              f"removed {entity_class_name}.{old_name} ({new_name} is there)")
        return
    kwargs = {"id": old["id"], "name": new_name}
    if description is not None:
        kwargs["description"] = description
    db.update_parameter_definition(**kwargs)


def _detach_list_defaults(db, list_name: str, renames: dict[str, str]) -> list[tuple[object, str]]:
    """Clear each default of a definition on value list *list_name* that names an old member of *renames*.

    A default refers to its list member.  After an in-place member rename the open mapping still holds the old name
    for the definition, so every later update of it in the same migration run fails ("default value ... is not in
    the list"); after a member removal the reference dangles and later reads as whichever member takes the freed id.
    So a step that renames or removes members calls this before, and :func:`_attach_list_defaults` with the result
    after.  Returns ``(definition id, new name)`` pairs.
    """
    pending = []
    for pdef in db.get_items("parameter_definition"):
        if pdef["parameter_value_list_name"] != list_name:
            continue
        default = from_database(pdef["default_value"], pdef["default_type"])
        if isinstance(default, str) and default in renames and renames[default] != default:
            db.update_parameter_definition(id=pdef["id"], default_value=None, default_type=None)
            pending.append((pdef["id"], renames[default]))
    return pending


def _attach_list_defaults(db, pending: list[tuple[object, str]]) -> None:
    """Set the defaults cleared by :func:`_detach_list_defaults` to their new member names."""
    for pdef_id, new in pending:
        val, typ = to_database(new)
        db.update_parameter_definition(id=pdef_id, default_value=val, default_type=typ)


def _rename_list_members(db, version: int, list_name: str, renames: dict[str, str]) -> None:
    """Rename the members of value list *list_name* by *renames* ``{old member: new member}`` (no list: nothing).

    Each member is renamed in place (its index, so the list order, is kept); when the new name is already a member
    (a database built from the current template but stamped with an older version, or a member the user added), the
    old member is removed instead (never a duplicate).  Every stored value, and a default, of every definition that
    uses the list then reads the new name; each renamed stored value is printed.  Idempotent: a rerun finds the new
    names.

    A stored value and a default refer to their list member, so a value follows the in-place rename on its own and
    is found by its old name only before it.  A default that still refers to the old member makes every later update
    of its definition fail ("not in the list"), so it is cleared before the members change and set to the new name
    after (:func:`_detach_list_defaults`, :func:`_attach_list_defaults`).
    """
    if not db.get_item("parameter_value_list", name=list_name):
        return
    pdefs = [d for d in db.get_items("parameter_definition") if d["parameter_value_list_name"] == list_name]
    pending = _detach_list_defaults(db, list_name, renames)
    renamed = []
    for pdef in pdefs:
        for pv in db.find_parameter_values(entity_class_name=pdef["entity_class_name"],
                                           parameter_definition_name=pdef["name"]):
            parsed = from_database(pv["value"], pv["type"])
            if isinstance(parsed, str) and parsed in renames:
                renamed.append(f"{pv['entity_class_name']} {'/'.join(pv['entity_byname'])} "
                               f"{pdef['name']} [{pv['alternative_name']}]: {parsed} -> {renames[parsed]}")
    items = db.get_items("list_value", parameter_value_list_name=list_name)
    members = {x["parsed_value"] for x in items}
    for item in sorted(items, key=lambda x: x["index"]):
        new = renames.get(item["parsed_value"])
        if new is None:
            continue
        if new in members:
            db.remove_item("list_value", item["id"])
        else:
            val, typ = to_database(new)
            db.update_list_value(id=item["id"], value=val, type=typ)
            members.add(new)
    for pdef in pdefs:
        # A value of a removed old member (the new name was already a member) still reads the old name.
        _rename_values(db, pdef["entity_class_name"], pdef["name"], renames)
    _attach_list_defaults(db, pending)
    if renamed:
        print(f"v{version}: value names changed: " + ", ".join(renamed))


def _rename_values(db, cls: str, name: str, renames: dict[str, str]) -> None:
    """The stored text values of definition *cls*.*name* that *renames* ``{old: new}`` names, in every alternative."""
    for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name):
        parsed = from_database(pv["value"], pv["type"])
        if isinstance(parsed, str) and parsed in renames:
            val, typ = to_database(renames[parsed])
            db.update_parameter_value(id=pv["id"], value=val, type=typ)


def _rename_choices(db, version: int, cls: str, name: str, list_name: str, renames: dict[str, str]) -> None:
    """The choices *renames* ``{old: new}`` of definition *cls*.*name*: in its shipped value list *list_name* and in the
    list that it uses when that is the user's own, and in its values and its default (:func:`_rename_list_members`).  A
    list of the user's own that another parameter uses too gets the new names beside the old ones, which that parameter
    may hold.  Idempotent."""
    _rename_list_members(db, version, list_name, renames)
    pdef = _pdef_or_none(db, cls, name)
    if pdef is None or pdef["parameter_value_list_name"] == list_name:
        return
    own = pdef["parameter_value_list_name"]
    if own is not None:
        if [d["id"] for d in db.get_items("parameter_definition") if d["parameter_value_list_name"] == own] == [pdef["id"]]:
            _rename_list_members(db, version, own, renames)
            return
        members = {lv["parsed_value"] for lv in db.find_list_values(parameter_value_list_name=own)}
        _append_list_members(db, own, [new for old, new in renames.items() if old in members])
    _rename_values(db, cls, name, renames)
    if isinstance(pdef["parsed_value"], str) and pdef["parsed_value"] in renames:
        value, kind = to_database(renames[pdef["parsed_value"]])
        db.update_parameter_definition(id=pdef["id"], default_value=value, default_type=kind)


def _prepare_list_change(db, changes) -> None:
    """Let the caller's next write attach (or take away) the value lists of *changes* ``(class, name, list name or
    None)`` also where the definition has values, which stay in the database byte for byte.

    spinedb_api refuses to change the list of a definition when the session holds values of it ("can't modify the
    parameter value list of a parameter that already has values", which since 0.36.3 includes a list given by
    name).  ``import_data`` and ``add_update_item`` only return the refusal, and the
    definition then stays without its list, default and description.  So the session is committed and forgets what it
    has read (all of it: an item in memory keeps the items that refer to it); the next reader fetches it again, and
    item ids that the caller took before are void.  Nulls and values that are not in the list (arrays, old
    method names) stay too: the steps after it rewrite them.

    A definition that is on another list is left to the caller: its values refer to members of that list and have to
    be written again (v56 ``yes_no``, v77 ``group_invest_methods``)."""
    def has_values(cls: str, name: str, list_name: str | None) -> bool:
        pdef = _pdef_or_none(db, cls, name)
        if pdef is None or pdef["parameter_value_list_name"] == list_name:
            return False
        if list_name is not None and pdef["parameter_value_list_name"] is not None:
            return False
        return bool(db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name))

    if any([has_values(*change) for change in changes]):
        _commit_step(db, "Values kept as they are while their parameter gets its value list")
        db.reset()


def _list_changes(rows) -> list[tuple[str, str, str | None]]:
    """The changes for :func:`_prepare_list_change` of the definition rows *rows* ``[class, name, default, list, ...]``
    of an import (a row without the list column changes no list)."""
    return [(row[0], row[1], row[3]) for row in rows if len(row) > 3]


def remove_parameters_manual(db,obj_param_names):
    sq_def = db.object_parameter_definition_sq
    id_list = []
    for name_list in obj_param_names:
        object_name = name_list[0]
        parameter_name = name_list[1]
        param = db.query(sq_def).filter(sq_def.c.object_class_name == object_name).filter(sq_def.c.parameter_name == parameter_name).one_or_none()
        if param is not None:
            id_list.append(param.id)

    _remove_items_bounded(db, 'parameter_definition', id_list, "Removed parameters")
    _commit_step(db,"Removed parameters")
    return 0

def add_parameters_manual(db,new_parameters):
    rows = _installed_definition_rows(db, new_parameters)
    _prepare_list_change(db, _list_changes(rows))
    (num,log) = import_data(db, object_parameters = rows)
    _commit_step(db,"Added new parameters")
    return 0

def add_relationships_manual(db, new_relationships):
    rows = _installed_definition_rows(db, new_relationships)
    _prepare_list_change(db, _list_changes(rows))
    (num,log) = import_data(db, relationship_parameters = rows)
    _commit_step(db,"Added new parameters")
    return 0

def _list_members(db, names) -> dict:
    """``{database id: (list, value, type)}`` of the stored members of the value lists *names*."""
    members = {}
    for name in names:
        for lv in db.get_items("list_value", parameter_value_list_name=name):
            db_id = getattr(lv["id"], "db_id", lv["id"])
            if db_id is not None:
                members[db_id] = (lv["parameter_value_list_name"], lv["value"], lv["type"])
    return members


def _renamed_later_members(db, lists) -> list:
    """*lists* without the members that a later step renames (v81 ``V81_LIST_MEMBER_RENAMES``, v85
    ``V85_TRANSFER_RENAME``, v91 ``V91_TRANSFER_CHOICES``) where the list already has the new name, and without the rows of a list that a later
    step renames (v86 ``storage_nested_fix_method``) where only the new list is there: a step rerun over later content
    (a database stamped older than its content) does not bring the old name back, which would move the members after
    it to the end of the list when the later step removes it again."""
    from flextool.update_flextool.db_migration.v81 import V81_LIST_MEMBER_RENAMES
    from flextool.update_flextool.db_migration.v85 import V85_TRANSFER_LISTS, V85_TRANSFER_RENAME
    from flextool.update_flextool.db_migration.v86 import V86_NESTED_LIST, V86_OLD_NESTED_LIST
    from flextool.update_flextool.db_migration.v91 import V91_TRANSFER_CHOICES, V91_TRANSFER_LIST

    if (db.get_item("parameter_value_list", name=V86_NESTED_LIST)
            and not db.get_item("parameter_value_list", name=V86_OLD_NESTED_LIST)):
        if any(row[0] == V86_OLD_NESTED_LIST for row in lists):
            _already_applied(86, f"value list {V86_OLD_NESTED_LIST} is {V86_NESTED_LIST}")
        lists = [row for row in lists if row[0] != V86_OLD_NESTED_LIST]

    renames = {**V81_LIST_MEMBER_RENAMES, **{name: V85_TRANSFER_RENAME for name in V85_TRANSFER_LISTS}}
    renames[V91_TRANSFER_LIST] = {**renames.get(V91_TRANSFER_LIST, {}), **V91_TRANSFER_CHOICES}
    present: dict[str, set] = {}

    def later(name: str, member) -> bool:
        new = renames.get(name, {}).get(member) if isinstance(member, str) else None
        if new is None:
            return False
        if name not in present:
            present[name] = {lv["parsed_value"] for lv in db.get_items("list_value", parameter_value_list_name=name)}
        return new in present[name]

    return [row for row in lists if not later(row[0], row[1])]


def _import_value_lists_checked(db, lists):
    """``import_data`` of the value lists *lists* with a post-condition guard: an import adds members, it never
    rewrites one.  spinedb_api 0.31-0.34 could overwrite a list's first member here (and every default and value
    that used it), see value_list_history.  A member a later step renames is left out where the list has its new
    name (:func:`_renamed_later_members`), and so is a member of an extension the database lacks."""
    lists = _renamed_later_members(db, _installed_list_rows(db, lists))
    before = _list_members(db, dict.fromkeys(name for name, *_ in lists))
    num_log = import_data(db, parameter_value_lists=lists)
    after = _list_members(db, dict.fromkeys(name for name, *_ in lists))
    changed = sorted(f"{lst}: {from_database(v, t)!r}" for i, (lst, v, t) in before.items() if after.get(i) != (lst, v, t))
    if changed:
        raise FlexToolMigrationError("Adding value list members changed existing members (" + ", ".join(changed)
                                     + "); the migration stops so that no default or value changes with them. "
                                     "The file was restored from the backup; check that spinedb_api >= 0.35 is "
                                     "installed (pip show spinedb_api).")
    return num_log


def add_value_list_manual(db, new_value_lists):
    _import_value_lists_checked(db, new_value_lists)
    _commit_step(db,"Added new parameter value lists")
    return 0

def add_new_parameters(db, filepath):

    #get template JSON. This can be the master or old template if conflicting migrations in between
    with open(filepath, encoding="utf-8") as json_file:
        template = json.load(json_file)

    #Parameter values need to be added first! Otherwise the new value_list_name cannot be connected!
    #Add parameter_value_lists. Note that object_parameter import and value_list import work differently. Former replaces all, latter adds what is missing.
    (num,log) = _import_value_lists_checked(db, template["parameter_value_lists"])

    #With objective parameters, no duplicates are created. These will replace the old ones or create new. There will always be imports.
    rows = _installed_definition_rows(db, template["object_parameters"])
    _prepare_list_change(db, _list_changes(rows))
    (num,log) = import_data(db, object_parameters = rows)

    _commit_step(db,"Added new parameters")
    return 0


def _per_class(version, classes, old, new):
    return tuple((version, cls, old, cls, new) for cls in classes)


_IO = ("unit__inputNode", "unit__outputNode")
_CAPACITY_CLASSES = ("unit", "connection", "node")

#: Every rename of a parameter definition: (version of the rename step, class, old name, class, new name), in
#: version order.  ``timeline.timeline_duration_in_years``, removed at v25, has ``timeset.timeline`` (added by the same
#: step) for its successor.  A step that creates or updates a definition by the name it had then does not bring that
#: name back beside a later one (:func:`_later_definition`): a database whose migration failed or was killed under
#: FlexTool 4.6.0 or older can hold a later step's result under an older stamp.  Names that come back later are in
#: :data:`_REUSED_DEFINITIONS`.
_DEFINITION_RENAMES: tuple[tuple[int, str, str, str, str], ...] = (
    (25, "solve", "period_timeblockSet", "solve", "period_timeset"),
    (25, "timeblockSet", "block_duration", "timeset", "timeset_duration"),
    (25, "timeblockSet", "new_stepduration", "timeset", "new_stepduration"),
    (25, "timeline", "timeline_duration_in_years", "timeset", "timeline"),
    *_per_class(28, _CAPACITY_CLASSES, "interest_rate", "discount_rate"),
    (28, "model", "discount_rate", "model", "inflation_rate"),
    (28, "model", "discount_offset_investment", "model", "inflation_offset_investment"),
    (28, "model", "discount_offset_operations", "model", "inflation_offset_operations"),
    *_per_class(32, _CAPACITY_CLASSES, "constraint_capacity_coefficient", "constraint_invested_capacity_coefficient"),
    *_per_class(35, _IO, "coefficient", "flow_coefficient"),
    (42, "group", "output_node_flows", "group", "output_nodeGroup_dispatch"),
    (42, "group", "output_aggregate_flows", "group", "flow_aggregator"),
    (50, "timeset", "new_stepduration", "solve", "new_stepduration"),
    *_per_class(56, _CAPACITY_CLASSES, "constraint_invested_capacity_coefficient", "constraint_invested_capacity_coeff"),
    *_per_class(56, _CAPACITY_CLASSES, "constraint_cumulative_pre_built_capacity_coefficient",
                "constraint_cumulative_pre_built_capacity_coeff"),
    *_per_class(56, ("connection__node", *_IO), "constraint_flow_coefficient", "constraint_flow_coeff"),
    (56, "node", "constraint_state_coefficient", "node", "constraint_state_coeff"),
    *_per_class(56, _IO, "flow_coefficient", "conversion_flow_coeff"),
    *_per_class(56, _IO, "max_capacity_coefficient", "capacity_max_coeff"),
    *_per_class(56, _IO, "min_capacity_coefficient", "capacity_min_coeff"),
    (58, "group", "output_nodeGroup_dispatch", "group", "print_dispatch"),
    (58, "group", "output_nodeGroup_indicators", "group", "print_indicators"),
    *((58, "group", name, "flowGroup", name) for name in (
        "flow_aggregator", "max_instant_flow", "min_instant_flow", "max_cumulative_flow", "min_cumulative_flow")),
    (65, "group", "has_capacity_margin", "group", "capacity_margin_method"),
    (66, "node", "energy_margin", "node", "energy_margin_multiplier"),
    (70, "unit__inputNode", "capacity_max_coeff", "unit__inputNode", "input_share_max"),
    (70, "unit__inputNode", "capacity_min_coeff", "unit__inputNode", "input_share_min"),
    (75, "solve", "non_anticipativity_periods", "solve", "shared_operation_periods"),
    (75, "solve", "non_anticipativity_invest_periods", "solve", "shared_invest_periods"),
    (80, "group", "capacity_margin", "group", "capacity_margin_absolute"),
    (80, "group", "capacity_margin_share", "group", "capacity_margin_relative"),
    *_per_class(81, _CAPACITY_CLASSES, "lifetime", "lifetime_technical"),
    *_per_class(81, _CAPACITY_CLASSES, "salvage_value", "net_salvage_value"),
    (82, "model", "inflation_rate", "model", "social_discount_rate"),
    (82, "model", "inflation_offset_investment", "model", "discount_offset_investment"),
    (82, "model", "inflation_offset_operations", "model", "discount_offset_operations"),
    # v85: the storage parameters move from node to storage (v85.V85_MOVED; existing and virtual_unitsize become
    # the count and the unit size).
    *((85, "node", name, "storage", name) for name in (
        "age_at_model_start", "availability", "build_year", "constraint_state_coeff",
        "construction_lead_time", "construction_lead_time_method", "cumulative_max_capacity",
        "cumulative_min_capacity", "discount_rate", "end_of_life_method", "invest_forced", "invest_max_period",
        "invest_max_total", "invest_method", "invest_min_period", "invest_min_total", "life_extension_cost",
        "life_extension_years", "lifetime_method", "lifetime_technical", "net_salvage_value", "payback_time",
        "retire_max_period", "retire_max_total", "retire_min_period", "retire_min_total", "self_discharge_loss",
        "storage_binding_method", "storage_nested_fix_method", "storage_solve_horizon_method",
        "storage_start_end_method", "storage_state_end", "storage_state_reference_price",
        "storage_state_reference_value", "storage_state_start")),
    # The energy capacity coefficients are named for the energy beside the flow's (constraint_flow_*_coeff).
    *((85, "node", f"constraint{kind}_capacity_coeff", "storage", f"constraint_energy{kind}_capacity_coeff")
      for kind in ("", "_cumulative_pre_built", "_in_construction", "_invested", "_retired")),
    (85, "node", "invest_cost", "storage", "invest_cost_energy"),
    (85, "node", "fixed_cost", "storage", "fixed_cost_energy"),
    (85, "node", "existing", "storage", "number_of_existing_storages"),
    (85, "node", "virtual_unitsize", "storage", "unit_size_energy"),
    (85, "node__profile", "profile_method", "storage__profile", "profile_method"),
    # v86: the storage plan renames (v86.V86_RENAMES).
    (86, "storage", "storage_nested_fix_method", "storage", "storage_nested_method"),
    (86, "solve", "fix_storage_periods", "solve", "plans_to_lower_solve_periods"),
    # v90: the names of the CO2 limits and of the shares of a unit's outputs.
    (90, "group", "co2_max_period", "group", "co2_max_annual"),
    (90, "group", "co2_max_total", "group", "co2_max_cumulative"),
    (90, "group", "fee_above_co2_max_period", "group", "fee_above_co2_max_annual"),
    (90, "group", "fee_above_co2_max_total", "group", "fee_above_co2_max_cumulative"),
    (90, "unit__outputNode", "capacity_max_coeff", "unit__outputNode", "max_share_of_capacity"),
    (90, "unit__outputNode", "capacity_min_coeff", "unit__outputNode", "min_share_of_min_load"),
)

#: The definition names a later step brings back after an earlier step removed or renamed them: (class, name) ->
#: (version that brings it back, the definitions that show the later one is there).  v23 types ``node.invest_forced``
#: and ``node.storate_state_end`` again after v15 / v13 removed them (no definition had value types before v23; v15
#: also removed ``unit.invest_forced``, v13 added ``group.share_loss_of_load``); v82 gives ``model.discount_offset_*``
#: back their pre-v28 names (and renames ``inflation_rate``, the v28 name of ``model.discount_rate``, to
#: ``social_discount_rate``).  An earlier step's rerun leaves the later definition alone (:func:`_reused_later`).
_REUSED_DEFINITIONS: dict[tuple[str, str], tuple[int, tuple[tuple[str, str, bool], ...]]] = {
    ("node", "invest_forced"): (23, (("unit", "invest_forced", False),)),
    ("node", "storate_state_end"): (23, (("group", "share_loss_of_load", True),)),
    ("model", "discount_offset_investment"): (82, (("model", "social_discount_rate", True),
                                                   ("model", "inflation_offset_investment", False))),
    ("model", "discount_offset_operations"): (82, (("model", "social_discount_rate", True),
                                                   ("model", "inflation_offset_operations", False))),
}


def renamed_to(cls: str, name: str) -> tuple[str, str]:
    """The ``(class, name)`` that the definition *cls*.*name* of an older data version has now; its own when no step
    renames it."""
    key = (cls, name)
    for _version, old_cls, old, new_cls, new in _DEFINITION_RENAMES:
        if (old_cls, old) == key:
            key = (new_cls, new)
    return key


def _later_definition(db, version: int, cls: str, name: str) -> tuple[str, str] | None:
    """The later name of definition *cls*.*name* (as step *version* knows it) in *db* when the definition itself is
    absent: the database then has the renames of :data:`_DEFINITION_RENAMES` made after *version*.  ``None`` when the
    definition is there or none of its later names is."""
    if db.get_item("parameter_definition", entity_class_name=cls, name=name):
        return None
    key = (cls, name)
    for rename_version, old_cls, old, new_cls, new in _DEFINITION_RENAMES:
        if rename_version > version and (old_cls, old) == key:
            key = (new_cls, new)
            if key != (cls, name) and db.get_item("parameter_definition", entity_class_name=new_cls, name=new):
                return key
    return None


def _upsert_definition(db, version: int, cls: str, name: str, **fields) -> None:
    """``add_update_item`` of definition *cls*.*name* with *fields*, unless it is absent and a later name of it
    exists (:func:`_later_definition`): then step *version* is already applied to it; nor when it belongs to an
    extension the database lacks (:func:`uninstalled_now`)."""
    if _uninstalled_definition(uninstalled_now(db), cls, name):
        return
    later = _later_definition(db, version, cls, name)
    if later is not None:
        _already_applied(version, f"{cls}.{name} is {later[0]}.{later[1]}")
        return
    if "parameter_value_list_name" in fields:
        _prepare_list_change(db, [(cls, name, fields["parameter_value_list_name"])])
    db.add_update_item("parameter_definition", entity_class_name=cls, name=name, **fields)


def _not_renamed_later(db, version: int, rows: list) -> list:
    """The definition rows *rows* ``[class, name, ...]`` that step *version* adds, without those that the database has under
    a later name (:func:`_later_definition`): the step is already applied to them."""
    out = []
    for row in rows:
        later = _later_definition(db, version, row[0], row[1])
        if later is None:
            out.append(row)
        else:
            _already_applied(version, f"{row[0]}.{row[1]} is {later[0]}.{later[1]}")
    return out


def _reused_later(db, version: int, cls: str, name: str) -> bool:
    """Whether definition *cls*.*name* in *db* is the one a step after *version* brought back
    (:data:`_REUSED_DEFINITIONS`), which step *version* must not remove or rename."""
    entry = _REUSED_DEFINITIONS.get((cls, name))
    if entry is None or entry[0] <= version:
        return False
    pdef = db.get_item("parameter_definition", entity_class_name=cls, name=name)
    if not pdef or (entry[0] == 23 and not pdef["parameter_type_list"]):
        return False
    if all(bool(db.get_item("parameter_definition", entity_class_name=c, name=n)) == present
           for c, n, present in entry[1]):
        return _already_applied(version, f"{cls}.{name} is the definition v{entry[0]} brought back")
    return False


def _unless_renamed(db, version: int, list_name: str, member: str, later: str) -> list[list[str]]:
    """The members ``none`` and *member* of value list *list_name* for ``add_value_list_manual``, without *member*
    when the list has *later* (its v62 name) instead: step *version* is then already applied."""
    members = {lv["parsed_value"] for lv in db.find_list_values(parameter_value_list_name=list_name)}
    if later in members and member not in members:
        _already_applied(version, f"{list_name} member {member} is {later}")
        return [[list_name, "none"]]
    return [[list_name, "none"], [list_name, member]]


class FlexToolMigrationError(RuntimeError):
    """Raised when a database migration hits an unresolvable data
    inconsistency and cannot continue safely."""


class MigrationCancelled(RuntimeError):
    """Raised when :func:`migrate_database` is interrupted via its ``cancel_check`` callback.  Cancellation is
    checked at the top of each step, never inside a commit, so an in-flight step always finishes before the
    exception is raised.  With ``backup`` (a local file) the migration's copy then restores the file
    (``migration_backup.restored_on_failure``); a caller that migrates without it restores or removes the file
    itself."""


# Behaviour changes recorded on every database migrated from below v77; a
# notice for one fires only while its marker is present.  The storage
# default marker is written by the storage step (conditional on the old
# default).
BEHAVIOUR_CHANGE_MARKER_PREFIX = "flextool_behaviour_change:"


def _describe_pv(pv) -> str:
    return (f"{pv['entity_class_name']} {'/'.join(pv['entity_byname'])} "
            f"[{pv['alternative_name']}] = {pv['parsed_value']}")


def _pdef_or_none(db, entity_class_name: str, name: str):
    """``parameter_definition`` row or ``None`` (``db.item`` raises
    ``SpineDBAPIError`` for a missing row)."""
    try:
        return db.item(db.mapped_table("parameter_definition"),
                       entity_class_name=entity_class_name, name=name)
    except SpineDBAPIError:
        return None


def numeric_leaves(value) -> list[float]:
    """Every number of a parsed value: a constant, or the leaves of a map / time series, recursively; ``[]`` for
    text, a boolean or no value."""
    if value is None or isinstance(value, (str, bool)):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    values = getattr(value, "values", None)
    if values is None:
        return []
    out: list[float] = []
    for v in values:
        out.extend(numeric_leaves(v))
    return out


def _append_list_members(db, name: str, members) -> None:
    """Append the *members* missing (by parsed value) from the existing value list *name*, in the given order, at
    1 + the largest stored index.  A stored member is never reordered or rewritten; a member of an extension the
    database lacks is not added."""
    skip = uninstalled_now(db)
    if skip is not None:
        members = [m for m in members if (name, m) not in skip.value_list_entries]
        if not members:
            return
    items = db.get_items("list_value", parameter_value_list_name=name)
    have = {x["parsed_value"] for x in items}
    index = max((x["index"] for x in items), default=-1)
    for member in members:
        if member in have:
            continue
        index += 1
        val, typ = to_database(member)
        db.add_list_value(parameter_value_list_name=name, value=val, type=typ, index=index)
        have.add(member)


def _replace_superseded_texts(db, superseded: dict[tuple[str, str], str], texts: dict[tuple[str, str], str]) -> None:
    """Replace the description of each definition ``(class, name)`` of *superseded* that is exactly the old shipped
    text with the text of *texts*, whatever its default (a description-only update).  A description the user edited is kept.  Idempotent."""
    for key, old in superseded.items():
        pdef = _pdef_or_none(db, *key)
        if pdef is not None and (pdef["description"] or "") == old:
            db.update_parameter_definition(id=pdef["id"], description=texts[key])


def _replace_text_pairs(db, texts: dict[tuple[str, str], tuple[str, str]]) -> None:
    """:func:`_replace_superseded_texts` for *texts* ``{(class, name): (old shipped text, new text)}``."""
    _replace_superseded_texts(db, {k: old for k, (old, _new) in texts.items()},
                              {k: new for k, (_old, new) in texts.items()})


def is_laid_out(text: str) -> bool:
    """Whether *text* is a description as data version 87 lays it out (:data:`.v87_layout.V87_DESCRIPTION_LAYOUT`) or
    a later step rewrites it (:data:`.v89.V89_TEXTS`, :data:`.v90_names.V90_NAME_TEXTS`, :data:`.v90.V90_TEXTS`,
    :data:`.v91.V91_TEXTS`): the text edits of the earlier steps
    leave it alone, so an earlier step run again on a database at 87 or later (a stamp below its content) changes
    nothing that the walk on would not restore."""
    return text in _laid_out_texts()


@functools.cache
def _laid_out_texts() -> frozenset[str]:
    from flextool.update_flextool.db_migration.v87_layout import LAID_OUT_TEXTS
    from flextool.update_flextool.db_migration.v89 import V89_TEXTS
    from flextool.update_flextool.db_migration.v90 import V90_TEXTS
    from flextool.update_flextool.db_migration.v90_names import V90_NAME_TEXTS
    from flextool.update_flextool.db_migration.v91 import V91_TEXTS

    return (LAID_OUT_TEXTS
            | {new for texts in (V89_TEXTS, V90_NAME_TEXTS, V90_TEXTS) for _old, new in texts.values()}
            | {text for _old, new in V91_TEXTS.values()
               for text in ([new["base"], *new["variants"].values()] if isinstance(new, dict) else [new])})


def edited_text(edits, text: str) -> str:
    """*text* with each ``(old part, new part)`` of *edits* replaced where it has the old part and not yet the new
    one (a description the user edited keeps its other text; a second run changes nothing).  A laid-out text
    (:func:`is_laid_out`) is returned as it is."""
    if is_laid_out(text):
        return text
    for old, replacement in edits:
        if old in text and replacement not in text:
            text = text.replace(old, replacement)
    return text


def _apply_text_edits(db, edits: dict[tuple[str, str], tuple[tuple[str, str], ...]]) -> None:
    """The descriptions of the definitions ``(class, name)`` of *edits* with their parts replaced
    (:func:`edited_text`); a definition the database lacks is skipped.  Idempotent."""
    for (cls, name), parts in edits.items():
        pdef = _pdef_or_none(db, cls, name)
        if pdef is None:
            continue
        text = pdef["description"] or ""
        new = edited_text(parts, text)
        if new != text:
            db.update_parameter_definition(id=pdef["id"], description=new)


# --- unit sizes and counts (v85, the storage flattening tool) -----------------------------------------------------

def _values(v) -> list[float]:
    """The numbers of a scalar or a period Map as the engine reads them: a null entry is 0, and so is a value without
    numbers (null, or an empty Map: both cancel a lower alternative's value)."""
    if isinstance(v, Map):
        return [0.0 if x is None else float(x) for x in v.values] or [0.0]
    return [0.0 if v is None else float(v)]


def _scaled(v, scale):
    """*v* (without null entries) with *scale* applied to each number; a null and an empty Map stay as they are."""
    if isinstance(v, Map) and len(v.indexes):
        return Map(list(v.indexes), [scale(float(x)) for x in v.values], index_name=v.index_name)
    return v if v is None or isinstance(v, Map) else scale(float(v))


def _times(n, u: float):
    """``n × u``: the engine's existing capacity of a count ``n`` (a scalar or a period Map) and a unit size."""
    return _scaled(n, lambda x: x * u)


def _count_of(e: float, u: float) -> float:
    """A float ``n`` with ``n × u == e`` exactly (``e / u`` or a neighbour of it); ``e / u`` when there is none."""
    n = e / u
    for cand in (n, math.nextafter(n, math.inf), math.nextafter(n, -math.inf)):
        if cand * u == e:
            return cand
    return n


def _same(a, b) -> bool:
    """Equal parsed values: Maps by their indexes and (nested) values, numbers as floats."""
    if isinstance(a, Map) or isinstance(b, Map):
        return (isinstance(a, Map) and isinstance(b, Map) and list(map(str, a.indexes)) == list(map(str, b.indexes))
                and all(_same(x, y) for x, y in zip(a.values, b.values)))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return float(a) == float(b)
    return a == b


# --- per-scenario resolution (a step whose old meaning came from the scenario ranking) ------------------------------

#: The pseudo-scenario of a database without scenarios: all its alternatives (see :func:`scenario_alternatives`).
NO_SCENARIO = "(all alternatives)"
#: What a scenario resolves when no alternative of it has a row (the definition default applies).
_UNSET = object()


def scenario_alternatives(db) -> dict[str, list[str]]:
    """``{scenario: [alternative, ...]}``, lowest rank first (the last one wins).  A database without scenarios is
    read as one pseudo-scenario of all alternatives (:data:`NO_SCENARIO`)."""
    scenarios: dict[str, list[tuple[int, str]]] = {s["name"]: [] for s in db.get_items("scenario")}
    for sa in db.get_items("scenario_alternative"):
        scenarios.setdefault(sa["scenario_name"], []).append((sa["rank"], sa["alternative_name"]))
    if not scenarios:
        return {NO_SCENARIO: [a["name"] for a in db.get_items("alternative")]}
    return {s: [alt for _rank, alt in sorted(rows)] for s, rows in scenarios.items()}


def winning_alternative(alternatives, by_alt):
    """The highest-ranked alternative of *alternatives* (lowest rank first) that *by_alt* holds, else ``None``."""
    for alternative in reversed(alternatives):
        if alternative in by_alt:
            return alternative
    return None


def winning_value(alternatives, by_alt: dict, default=None):
    """The value of :func:`winning_alternative` in *by_alt* ``{alternative: value}``, else *default*."""
    alternative = winning_alternative(alternatives, by_alt)
    return by_alt[alternative] if alternative is not None else default


def keyed_winner(alternatives, table, key):
    """:func:`winning_alternative` of *key* in a table keyed ``(key, alternative)``."""
    for alternative in reversed(alternatives):
        if (key, alternative) in table:
            return alternative
    return None


def entity_activity(db, entity_class: str) -> tuple[bool, dict[tuple, dict[str, bool]]]:
    """``(active_by_default, {entity_byname: {alternative: active}})`` of *entity_class*, read once (an absent class:
    active by default, no rows)."""
    klass = db.get_item("entity_class", name=entity_class)
    by_default = bool(klass["active_by_default"]) if klass else True
    rows: dict[tuple, dict[str, bool]] = {}
    for ea in db.get_items("entity_alternative", entity_class_name=entity_class):
        rows.setdefault(tuple(ea["entity_byname"]), {})[ea["alternative_name"]] = bool(ea["active"])
    return by_default, rows


def inactive_in_scenarios(db, entity_class: str, entities, scenarios) -> frozenset:
    """``{(scenario, entity)}``: the *entities* of *entity_class* switched off in a scenario (the ``entity_alternative``
    of the highest alternative that has one, else the class's ``active_by_default``).  An entity is its byname, or its
    name in a one-dimensional class."""
    by_default, rows = entity_activity(db, entity_class)
    return frozenset((s, entity) for s, alts in scenarios.items() for entity in entities
                     if not winning_value(alts, rows.get(entity if isinstance(entity, tuple) else (entity,), {}),
                                          by_default))


def scenarios_text(names) -> str:
    """``scenario S`` / ``scenarios S1, S2`` / ``the database`` (it has no scenarios: :data:`NO_SCENARIO`)."""
    names = list(names)
    if names == [NO_SCENARIO]:
        return "the database"
    return f"scenario{'s' if len(names) > 1 else ''} {', '.join(names)}"


@dataclass(frozen=True)
class ScenarioWritePlan:
    """What :func:`plan_scenario_writes` decided: *writes* ``{alternative: value}`` (rows that differ from the current
    ones), *unmet* ``{scenario: (alternative, value)}``: the wanted scenarios the writes do not give their value."""
    writes: dict
    unmet: dict


def plan_scenario_writes(scenarios, wanted, *, current=None, fallback=None, ignored=()) -> ScenarioWritePlan:
    """Where to write one target (an entity's parameter) so that each scenario reads what it read before.  Pure.

    *scenarios* ``{scenario: [alternative, ...]}`` lowest rank first; *wanted* ``{scenario: (alternative, value)}``:
    the value the target must resolve to in the scenario, written in that alternative of it (the highest-ranked of
    the alternatives that decided the old value there); *current* ``{alternative: value}``: the target's rows that
    stay; *fallback* ``{alternative: value}``: written where no scenario asks for a write, or where the asks disagree;
    a scenario neither wanted nor in *ignored* must resolve as it does on *current*.

    Every agreed ask and every fallback is a write; a write that becomes the winner of a scenario that must keep its
    value and changes it is dropped, until no write does (a write that was asked for and dropped leaves its scenarios
    unmet).  *unmet* names the wanted scenarios that do not resolve to their value: the caller reports them."""
    current = dict(current or {})
    asks: dict[str, list] = {}
    for alternative, value in wanted.values():
        asks.setdefault(alternative, []).append(value)
    writes = {alternative: values[0] for alternative, values in asks.items()
              if all(_same(v, values[0]) for v in values)}
    for alternative, value in (fallback or {}).items():
        writes.setdefault(alternative, value)

    def resolved(alternatives, table):
        return winning_value(alternatives, table, _UNSET)

    keep = {s: resolved(alts, current) for s, alts in scenarios.items() if s not in wanted and s not in ignored}
    while True:
        table = {**current, **writes}
        dropped = set()
        for s, before in keep.items():
            winner = winning_alternative(scenarios[s], table)
            if winner in writes and not _same(table[winner], before):
                dropped.add(winner)
        if not dropped:
            break
        for alternative in dropped:
            del writes[alternative]
    table = {**current, **writes}
    unmet = {s: ask for s, ask in sorted(wanted.items()) if not _same(resolved(scenarios[s], table), ask[1])}
    return ScenarioWritePlan(
        writes={a: v for a, v in sorted(writes.items()) if not (a in current and _same(current[a], v))},
        unmet=unmet)


def add_floor_alternative(db, name: str, description: str, *, empty_scenarios: bool = False, only=None) -> None:
    """The alternative *name* at one rank below the lowest of every scenario that has alternatives (a scenario that
    already has it is left as it is): values written there are what a scenario reads where none of its own
    alternatives has a value, in every scenario.  *empty_scenarios*: a scenario without alternatives gets it at rank
    1 too (it read the definition defaults that the floor keeps).  *only*: these scenarios instead of every one.  No
    commit."""
    db.add_update_item("alternative", name=name, description=description)
    lowest: dict[str, int] = {s["name"]: 2 for s in db.find_scenarios()} if empty_scenarios else {}
    holding = set()
    for sa in db.find_scenario_alternatives():
        lowest[sa["scenario_name"]] = min(lowest.get(sa["scenario_name"], sa["rank"]), sa["rank"])
        if sa["alternative_name"] == name:
            holding.add(sa["scenario_name"])
    for scenario, rank in sorted(lowest.items()):
        if scenario not in holding and (only is None or scenario in only):
            db.add_update_item("scenario_alternative", scenario_name=scenario, alternative_name=name, rank=rank - 1)


# --- a default that a step changes (or puts back) where scenarios relied on what a run read until then --------------

def scenarios_or_all(db) -> dict[str, list[str]]:
    """:func:`scenario_alternatives` without the scenarios that hold no alternative (they run nothing); all alternatives
    as :data:`NO_SCENARIO` when none is left."""
    scenarios = {s: alts for s, alts in scenario_alternatives(db).items() if alts}
    return scenarios or {NO_SCENARIO: [a["name"] for a in db.get_items("alternative")]}


def former_default_homes(held, scenarios: dict[str, list[str]], absent=()) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Where the former default of one entity goes, so that every scenario reads what it read: ``(alternatives,
    scenarios that none of them can serve)``.  Pure.

    *held*: the alternatives with a value of the entity; *scenarios* ``{scenario: [alternative, ...]}``, lowest rank
    first; *absent*: the scenarios whose model does not have the entity (they read nothing).  A scenario without a value
    needs one in an alternative of its own.  An alternative is fit when it ranks below the value read in each scenario
    that has both.  The fit alternative that serves the most scenarios is taken first (then the lowest rank), until all
    are served or none is left."""
    present = {s: alts for s, alts in scenarios.items() if s not in absent}
    read = {s: winning_alternative(alts, held) for s, alts in present.items()}
    left = [s for s in present if read[s] is None]
    valued = [(alts, alts.index(read[s])) for s, alts in present.items() if read[s] is not None]
    candidates = [a for a in dict.fromkeys(a for s in left for a in present[s])
                  if all(a not in alts or alts.index(a) < at for alts, at in valued)]
    homes = []
    while left and (best := max(candidates, key=lambda a: sum(a in present[s] for s in left), default=None)) is not None:
        served = [s for s in left if best in present[s]]
        if not served:
            break
        homes.append(best)
        left = [s for s in left if s not in served]
    return tuple(homes), tuple(left)


def scenarios_without(db, entity_class: str, bynames, scenarios) -> dict[tuple, frozenset]:
    """``{byname: scenarios}`` whose model does not have the entity of *entity_class*: it, or one of the entities it
    joins, is switched off there (:func:`inactive_in_scenarios`)."""
    bynames = sorted(bynames)
    off: dict[tuple, set] = {byname: set() for byname in bynames}
    for scenario, byname in inactive_in_scenarios(db, entity_class, bynames, scenarios):
        off[byname].add(scenario)
    dimensions = db.item(db.mapped_table("entity_class"), name=entity_class)["dimension_name_list"] or ()
    for at, dimension in enumerate(dimensions):
        inactive: dict[str, set] = {}
        for scenario, name in inactive_in_scenarios(db, dimension, {byname[at] for byname in bynames}, scenarios):
            inactive.setdefault(name, set()).add(scenario)
        for byname in bynames:
            off[byname] |= inactive.get(byname[at], set())
    return {byname: frozenset(names) for byname, names in off.items()}


def scenarios_on_the_default(db, cls: str, name: str) -> dict[tuple, tuple[str, ...]]:
    """``{byname: scenarios}``: the scenarios that have the entity of *cls* in their model and read no value of *name* (a
    null row reads as no value).  An entity without a row that no scenario has in its model: every scenario.  The
    entities that rely on the default in no scenario are left out."""
    scenarios = scenarios_or_all(db)
    rows: dict[tuple, dict[str, object]] = {}
    for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name):
        rows.setdefault(tuple(pv["entity_byname"]), {})[pv["alternative_name"]] = pv["parsed_value"]
    without = scenarios_without(db, cls, {tuple(e["entity_byname"]) for e in db.find_entities(entity_class_name=cls)},
                                scenarios)
    out = {}
    for byname, absent in without.items():
        held = rows.get(byname, {})
        relying = tuple(s for s, alts in scenarios.items() if s not in absent and winning_value(alts, held) is None)
        if relying or not held and len(absent) == len(scenarios):
            out[byname] = relying or tuple(scenarios)
    return out


def write_former_default(db, cls: str, name: str, old, version: int) -> str:
    """:func:`place_former_default` for the upgrade to data version *version*: *old* is what a run read until then, and
    the new alternative is ``former_defaults_from_v<version>_migration``.  Returns how many were written in which
    alternatives, as text (``""``: none).  No commit."""
    written: dict[str, int] = {}
    for _byname, alternative in place_former_default(
            db, cls, name, old, f"former_defaults_from_v{version}_migration",
            f"Made by the upgrade to data version {version}: former defaults that these scenarios relied on.  At their "
            "lowest rank, so a value in any other alternative wins."):
        written[alternative] = written.get(alternative, 0) + 1
    return ", ".join(f"{n} in alternative {a}" for a, n in sorted(written.items()))


def place_former_default(db, cls: str, name: str, old, floor: str = "", description: str = "", *,
                         home: Callable[[], str] | None = None, skip=frozenset()) -> list[tuple[tuple, str]]:
    """Write *old* for the entities of *cls* that a scenario has in its model and reads without a value of *name*.  A
    null row reads as no value, so it gets *old* where it stands.  The other entities get it in
    :func:`former_default_homes`; the scenarios that no alternative of theirs can serve get the new alternative *floor*
    (*description*) at their lowest rank.  An entity without any value that no scenario has in its model gets *old* too,
    where an alternative can hold it.

    *home* (called when a value is to be written) gives one alternative that is the lowest of every scenario: the
    entities get *old* there and nowhere else (but for the null rows).  *skip*: the bynames that get nothing.  Returns
    ``[(byname, alternative)]`` of the values written.  No commit."""
    scenarios = scenarios_or_all(db)
    value, type_ = to_database(old)
    held: dict[tuple, set[str]] = {}
    written: list[tuple[tuple, str]] = []
    for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name):
        byname = tuple(pv["entity_byname"])
        held.setdefault(byname, set()).add(pv["alternative_name"])
        if pv["parsed_value"] is None and byname not in skip:
            db.update_parameter_value(id=pv["id"], value=value, type=type_)
            written.append((byname, pv["alternative_name"]))
    # A set: a file from before the SpineDB entity schema can hold two entities of the same members, with one value key.
    bynames = {tuple(e["entity_byname"]) for e in db.find_entities(entity_class_name=cls)}
    without = scenarios_without(db, cls, bynames, scenarios)
    plans: dict[tuple, tuple] = {}
    for byname in sorted(bynames - set(skip)):
        key = (frozenset(held.get(byname, ())), without[byname])
        if key not in plans:
            homes, left = former_default_homes(key[0], scenarios, key[1])
            if not homes and not left and not key[0]:  # in no scenario's model, and no value at all
                homes, left = former_default_homes(key[0], scenarios)
                left = left if home is not None else ()
            plans[key] = (homes, left)
        homes, left = plans[key]
        if home is not None:
            homes = (home(),) if homes or left else ()
        elif left:
            add_floor_alternative(db, floor, description, only=left)
            # An earlier default can have put it into a scenario already: then it can be among the homes.
            homes = tuple(dict.fromkeys((*homes, floor)))
        for alternative in homes:
            db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=name,
                                   alternative_name=alternative, value=value, type=type_)
            written.append((byname, alternative))
    return written


def lowest_alternative(db, name: str, description: str) -> str:
    """The alternative that is the lowest of every scenario, so that a value in it is what a scenario reads where none of
    its other alternatives has one: an existing one, else the new alternative *name* (``<name>_2``, ... when it is
    taken), which :func:`add_floor_alternative` puts into every scenario.  No commit."""
    lowest = {alternatives[0] for alternatives in scenarios_or_all(db).values() if alternatives}
    if len(lowest) == 1:
        return lowest.pop()
    taken = {a["name"] for a in db.get_items("alternative")}
    free = name
    n = 1
    while free in taken:
        n += 1
        free = f"{name}_{n}"
    add_floor_alternative(db, free, description)
    return free
