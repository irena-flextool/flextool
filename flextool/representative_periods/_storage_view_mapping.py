"""The storage view (:mod:`flextool.engine.input._storage_view`) of a database mapping, for the representative-period
tools; a run's own input has its storages from :func:`~flextool.engine.input._storage_step.with_storages`.
"""
from __future__ import annotations

from spinedb_api import DatabaseMapping

from flextool.engine.input._spinedb_reader import SpineDbReader
from flextool.engine.input._storage_view import (
    HOLDING_PARAMETERS,
    PROFILE_CLASS,
    PROFILE_TARGET,
    STORAGE_FLOW_GROUP_CLASS,
    STORAGE_RESERVE_CLASS,
    StorageView,
    build_storage_view,
    held_storages,
)
from flextool.input_data.spine import stored_value


def storage_view_of(db: DatabaseMapping) -> StorageView:
    """The view of the storages of the scenario-filtered *db*, with warning W-0313 for a storage without an active node
    and the other warnings of ``build_storage_view``; an input error raises :class:`FlexToolConfigError`."""
    if not db.find_entity_classes(name="storage"):
        return StorageView()
    storages = [e["name"] for e in db.find_entities(entity_class_name="storage")]
    defs = {(d["entity_class_name"], d["name"]): d for d in db.find_parameter_definitions()}

    def default(cls: str, name: str):
        d = defs.get((cls, name))
        return None if d is None else d["parsed_value"] if d["default_value"] is not None else None

    # The values by (class, parameter), from one read of the mapping (a filtered find would query the database
    # again for each parameter).  Without a storage there is nothing to read them for.
    by_parameter: dict[tuple[str, str], list] = {}
    for pv in (db.find_parameter_values() if storages else ()):
        by_parameter.setdefault((pv["entity_class_name"], pv["parameter_definition_name"]), []).append(pv)

    def values(cls: str, name: str) -> list[tuple[tuple[str, ...], object]]:
        """``(entity, value)`` of the parameter, each value in the form of a run's input."""
        return [(tuple(pv["entity_byname"]), stored_value(pv["value"], pv["type"], {})[0])
                for pv in by_parameter.get((cls, name), [])]

    node_items = {e["name"]: e for e in db.find_entities(entity_class_name="node")}
    node_types = {name: str(default("node", "node_type")) for name in node_items}
    node_types.update({byname[0]: str(value) for byname, value in values("node", "node_type")})
    method_default = default("storage", "storage_method")
    methods = {name: str(method_default) for name in storages if method_default is not None}
    methods.update({byname[0]: str(value) for byname, value in values("storage", "storage_method")})
    explicit = {name: {byname[0]: value for byname, value in values("storage", name)}
                for cls, name in defs if cls == "storage"}
    user_names = {e["name"] for cls in ("node", "unit", "connection") for e in db.find_entities(
        entity_class_name=cls)}
    # The storage__profile links with their resolved target and method (the view decides where each one goes).
    profiles = ([tuple(e["entity_byname"]) for e in db.find_entities(entity_class_name=PROFILE_CLASS[0])]
                if db.find_entity_classes(name=PROFILE_CLASS[0]) else [])

    def resolved(name: str) -> dict[tuple, str]:
        given = dict(values(PROFILE_CLASS[0], name))
        return {link: str(given.get(link) or default(PROFILE_CLASS[0], name)) for link in profiles}

    targets, profile_methods = resolved(PROFILE_TARGET), resolved("profile_method")
    return build_storage_view(
        storages=storages,
        links=[tuple(e["entity_byname"]) for e in db.find_entities(entity_class_name="storage__node")],
        methods=methods, node_types=node_types,
        unit_sizes=explicit.get("unit_size_energy", {}),
        label_paths={name: {storage: tuple(SpineDbReader._index_name_path(value)) for storage, value in by.items()}
                     for name, by in explicit.items()},
        values=explicit, defaults={name: default("storage", name) for cls, name in defs if cls == "storage"},
        entity_names=user_names,
        node_units={byname[0]: value for byname, value in values("node", "unit_of_measure")},
        profile_links={link: (targets[link], profile_methods[link]) for link in profiles},
        reserve_links=[tuple(e["entity_byname"]) for e in db.find_entities(entity_class_name=STORAGE_RESERVE_CLASS)]
        if db.find_entity_classes(name=STORAGE_RESERVE_CLASS) else [],
        flow_group_links=[tuple(e["entity_byname"]) for e in db.find_entities(
            entity_class_name=STORAGE_FLOW_GROUP_CLASS)] if db.find_entity_classes(name=STORAGE_FLOW_GROUP_CLASS)
        else [],
        held=held_storages(
            [tuple(e["entity_byname"]) for e in db.find_entities(entity_class_name="group__storage")]
            if db.find_entity_classes(name="group__storage") else [],
            {byname[0] for name in HOLDING_PARAMETERS for byname, value in values("group", name)
             if value is not None}),
        warn=True)
