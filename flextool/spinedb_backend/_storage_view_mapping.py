"""The storage view (:mod:`flextool.engine.input._storage_view`) on the input-derivation route.

:class:`StorageViewMapping` wraps the scenario-filtered ``DatabaseMapping`` that ``input_derivation.run`` hands to
the :class:`~flextool.spinedb_backend.SpineDBBackend` and to the validators.  ``find_entities``,
``find_parameter_values`` and ``find_parameter_definitions`` also return the node vocabulary the view projects the
storages into; every other attribute is the mapping's own.  The projected items are plain mappings with the fields
the readers use (and a ``mapped_item`` for the backend's parsed-value eviction).
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from spinedb_api import to_database

from flextool.engine.input._spinedb_reader import SpineDbReader
from flextool.engine.input._storage_view import (
    CONNECTION_FLOW_GROUP_CLASS,
    CONNECTION_PROFILE_SINK,
    CONNECTION_RESERVE_CLASS,
    EXPLICIT_ONLY,
    GROUP_FOLLOW_NODE,
    GROUP_STORAGE_NODE,
    HOLDING_PARAMETERS,
    NODE_PARAMETERS,
    PROFILE_CLASS,
    PROFILE_FEES,
    PROFILE_TARGET,
    STORAGE_FLOW_GROUP_CLASS,
    STORAGE_RESERVE_CLASS,
    STORAGE_STATE_NODE,
    StorageView,
    build_storage_view,
    fee_to_state_unit,
    held_storages,
    to_state_unit,
)


class _Item(dict):
    """A projected item: a dict with a ``mapped_item`` whose cached parse the backend may drop (a no-op here)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.mapped_item = SimpleNamespace(_parsed_value=None)


def is_projected(item) -> bool:
    """Whether *item* is one the storage view projected (a node row of a storage's value), not the database's own.
    A check that reads both the ``storage`` rows and the node rows reports such an item already under its storage."""
    return isinstance(item, _Item)


def _matches(item, kwargs: dict) -> bool:
    return all(item.get(k) == v for k, v in kwargs.items())


class StorageViewMapping:
    """A ``DatabaseMapping`` proxy that adds the storage view's node vocabulary (see the module docstring).

    The view is built once from the wrapped mapping, with warning W-0313 for a storage without an active node; an
    input error raises :class:`FlexToolConfigError` from the constructor."""

    def __init__(self, db) -> None:
        self._db = db
        self._entities: list[_Item] = []
        self._values: list[_Item] = []
        self._definitions: list[_Item] = []
        #: ``(class, entity_byname, parameter)`` of the wrapped values the projection replaces.
        self._replaced: set[tuple[str, tuple, str]] = set()
        self.storage_view = self._project()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._db, name)

    # -- the projection -------------------------------------------------------------------------------------------

    def _project(self) -> StorageView:
        db = self._db
        if not db.find_entity_classes(name="storage"):
            return StorageView()
        storages = [e["name"] for e in db.find_entities(entity_class_name="storage")]
        defs = {(d["entity_class_name"], d["name"]): d for d in db.find_parameter_definitions()}

        def default(cls: str, name: str):
            d = defs.get((cls, name))
            return None if d is None else d["parsed_value"] if d["default_value"] is not None else None

        # The values by (class, parameter), from one read of the mapping (a filtered find would query the database
        # again for each parameter; the backend reads all values next anyway).  Without a storage the view projects
        # only the definitions, so it reads no value.
        by_parameter: dict[tuple[str, str], list] = {}
        for pv in (db.find_parameter_values() if storages else ()):
            by_parameter.setdefault((pv["entity_class_name"], pv["parameter_definition_name"]), []).append(pv)

        def values(cls: str, name: str) -> list:
            return by_parameter.get((cls, name), [])

        node_items = {e["name"]: e for e in db.find_entities(entity_class_name="node")}
        node_types = {name: str(default("node", "node_type") or "balance") for name in node_items}
        node_types.update({pv["entity_byname"][0]: str(pv["parsed_value"]) for pv in values("node", "node_type")})
        method_default = default("storage", "storage_method")
        methods = {name: str(method_default) for name in storages if method_default is not None}
        methods.update({pv["entity_byname"][0]: str(pv["parsed_value"])
                        for pv in values("storage", "storage_method")})
        explicit = {name: {pv["entity_byname"][0]: pv["parsed_value"] for pv in values("storage", name)}
                    for cls, name in defs if cls == "storage"}
        user_names = {e["name"] for cls in ("node", "unit", "connection") for e in db.find_entities(
            entity_class_name=cls)}
        # The storage__profile links with their resolved target and method (the view decides where each one goes).
        profiles = ([tuple(e["entity_byname"]) for e in db.find_entities(entity_class_name=PROFILE_CLASS[0])]
                    if db.find_entity_classes(name=PROFILE_CLASS[0]) else [])

        def resolved(name: str, fallback: str) -> dict[tuple, str]:
            given = {tuple(pv["entity_byname"]): pv["parsed_value"] for pv in values(PROFILE_CLASS[0], name)}
            return {link: str(given.get(link, default(PROFILE_CLASS[0], name)) or fallback) for link in profiles}

        targets, profile_methods = resolved(PROFILE_TARGET, "state"), resolved("profile_method", "none")
        view = build_storage_view(
            storages=storages,
            links=[tuple(e["entity_byname"]) for e in db.find_entities(entity_class_name="storage__node")],
            methods=methods, node_types=node_types,
            unit_sizes=explicit.get("unit_size_energy", {}),
            label_paths={name: {pv["entity_byname"][0]: tuple(SpineDbReader._index_name_path(pv["parsed_value"]))
                                for pv in values("storage", name)}
                         for cls, name in defs if cls == "storage"},
            values=explicit, defaults={name: default("storage", name) for cls, name in defs if cls == "storage"},
            entity_names=user_names,
            node_units={pv["entity_byname"][0]: pv["parsed_value"] for pv in values("node", "unit_of_measure")},
            profile_links={link: (targets[link], profile_methods[link]) for link in profiles},
            reserve_links=[tuple(e["entity_byname"]) for e in db.find_entities(entity_class_name=STORAGE_RESERVE_CLASS)]
            if db.find_entity_classes(name=STORAGE_RESERVE_CLASS) else [],
            flow_group_links=[tuple(e["entity_byname"]) for e in db.find_entities(
                entity_class_name=STORAGE_FLOW_GROUP_CLASS)] if db.find_entity_classes(name=STORAGE_FLOW_GROUP_CLASS)
            else [],
            held=held_storages(
                [tuple(e["entity_byname"]) for e in db.find_entities(entity_class_name="group__storage")]
                if db.find_entity_classes(name="group__storage") else [],
                {pv["entity_byname"][0] for name in HOLDING_PARAMETERS for pv in values("group", name)
                 if pv["parsed_value"] is not None}),
            warn=True)
        # The internal entities of the built-in storages, with their own values.
        node_ids = {name: item["id"] for name, item in node_items.items()}
        for part in view.built_in.values():
            node_ids[part.state] = ("storage_view", "node", part.state)
            for cls, byname in (("node", (part.state,)), *part.entities):
                self._entities.append(_Item(id=("storage_view", cls, byname), name="__".join(byname),
                                            entity_class_name=cls, entity_byname=byname, element_name_list=byname
                                            if len(byname) > 1 else ()))
            for cls, byname, name, value in part.values:
                self._values.append(self._new_value(defs, cls, byname, name, value, ("storage_view", cls, byname)))
            for name, value in part.node_values.items():
                self._values.append(self._new_value(defs, "node", (part.state,), name, value, node_ids[part.state]))
        # A built-in storage's state node in the groups of its node, for the structural group roles only.
        states_of: dict[str, list[str]] = {}
        for part in view.built_in.values():
            states_of.setdefault(part.node, []).append(part.state)
        if states_of and db.find_entity_classes(name="group__node"):
            follow = sorted({(ent["entity_byname"][0], state) for ent in db.find_entities(entity_class_name="group__node")
                             if ent["entity_byname"][1] in states_of for state in states_of[ent["entity_byname"][1]]})
            for byname in follow:
                self._entities.append(_Item(id=("storage_view", GROUP_FOLLOW_NODE, byname), name="__".join(byname),
                                            entity_class_name=GROUP_FOLLOW_NODE, entity_byname=byname,
                                            element_name_list=byname))
        node_of = view.state_node_of()
        # The node that holds each storage's state (the emit route names a built-in storage by it, D16).
        for byname in sorted(node_of.items()):
            self._entities.append(_Item(id=("storage_view", STORAGE_STATE_NODE, byname), name="__".join(byname),
                                        entity_class_name=STORAGE_STATE_NODE, entity_byname=byname,
                                        element_name_list=byname))
        # The storage parameters, on the node.
        for s_name, n_name in NODE_PARAMETERS.items():
            spdef = defs.get(("storage", s_name))
            if spdef is None:
                continue
            keep_default = n_name not in EXPLICIT_ONLY
            self._definitions.append(_Item(
                id=("storage_view", "node", n_name), entity_class_name="node", name=n_name,
                default_value=spdef["default_value"] if keep_default else None,
                default_type=spdef["default_type"] if keep_default else None,
                parsed_value=spdef["parsed_value"] if keep_default else None,
                parameter_value_list_name=spdef["parameter_value_list_name"],
                list_value_id=spdef["list_value_id"] if keep_default else None,
                description=spdef["description"], parameter_type_list=spdef["parameter_type_list"]))
            for pv in values("storage", s_name):
                node = node_of.get(pv["entity_byname"][0])
                if node is None:
                    continue
                part = view.built_in.get(pv["entity_byname"][0])
                converted = (pv["parsed_value"] if part is None else
                             to_state_unit(s_name, pv["parsed_value"], part.state_conversion))
                self._values.append(self._value("node", (node,), n_name, pv, node_ids[node])
                                    if converted is pv["parsed_value"]
                                    else self._new_value(defs, "node", (node,), n_name, converted, node_ids[node]))
        # node_type storage on the storages' nodes.
        if ("node", "node_type") in defs:
            alternatives = {pv["entity_byname"][0]: pv["alternative_name"] for pv in values("node", "node_type")}
            raw, typ = to_database("storage")
            for node in sorted(set(node_of.values())):
                self._replaced.add(("node", (node,), "node_type"))
                self._values.append(_Item(
                    entity_class_name="node", entity_byname=(node,), entity_name=node,
                    entity_id=node_ids[node], parameter_definition_name="node_type",
                    parameter_definition_id=defs[("node", "node_type")]["id"],
                    alternative_name=alternatives.get(node), value=raw, type=typ, parsed_value="storage",
                    id=("storage_view", "node_type", node)))
        # A charge or discharge profile on the internal connection with its resolved profile_method, and the
        # arc it is kept to (connection__profile_sink).
        for link in profiles:
            cls, byname, method, sink = view.profile_links.get(link, (PROFILE_CLASS[1], None, None, None))
            if cls == PROFILE_CLASS[1]:
                continue
            self._entities.append(_Item(id=("storage_view", cls, byname), name="__".join(byname),
                                        entity_class_name=cls, entity_byname=byname, element_name_list=byname))
            self._values.append(self._new_value(defs, cls, byname, "profile_method", method,
                                                ("storage_view", cls, byname)))
            part = view.built_in.get(link[0])
            # A built-in storage's charge arc ends in its state node, which is in the node's unit.
            conversion = part.state_conversion if part is not None and sink == part.state else 1.0
            for name in PROFILE_FEES:
                for pv in values(PROFILE_CLASS[0], name):
                    if tuple(pv["entity_byname"]) == tuple(link):
                        self._values.append(self._new_value(defs, cls, byname, name,
                                                            fee_to_state_unit(pv["parsed_value"], conversion),
                                                            ("storage_view", cls, byname)))
            if sink is not None:
                sunk = (byname[0], sink, byname[1])
                self._entities.append(_Item(id=("storage_view", CONNECTION_PROFILE_SINK, sunk), name="__".join(sunk),
                                            entity_class_name=CONNECTION_PROFILE_SINK, entity_byname=sunk,
                                            element_name_list=sunk))
        # The reserve links, on the internal connection (the storage's explicit values; the classes' defaults are
        # the same).
        target = CONNECTION_RESERVE_CLASS
        for byname in view.reserve_links.values():
            self._entities.append(_Item(id=("storage_view", target, byname), name="__".join(byname),
                                        entity_class_name=target, entity_byname=byname, element_name_list=byname))
        for (cls, name) in [key for key in defs if key[0] == STORAGE_RESERVE_CLASS]:
            for pv in values(cls, name):
                byname = view.reserve_links.get(tuple(pv["entity_byname"]))
                if byname is not None:
                    self._values.append(self._new_value(defs, target, byname, name, pv["parsed_value"],
                                                        ("storage_view", target, byname)))
        # The flow-group memberships, on the internal connection at the storage's node (the class has no parameters).
        for byname in view.flow_group_links.values():
            self._entities.append(_Item(id=("storage_view", CONNECTION_FLOW_GROUP_CLASS, byname),
                                        name="__".join(byname), entity_class_name=CONNECTION_FLOW_GROUP_CLASS,
                                        entity_byname=byname, element_name_list=byname))
        # The state profile links and the group memberships, as classes of their own.
        for src, dst in (PROFILE_CLASS, ("group__storage", GROUP_STORAGE_NODE)):
            if not db.find_entity_classes(name=src):
                continue
            renamed: dict[tuple, tuple] = {}
            for ent in db.find_entities(entity_class_name=src):
                a, b = ent["entity_byname"]
                if src == PROFILE_CLASS[0]:
                    link = view.profile_links.get((a, b))
                    byname = link[1] if link is not None and link[0] == PROFILE_CLASS[1] else None
                else:
                    byname = (a, node_of[b]) if b in node_of else None
                if byname is None:
                    continue
                renamed[tuple(ent["entity_byname"])] = byname
                self._entities.append(_Item(id=("storage_view", dst, byname), name="__".join(byname),
                                            entity_class_name=dst, entity_byname=byname,
                                            element_name_list=byname))
            for (cls, name), spdef in defs.items():
                if cls != src or name == PROFILE_TARGET:
                    continue
                self._definitions.append(_Item({k: spdef[k] for k in (
                    "default_value", "default_type", "parsed_value", "parameter_value_list_name", "list_value_id",
                    "description", "parameter_type_list")}, id=("storage_view", dst, name), entity_class_name=dst,
                    name=name))
                for pv in values(src, name):
                    byname = renamed.get(tuple(pv["entity_byname"]))
                    if byname is None:
                        continue
                    item = self._value(dst, byname, name, pv, ("storage_view", dst, byname))
                    part = view.built_in.get(pv["entity_byname"][0]) if name in PROFILE_FEES else None
                    if part is not None and part.state_conversion != 1.0:
                        # A built-in storage's state is in the node's unit (fee_to_state_unit).
                        parsed = fee_to_state_unit(pv["parsed_value"], part.state_conversion)
                        raw, typ = to_database(parsed)
                        item.update(value=raw, type=typ, parsed_value=parsed)
                    self._values.append(item)
        return view

    def _new_value(self, defs: dict, cls: str, byname: tuple, name: str, parsed, entity_id) -> _Item:
        """A projected value item of a value the view computed (*parsed*), in the scenario's alternative."""
        if (cls, name) in defs:
            pdef_id = defs[(cls, name)]["id"]
        elif cls == "node" and name in NODE_PARAMETERS.values():
            pdef_id = ("storage_view", "node", name)  # a definition the view projects (below)
        else:
            raise KeyError(f"the storage view writes {cls}.{name}, which the database does not define")
        raw, typ = to_database(parsed)
        return _Item(entity_class_name=cls, entity_byname=byname, entity_name="__".join(byname),
                     entity_id=entity_id, parameter_definition_name=name,
                     parameter_definition_id=pdef_id,
                     alternative_name=None, value=raw, type=typ,
                     parsed_value=parsed, id=("storage_view", cls, byname, name))

    @staticmethod
    def _value(cls: str, byname: tuple, name: str, pv, entity_id) -> _Item:
        return _Item(entity_class_name=cls, entity_byname=byname, entity_name="__".join(byname),
                     entity_id=entity_id, parameter_definition_name=name,
                     parameter_definition_id=("storage_view", cls, name), alternative_name=pv["alternative_name"],
                     value=pv["value"], type=pv["type"], parsed_value=pv["parsed_value"],
                     id=("storage_view", cls, byname, name))

    # -- the reads ------------------------------------------------------------------------------------------------

    def find_entities(self, **kwargs) -> list:
        out = list(self._db.find_entities(**kwargs))
        return out + [e for e in self._entities if _matches(e, kwargs)]

    def find_parameter_values(self, **kwargs) -> list:
        out = list(self._db.find_parameter_values(**kwargs))
        if self._replaced:
            out = [pv for pv in out if (pv["entity_class_name"], tuple(pv["entity_byname"]),
                                        pv["parameter_definition_name"]) not in self._replaced]
        return out + [pv for pv in self._values if _matches(pv, kwargs)]

    def find_parameter_definitions(self, **kwargs) -> list:
        out = list(self._db.find_parameter_definitions(**kwargs))
        return out + [d for d in self._definitions if _matches(d, kwargs)]
