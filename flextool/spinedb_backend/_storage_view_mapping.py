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
    EXPLICIT_ONLY,
    GROUP_STORAGE_NODE,
    NODE_PARAMETERS,
    PROFILE_CLASS,
    StorageView,
    build_storage_view,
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

        def values(cls: str, name: str) -> list:
            return list(db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name)) \
                if (cls, name) in defs else []

        node_items = {e["name"]: e for e in db.find_entities(entity_class_name="node")}
        node_types = {name: str(default("node", "node_type") or "balance") for name in node_items}
        node_types.update({pv["entity_byname"][0]: str(pv["parsed_value"]) for pv in values("node", "node_type")})
        method_default = default("storage", "storage_method")
        methods = {name: str(method_default) for name in storages if method_default is not None}
        methods.update({pv["entity_byname"][0]: str(pv["parsed_value"])
                        for pv in values("storage", "storage_method")})
        view = build_storage_view(
            storages=storages,
            links=[tuple(e["entity_byname"]) for e in db.find_entities(entity_class_name="storage__node")],
            methods=methods, node_types=node_types,
            unit_sizes={pv["entity_byname"][0]: pv["parsed_value"] for pv in values("storage", "unit_size_energy")},
            label_paths={name: {pv["entity_byname"][0]: tuple(SpineDbReader._index_name_path(pv["parsed_value"]))
                                for pv in values("storage", name)}
                         for cls, name in defs if cls == "storage"},
            warn=True)
        node_of = view.node_of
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
                self._values.append(self._value("node", (node,), n_name, pv, node_items[node]["id"]))
        # node_type storage on the storages' nodes.
        if ("node", "node_type") in defs:
            alternatives = {pv["entity_byname"][0]: pv["alternative_name"] for pv in values("node", "node_type")}
            raw, typ = to_database("storage")
            for node in sorted(set(node_of.values())):
                self._replaced.add(("node", (node,), "node_type"))
                self._values.append(_Item(
                    entity_class_name="node", entity_byname=(node,), entity_name=node,
                    entity_id=node_items[node]["id"], parameter_definition_name="node_type",
                    parameter_definition_id=defs[("node", "node_type")]["id"],
                    alternative_name=alternatives.get(node), value=raw, type=typ, parsed_value="storage",
                    id=("storage_view", "node_type", node)))
        # The profile links and the group memberships, as classes of their own.
        for src, dst in (PROFILE_CLASS, ("group__storage", GROUP_STORAGE_NODE)):
            if not db.find_entity_classes(name=src):
                continue
            renamed: dict[tuple, tuple] = {}
            for ent in db.find_entities(entity_class_name=src):
                a, b = ent["entity_byname"]
                byname = ((node_of[a], b) if a in node_of else None) if src == PROFILE_CLASS[0] else \
                    ((a, node_of[b]) if b in node_of else None)
                if byname is None:
                    continue
                renamed[tuple(ent["entity_byname"])] = byname
                self._entities.append(_Item(id=("storage_view", dst, byname), name="__".join(byname),
                                            entity_class_name=dst, entity_byname=byname,
                                            element_name_list=byname))
            for (cls, name), spdef in defs.items():
                if cls != src:
                    continue
                self._definitions.append(_Item({k: spdef[k] for k in (
                    "default_value", "default_type", "parsed_value", "parameter_value_list_name", "list_value_id",
                    "description", "parameter_type_list")}, id=("storage_view", dst, name), entity_class_name=dst,
                    name=name))
                for pv in values(src, name):
                    byname = renamed.get(tuple(pv["entity_byname"]))
                    if byname is not None:
                        self._values.append(self._value(dst, byname, name, pv, ("storage_view", dst, byname)))
        return view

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
