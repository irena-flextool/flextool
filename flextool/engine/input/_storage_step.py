"""The storage view as a step of the input object: :func:`with_storages`.

The rules are :mod:`._storage_view`'s (:func:`~._storage_view.build_storage_view`); here they are applied to the run's
:class:`~flextool.input_data.InputData`, which knows neither storages nor the engine: a step that carries an engine rule
lives in the engine, and makes the new object with :class:`~flextool.input_data.InputChange`.  The
representative-period tools, which read a database, get the same view from ``representative_periods._storage_view_mapping``.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from flextool.engine.input._input_steps import explicit_values, rows_of
from flextool.engine.input._storage_view import (
    BUILT_IN_ENGINE_PARAMETERS,
    CONNECTION_COEFF_SINK,
    CONNECTION_COST_SINK,
    CONNECTION_FLOW_GROUP_CLASS,
    CONNECTION_LIFECYCLE,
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
    STORAGE_COMBINED_LIMIT,
    STORAGE_FLOW_GROUP_CLASS,
    STORAGE_INTERNAL_ENTITY,
    STORAGE_RESERVE_CLASS,
    STORAGE_STATE_NODE,
    STORAGE_TIE,
    BuiltInStorage,
    StorageView,
    build_storage_view,
    fee_to_state_unit,
    held_storages,
    to_state_unit,
)
from flextool.input_data import InputChange, InputData

ByName = tuple[str, ...]

#: ``{(engine class, parameter): storage parameter}`` of the values that the internal connection and state node of a
#: built-in storage have from it.  The ``constraint_flow_coeff`` is one of two, by its node (:class:`_Sources`).
_STORED_AS: dict[tuple[str, str], str] = {
    **{engine: name for name, engine in BUILT_IN_ENGINE_PARAMETERS.items() if engine[0] != "connection__node"},
    ("connection", "existing"): "number_of_existing_storages",
    **{("connection", name): name for name in ("availability", "life_extension_years", *CONNECTION_LIFECYCLE)}}


def with_storages(data: InputData, *, warn: bool = False) -> tuple[InputData, StorageView]:
    """*data* with the ``storage`` class in the node vocabulary the engine reads, and the view it was made by.

    The node that holds each storage's state (its node for ``node_is_the_storage``, the internal state node of a
    built-in storage) gets ``node_type`` storage and, under its node names (:data:`~._storage_view.NODE_PARAMETERS`),
    the storage's parameter definitions (their defaults; :data:`~._storage_view.EXPLICIT_ONLY` without one) and
    values; a built-in storage's internal node and connection are added as entities with their own values;
    a ``flowGroup__storage`` link the internal connection's ``flowGroup__connection__node`` at the storage's node,
    a state ``storage__profile`` becomes the class ``node__profile`` and a charge or discharge one the internal
    connection's profile (with ``connection__profile_sink``), ``group__storage`` the class
    ``group__storage_node``; each storage's state node is the class ``storage__state_node``, its internal entities
    ``storage__internal_entity`` (read by the outputs), a built-in storage's state node in the groups of its node
    the class ``group__follow_node`` (read by the structural group roles), and a built-in storage's investment tie,
    combined limit, cost arcs and coefficient arcs the classes ``storage__tie``, ``storage__combined_limit``,
    ``connection__cost_sink`` and ``connection__coeff_sink`` (read by the model).

    A value that a storage parameter holds keeps its alternative, and that it is stored as a time series; one that the
    view works out is in no alternative.  The values keep their numbers and keys; a unit conversion and the square root
    of an efficiency make new numbers, under the same keys.  Raises the input errors of the storages.  *warn*: gives
    their warnings and notes too (:func:`~._storage_view.build_storage_view`); the input derivation does, once in a run,
    and no other reader of the same input."""
    view = _view_of(data, warn)
    change, source = InputChange(data), _Sources(data)
    for part in view.built_in.values():
        change.add_entity("node", (part.state,))
        for cls, byname in part.entities:
            change.add_entity(cls, byname)
        for cls, byname, name, value in part.values:
            change.add_value(cls, name, byname, value, *source(part, cls, byname, name))
    _storage_parameters(change, data, view, source)
    _profile_links(change, data, view)
    _reserve_links(change, data, view)
    # The flow-group memberships, on the internal connection at the storage's node (the class has no parameters).
    for elements in view.flow_group_links.values():
        change.add_entity(CONNECTION_FLOW_GROUP_CLASS, elements)
    _group_memberships(change, data, view)
    _internal_classes(change, data, view)
    return change.build(), view


class _Sources:
    """Where the values of the internal entities of the built-in storages of *data* come from."""

    def __init__(self, data: InputData) -> None:
        self._data = data
        self._known = set(_parameters(data, "storage"))
        self._of: dict[str, dict[ByName, tuple[str, str | None]]] = {}

    def __call__(self, part: BuiltInStorage, cls: str, byname: ByName, name: str) -> tuple[str | None, str | None]:
        """``(alternative, origin)`` of the storage's value that this value of *part* comes from; both ``None`` for a
        default and for a value that the view made."""
        stored = _STORED_AS.get((cls, name))
        if (cls, name) == ("connection__node", "constraint_flow_coeff"):
            stored = f"constraint_{'charge' if byname[1] == part.state else 'discharge'}_coeff"
        if stored not in self._known:
            return None, None
        if stored not in self._of:
            self._of[stored] = {
                storage: (table.alternative_names[table.alternative[row]], table.origin(row))
                for storage, value, table, row in rows_of(self._data, "storage", stored) if value is not None}
        return self._of[stored].get((part.storage,), (None, None))


def _parameters(data: InputData, cls: str) -> list[str]:
    return [name for of_class, name in data.definitions if of_class == cls]


def _move(change: InputChange, data: InputData, source: tuple[str, str], target: tuple[str, str],
          to: Mapping[ByName, ByName], convert: Callable[[ByName, Any], Any] | None = None) -> None:
    """Give each entity in *to* (``{entity of source: entity of target}``) the value of the *source* parameter as its
    *target* one: the same numbers, or those that *convert* ``(source entity, value)`` makes."""
    for byname, value, table, row in rows_of(data, *source):
        if byname not in to:
            continue
        converted = value if convert is None or value is None else convert(byname, value)
        if value is not None and converted is value:
            change.share_value(*target, to[byname], table, row)
        else:
            change.add_value(*target, to[byname], converted, table.alternative_names[table.alternative[row]],
                             table.origin(row))


def _view_of(data: InputData, warn: bool) -> StorageView:
    """The view of the active storages of *data*, with its warnings when *warn*."""
    from flextool.engine.input._spinedb_reader import SpineDbReader

    def by_name(cls: str, name: str) -> dict[str, Any]:
        return {byname[0]: value for byname, value in explicit_values(data, cls, name).items()}

    def with_default(cls: str, name: str) -> dict[str, str]:
        """The value of every active entity of *cls* as a text; without a default only of those that have one."""
        default = data.definition(cls, name).default
        of_all = {} if default is None and cls == "storage" else {
            byname[0]: str(default) for byname in data.entities(cls)}
        return {**of_all, **{entity: str(value) for entity, value in by_name(cls, name).items()}}

    def resolved(name: str) -> dict[ByName, str]:
        """The value or default of every ``storage__profile`` link (an entity that is no pair links nothing)."""
        given, default = explicit_values(data, PROFILE_CLASS[0], name), data.definition(PROFILE_CLASS[0], name).default
        return {link: str(given.get(link) or default) for link in data.entities(PROFILE_CLASS[0]) if len(link) == 2}

    names = _parameters(data, "storage")
    values = {name: by_name("storage", name) for name in names}
    targets, methods = resolved(PROFILE_TARGET), resolved("profile_method")
    holding_groups = {group for name in HOLDING_PARAMETERS for group, value in by_name("group", name).items()
                      if value is not None}
    return build_storage_view(
        storages=[byname[0] for byname in data.entities("storage")],
        links=data.entities("storage__node"),
        methods=with_default("storage", "storage_method"), node_types=with_default("node", "node_type"),
        unit_sizes=values.get("unit_size_energy", {}),
        label_paths={name: {storage: tuple(SpineDbReader._index_name_path(value)) for storage, value in by.items()}
                     for name, by in values.items()},
        values=values, defaults={name: data.definition("storage", name).default for name in names},
        entity_names={byname[0] for cls in ("node", "unit", "connection") for byname in data.entities(cls)},
        node_units=by_name("node", "unit_of_measure"),
        profile_links={link: (targets[link], methods[link]) for link in targets},
        reserve_links=data.entities(STORAGE_RESERVE_CLASS),
        flow_group_links=data.entities(STORAGE_FLOW_GROUP_CLASS),
        held=held_storages(data.entities("group__storage"), holding_groups),
        warn=warn)


def _storage_parameters(change: InputChange, data: InputData, view: StorageView, source: _Sources) -> None:
    """The storage parameters and ``node_type`` storage, on the state nodes."""
    state_of = {(storage,): (node,) for storage, node in view.state_node_of().items()}
    known = set(_parameters(data, "storage"))
    for storage_name, node_name in NODE_PARAMETERS.items():
        if storage_name not in known:
            continue
        definition = replace(data.definition("storage", storage_name), entity_class="node", name=node_name)
        if node_name in EXPLICIT_ONLY:
            definition = replace(definition, default=None, default_type=None)
        change.define(definition)

        def in_state_unit(storage: ByName, value: Any, name: str = storage_name) -> Any:
            part = view.built_in.get(storage[0])
            return value if part is None else to_state_unit(name, value, part.state_conversion)

        _move(change, data, ("storage", storage_name), ("node", node_name), state_of, in_state_unit)
    for part in view.built_in.values():
        for name, value in part.node_values.items():
            change.add_value("node", name, (part.state,), value, *source(part, "node", (part.state,), name))
    state_nodes = set(state_of.values())
    change.remove_values("node", "node_type", state_nodes)
    for node in sorted(state_nodes):
        change.add_value("node", "node_type", node, "storage")


def _profile_links(change: InputChange, data: InputData, view: StorageView) -> None:
    """The profile links: a state profile as ``node__profile`` (the ``storage__profile`` values, defaults included); a
    charge or discharge profile on the internal connection with its resolved ``profile_method`` and its explicit
    compliance fees (priced limits), and the arc it is kept to (``connection__profile_sink``)."""
    source, target = PROFILE_CLASS
    change.add_class(target, ("node", "profile"))
    change.add_class(CONNECTION_PROFILE_SINK, ("connection", "node", "profile"))
    state_links: dict[ByName, ByName] = {}
    fees_to: dict[str, dict[ByName, ByName]] = {}

    def in_state_unit(link: ByName, fee: Any) -> Any:
        part = view.built_in.get(link[0])
        # A built-in storage's charge arc ends in its state node, which is in the node's unit; its discharge arc ends
        # in the storage's node.
        sink = view.profile_links[link][3]
        in_unit = part is not None and (link in state_links or sink == part.state)
        return fee_to_state_unit(fee, part.state_conversion) if in_unit else fee

    for link in data.entities(source):
        if link not in view.profile_links:
            continue
        cls, elements, method, sink = view.profile_links[link]
        change.add_entity(cls, elements)
        if cls == target:
            state_links[link] = elements
            continue
        change.add_value(cls, "profile_method", elements, method)
        fees_to.setdefault(cls, {})[link] = elements
        if sink is not None:
            change.add_entity(CONNECTION_PROFILE_SINK, (elements[0], sink, elements[1]))
    for cls, links in fees_to.items():
        for name in PROFILE_FEES:
            _move(change, data, (source, name), (cls, name), links, in_state_unit)
    for name in ("profile_method", *PROFILE_FEES):
        change.define(replace(data.definition(source, name), entity_class=target))
        _move(change, data, (source, name), (target, name), state_links,
              in_state_unit if name in PROFILE_FEES else None)


def _reserve_links(change: InputChange, data: InputData, view: StorageView) -> None:
    """The reserve links, on the internal connection (the storage's explicit values; the classes' defaults are the
    same)."""
    links = view.reserve_links
    for elements in links.values():
        change.add_entity(CONNECTION_RESERVE_CLASS, elements)
    for name in _parameters(data, STORAGE_RESERVE_CLASS) if links else ():
        _move(change, data, (STORAGE_RESERVE_CLASS, name), (CONNECTION_RESERVE_CLASS, name), links)


def _group_memberships(change: InputChange, data: InputData, view: StorageView) -> None:
    """The group memberships of the storages, as a class of its own."""
    state_of = view.state_node_of()
    change.add_class(GROUP_STORAGE_NODE, ("group", "node"))
    links = {link: (link[0], state_of[link[1]]) for link in data.entities("group__storage") if link[1] in state_of}
    for elements in links.values():
        change.add_entity(GROUP_STORAGE_NODE, elements)
    for name in _parameters(data, "group__storage"):
        change.define(replace(data.definition("group__storage", name), entity_class=GROUP_STORAGE_NODE))
        _move(change, data, ("group__storage", name), (GROUP_STORAGE_NODE, name), links)


def _internal_classes(change: InputChange, data: InputData, view: StorageView) -> None:
    """The storages' state nodes, internal entities, investment ties, combined limits and cost arcs: classes of their
    own, for the outputs and the model."""
    built = sorted(view.built_in.values(), key=lambda part: part.storage)
    states_of: dict[str, list[str]] = {}
    for part in built:
        states_of.setdefault(part.node, []).append(part.state)
    follow = sorted({(group, state) for group, node in data.entities("group__node")
                     for state in states_of.get(node, ())})
    for cls, dimensions, entities in (
            (GROUP_FOLLOW_NODE, ("group", "node"), follow),
            (STORAGE_STATE_NODE, ("storage", "node"), sorted(view.state_node_of().items())),
            (STORAGE_INTERNAL_ENTITY, ("storage", "entity"),
             [(name, entity) for name, parts in sorted(view.internal_of.items()) for entity in parts]),
            (STORAGE_TIE, ("process", "node"), [(part.flow, part.state) for part in built if part.tied]),
            (STORAGE_COMBINED_LIMIT, ("storage", "process"),
             [(part.storage, part.flow) for part in built if part.combined]),
            (CONNECTION_COST_SINK, ("connection", "node"), [pair for part in built for pair in part.cost_sinks]),
            (CONNECTION_COEFF_SINK, ("connection",), [(part.flow,) for part in built if part.coeff_sink])):
        change.add_class(cls, dimensions)
        for elements in entities:
            change.add_entity(cls, elements)
