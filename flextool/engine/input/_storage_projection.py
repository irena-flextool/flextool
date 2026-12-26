"""The storage view applied to the DB reader of the cascade (:class:`~._spinedb_reader.SpineDbReader`).

The reader's caches (entities, definitions, value rows) get the node vocabulary the storage view
(:mod:`._storage_view`) projects the ``storage`` class into; the input derivation applies the same view through
``spinedb_backend._storage_view_mapping``.
"""
from __future__ import annotations

from typing import Any


def apply_storage_view(reader) -> None:
    """Project the ``storage`` class into the node vocabulary the engine reads (:mod:`._storage_view`).

    The node that holds each storage's state (its node for ``node_is_the_storage``, the internal state node of a
    built-in storage) gets ``node_type`` storage and, under its node names (:data:`~._storage_view.NODE_PARAMETERS`),
    the storage's parameter definitions (their defaults; :data:`~._storage_view.EXPLICIT_ONLY` without one) and
    value rows; a built-in storage's internal node and connection are added as entities with their own values;
    a ``flowGroup__storage`` link the internal connection's ``flowGroup__connection__node`` at the storage's node,
    a state ``storage__profile`` becomes the class ``node__profile`` and a charge or discharge one the internal
    connection's profile (with ``connection__profile_sink``), ``group__storage`` the class
    ``group__storage_node``; each storage's state node is the class ``storage__state_node``, its internal entities
    ``storage__internal_entity`` (read by the outputs), a built-in storage's state node in the groups of its node
    the class ``group__follow_node`` (read by the structural group roles), and a built-in storage's investment tie,
    combined limit, cost arcs and coefficient arcs the classes ``storage__tie``, ``storage__combined_limit``,
    ``connection__cost_sink`` and ``connection__coeff_sink`` (read by the model).  The view is kept as
    :attr:`storage_view`.  A database without the class (no storages) gets an empty view.
    """
    from flextool.engine.input._storage_view import (
        CONNECTION_COEFF_SINK, CONNECTION_COST_SINK, CONNECTION_FLOW_GROUP_CLASS, CONNECTION_PROFILE_SINK,
        CONNECTION_RESERVE_CLASS, EXPLICIT_ONLY,
        GROUP_FOLLOW_NODE, GROUP_STORAGE_NODE, HOLDING_PARAMETERS, NODE_PARAMETERS, PROFILE_CLASS, PROFILE_FEES,
        PROFILE_TARGET, STORAGE_COMBINED_LIMIT, STORAGE_INTERNAL_ENTITY, STORAGE_FLOW_GROUP_CLASS, STORAGE_RESERVE_CLASS, STORAGE_STATE_NODE,
        STORAGE_TIE,
        StorageView,
        build_storage_view,
        fee_to_state_unit,
        held_storages,
        to_state_unit,
    )

    sid = reader._class_name_to_id.get("storage")
    nid = reader._class_name_to_id.get("node")
    if sid is None or nid is None:
        reader.storage_view = StorageView()
        return
    ids = {"entity": max(reader._entity_by_id, default=0), "pdef": max(
        (p["id"] for p in reader._pdef_by_class_name.values()), default=0),
        "class": max(reader._class_id_to_name, default=0)}

    def next_id(kind: str) -> int:
        ids[kind] += 1
        return ids[kind]

    def explicit(cls_id: int, name: str) -> dict[int, Any]:
        pdef = reader._pdef_by_class_name.get((cls_id, name))
        return {} if pdef is None else dict(reader._param_rows.get((cls_id, pdef["id"]), []))

    def default(cls_id: int, name: str):
        pdef = reader._pdef_by_class_name.get((cls_id, name))
        return None if pdef is None else pdef["default_value"]

    def rows_of(cls_name: str) -> list[tuple[int, str, list[str] | None]]:
        cid = reader._class_name_to_id.get(cls_name)
        return [] if cid is None else reader._entities_by_class.get(cid, [])

    def add_class(name: str, dims: list[str] | None) -> int:
        cid = reader._class_name_to_id.get(name)
        if cid is None:
            cid = next_id("class")
            reader._class_name_to_id[name] = cid
            reader._class_id_to_name[cid] = name
            reader._class_dim_names[cid] = dims
            reader._entities_by_class[cid] = []
        return cid

    def add_entity(cid: int, elements: tuple[str, ...]) -> int:
        eid = next_id("entity")
        name = elements[0] if len(elements) == 1 and reader._class_dim_names.get(cid) is None \
            else "__".join(elements)
        reader._entities_by_class.setdefault(cid, []).append(
            (eid, name, None if reader._class_dim_names.get(cid) is None else list(elements)))
        reader._entity_by_id[eid] = (cid, name)
        return eid

    def add_value(cid: int, name: str, eid: int, value) -> None:
        pdef = reader._pdef_by_class_name.get((cid, name))
        if pdef is None:
            raise KeyError(f"the storage view writes {reader._class_id_to_name[cid]}.{name}, which the database "
                           "does not define")
        reader._param_rows.setdefault((cid, pdef["id"]), []).append((eid, value))

    storage_name = {eid: name for eid, name, _ in reader._entities_by_class.get(sid, [])}
    node_eid = {name: eid for eid, name, _ in reader._entities_by_class.get(nid, [])}
    node_type_default = default(nid, "node_type") or "balance"
    node_types = {name: str(node_type_default) for name in node_eid}
    node_types.update({reader._entity_by_id[eid][1]: str(v) for eid, v in explicit(nid, "node_type").items()
                       if eid in reader._entity_by_id})
    method_default = default(sid, "storage_method")
    methods = {name: str(method_default) for name in storage_name.values() if method_default is not None}
    methods.update({storage_name[eid]: str(v) for eid, v in explicit(sid, "storage_method").items()
                    if eid in storage_name})
    storage_pdefs = {pname: pdef for (cls_key, pname), pdef in reader._pdef_by_class_name.items() if cls_key == sid}
    values = {pname: {storage_name[eid]: v for eid, v in reader._param_rows.get((sid, pdef["id"]), [])
                      if eid in storage_name} for pname, pdef in storage_pdefs.items()}
    user_names = {name for cls in ("node", "unit", "connection") for _e, name, _el in rows_of(cls)}
    # The storage__profile links with their resolved target and method (the view decides where each one goes).
    profile_id = reader._class_name_to_id.get(PROFILE_CLASS[0])
    profile_rows = {eid: tuple(el) for eid, _n, el in rows_of(PROFILE_CLASS[0]) if el}

    def resolved(name: str, fallback: str) -> dict[int, str]:
        own_default = None if profile_id is None else default(profile_id, name)
        given = {} if profile_id is None else explicit(profile_id, name)
        return {eid: str(given.get(eid, own_default) or fallback) for eid in profile_rows}

    targets, profile_methods = resolved(PROFILE_TARGET, "state"), resolved("profile_method", "upper_limit")
    gid = reader._class_name_to_id.get("group")
    holding_groups = set() if gid is None else {
        reader._entity_by_id[eid][1] for name in HOLDING_PARAMETERS for eid, v in explicit(gid, name).items()
        if v is not None and eid in reader._entity_by_id}
    view = build_storage_view(
        storages=storage_name.values(),
        links=[tuple(el) for _, _, el in rows_of("storage__node") if el],
        methods=methods, node_types=node_types,
        unit_sizes=values.get("unit_size_energy", {}),
        label_paths={pname: {name: tuple(reader._index_name_path(v)) for name, v in by.items()}
                     for pname, by in values.items()},
        values=values, defaults={pname: pdef["default_value"] for pname, pdef in storage_pdefs.items()},
        entity_names=user_names,
        node_units={reader._entity_by_id[eid][1]: v for eid, v in explicit(nid, "unit_of_measure").items()
                    if eid in reader._entity_by_id},
        profile_links={el: (targets[eid], profile_methods[eid]) for eid, el in profile_rows.items()},
        reserve_links=[tuple(el) for _e, _n, el in rows_of(STORAGE_RESERVE_CLASS) if el],
        flow_group_links=[tuple(el) for _e, _n, el in rows_of(STORAGE_FLOW_GROUP_CLASS) if el],
        held=held_storages([tuple(el) for _e, _n, el in rows_of("group__storage") if el], holding_groups),
        warn=False)
    reader.storage_view = view
    # The internal entities of the built-in storages (the connection and its arcs), with their own values.
    for part in view.built_in.values():
        node_eid[part.state] = add_entity(nid, (part.state,))
        eids: dict[tuple[str, tuple[str, ...]], tuple[int, int]] = {}
        for cls, byname in part.entities:
            cid = reader._class_name_to_id.get(cls)
            if cid is None:
                raise KeyError(f"a built-in storage needs the class {cls}")
            eids[(cls, byname)] = (cid, add_entity(cid, byname))
        for cls, byname, name, value in part.values:
            cid, eid = eids[(cls, byname)]
            add_value(cid, name, eid, value)
    state_of = view.state_node_of()
    node_of_eid = {eid: node_eid[state_of[name]] for eid, name in storage_name.items() if name in state_of}
    # The storage parameters, on the node.
    for s_name, n_name in NODE_PARAMETERS.items():
        spdef = reader._pdef_by_class_name.get((sid, s_name))
        if spdef is None:
            continue
        npdef_id = next_id("pdef")
        keep_default = n_name not in EXPLICIT_ONLY
        reader._pdef_by_class_name[(nid, n_name)] = {
            "id": npdef_id, "name": n_name,
            "default_value": spdef["default_value"] if keep_default else None,
            "default_type": spdef["default_type"] if keep_default else None,
            "value_list_id": spdef["value_list_id"]}
        rows = [(node_of_eid[eid], v if storage_name[eid] not in view.built_in else to_state_unit(
                    s_name, v, view.built_in[storage_name[eid]].state_conversion))
                for eid, v in reader._param_rows.get((sid, spdef["id"]), []) if eid in node_of_eid]
        if rows:
            reader._param_rows[(nid, npdef_id)] = rows
    for part in view.built_in.values():
        for name, value in part.node_values.items():
            add_value(nid, name, node_eid[part.state], value)
    # node_type storage on the storages' state nodes.
    tpdef = reader._pdef_by_class_name.get((nid, "node_type"))
    if tpdef is not None and node_of_eid:
        storage_eids = set(node_of_eid.values())
        key = (nid, tpdef["id"])
        reader._param_rows[key] = ([(eid, v) for eid, v in reader._param_rows.get(key, [])
                                  if eid not in storage_eids]
                                 + [(eid, "storage") for eid in sorted(storage_eids)])
    # The profile links: a state profile as node__profile (the storage__profile values, defaults included); a charge
    # or discharge profile on the internal connection with its resolved profile_method, and the arc it is kept
    # to (connection__profile_sink).
    node_profile_id = add_class(PROFILE_CLASS[1], ["node", "profile"])
    sink_id = add_class(CONNECTION_PROFILE_SINK, ["connection", "node", "profile"])
    # The link's compliance fees (priced limits) go with it, as its explicit values (no default).
    fees = {name: explicit(profile_id, name) for name in PROFILE_FEES} if profile_id is not None else {}
    state_links: dict[int, int] = {}
    for eid, el in profile_rows.items():
        link = view.profile_links.get(el)
        if link is None:
            continue
        cls, elements, method, sink = link
        if cls == PROFILE_CLASS[1]:
            state_links[eid] = add_entity(node_profile_id, elements)
            continue
        cid = reader._class_name_to_id.get(cls)
        if cid is None:
            raise KeyError(f"a built-in storage's profile needs the class {cls}")
        target = add_entity(cid, elements)
        add_value(cid, "profile_method", target, method)
        part = view.built_in.get(el[0])
        # A built-in storage's charge arc ends in its state node, which is in the node's unit.
        conversion = part.state_conversion if part is not None and sink == part.state else 1.0
        for name, rows in fees.items():
            if eid in rows:
                add_value(cid, name, target, fee_to_state_unit(rows[eid], conversion))
        if sink is not None:
            add_entity(sink_id, (elements[0], sink, elements[1]))
    if profile_id is not None:
        for name in ("profile_method", *PROFILE_FEES):
            spdef = reader._pdef_by_class_name.get((profile_id, name))
            if spdef is None:
                continue
            npdef_id = next_id("pdef")
            reader._pdef_by_class_name[(node_profile_id, name)] = {**spdef, "id": npdef_id}
            rows = [(state_links[eid], v if name not in PROFILE_FEES or profile_rows[eid][0] not in view.built_in
                     else fee_to_state_unit(v, view.built_in[profile_rows[eid][0]].state_conversion))
                    for eid, v in reader._param_rows.get((profile_id, spdef["id"]), []) if eid in state_links]
            if rows:
                reader._param_rows[(node_profile_id, npdef_id)] = rows
    # The reserve links, on the internal connection (the storage's explicit values; the classes' defaults are the
    # same).
    reserve_id = reader._class_name_to_id.get(STORAGE_RESERVE_CLASS)
    if reserve_id is not None:
        reserve_rows = {eid: tuple(el) for eid, _n, el in rows_of(STORAGE_RESERVE_CLASS) if el}
        given = {name: explicit(reserve_id, name) for (cls_key, name) in reader._pdef_by_class_name
                 if cls_key == reserve_id}
        cid = reader._class_name_to_id.get(CONNECTION_RESERVE_CLASS)
        for eid, el in reserve_rows.items():
            elements = view.reserve_links.get(el)
            if elements is not None:
                if cid is None:
                    raise KeyError(f"a built-in storage's reserve needs the class {CONNECTION_RESERVE_CLASS}")
                target = add_entity(cid, elements)
                for name, rows in given.items():
                    if eid in rows:
                        add_value(cid, name, target, rows[eid])
    # The flow-group memberships, on the internal connection at the storage's node (the class has no parameters).
    if view.flow_group_links:
        cid = reader._class_name_to_id.get(CONNECTION_FLOW_GROUP_CLASS)
        if cid is None:
            raise KeyError(f"a built-in storage's flow-group membership needs the class {CONNECTION_FLOW_GROUP_CLASS}")
        for elements in view.flow_group_links.values():
            add_entity(cid, elements)
    # The group memberships, as a class of its own.
    src_id = reader._class_name_to_id.get("group__storage")
    cid = add_class(GROUP_STORAGE_NODE, ["group", "node"])
    eid_map: dict[int, int] = {}
    for eid, _name, el in ([] if src_id is None else reader._entities_by_class.get(src_id, [])):
        node = state_of.get(el[1]) if el else None
        if node is not None:
            eid_map[eid] = add_entity(cid, (el[0], node))
    if src_id is not None:
        for (cls_key, name), spdef in list(reader._pdef_by_class_name.items()):
            if cls_key != src_id:
                continue
            npdef_id = next_id("pdef")
            reader._pdef_by_class_name[(cid, name)] = {**spdef, "id": npdef_id}
            rows = [(eid_map[eid], v) for eid, v in reader._param_rows.get((src_id, spdef["id"]), [])
                    if eid in eid_map]
            if rows:
                reader._param_rows[(cid, npdef_id)] = rows
    # The storages' state nodes, internal entities, investment ties, combined limits and cost arcs (classes of
    # their own, for the outputs and the model).
    built = sorted(view.built_in.values(), key=lambda b: b.storage)
    states_of: dict[str, list[str]] = {}
    for b in built:
        states_of.setdefault(b.node, []).append(b.state)
    follow = sorted({(el[0], state) for _e, _n, el in rows_of("group__node") if el and el[1] in states_of
                     for state in states_of[el[1]]})
    for cls, dims, pairs in (
            (GROUP_FOLLOW_NODE, ["group", "node"], follow),
            (STORAGE_STATE_NODE, ["storage", "node"], sorted(state_of.items())),
            (STORAGE_INTERNAL_ENTITY, ["storage", "entity"],
             [(name, e) for name, parts in sorted(view.internal_of.items()) for e in parts]),
            (STORAGE_TIE, ["process", "node"], [(b.flow, b.state) for b in built if b.tied]),
            (STORAGE_COMBINED_LIMIT, ["storage", "process"], [(b.storage, b.flow) for b in built if b.combined]),
            (CONNECTION_COST_SINK, ["connection", "node"], [pair for b in built for pair in b.cost_sinks]),
            (CONNECTION_COEFF_SINK, ["connection"], [(b.flow,) for b in built if b.coeff_sink])):
        cid = add_class(cls, dims)
        for elements in pairs:
            add_entity(cid, tuple(elements))
