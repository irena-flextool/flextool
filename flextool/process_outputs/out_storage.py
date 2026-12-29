"""Storage results: the ``storage_*`` tables, keyed by storage name.

A built-in storage in its own unit of measure (``unit_conversion`` c, node units per storage unit) reports each
quantity in the unit where it is measured: the state, the energy capacity, the slacks, the charge and the
self discharge in the storage's unit; the discharge into its node in the node's unit; each loss in the unit of what
was drawn (the charge loss in the node's, the discharge loss in the storage's).  A built-in storage's state node is
in its node's unit in the model, so its state-side results are divided back by c (:func:`unit_conversions`).

The engine models a storage through the node that holds its state (``nodeState``; for ``node_is_the_storage`` the
storage's own node), so the calculations stay in the node vocabulary and the tables are re-keyed once, here, from
that node to the storage (``s.storage_state_node``, from the storage view's ``storage__state_node``).  The internal
entities of the built-in storages (``s.storage_internal``) are hidden from every other table by
:func:`hide_internal_entities`, so a result table shows only the storage.
"""
from dataclasses import replace

import polars as pl

from flextool.process_outputs._annualize import annualized
from flextool.result_table import ResultTable

#: The index / column levels whose values are entities (nodes, units, connections): an internal entity of a
#: built-in storage in one of them is hidden from the table.
ENTITY_LEVELS = ("node", "unit", "connection", "process", "source", "sink", "entity", "node_other")
#: The tables that keep the engine vocabulary, internal entities included (debug only).
ENGINE_NAMED_TABLES = frozenset({"entity_annuity_d_p"})
#: The flow-group membership sets that name a built-in storage's internal connection by its storage (its
#: ``flowGroup__storage`` membership; the level keeps its name ``process`` / ``connection``): the results list the
#: storage, and the Result viewer reads the storage's flow at its node for it (``storage_node_flow_dt_ee``).
STORAGE_NAMED_SETS = frozenset({"group_process_node", "nodeGroupDispatch__processGroup__process__connection__to_node",
                                "nodeGroupDispatch__processGroup__process__node__to_connection"})


#: The columns of ``storage_flow_*_ep`` (a built-in storage's flows): the charge into the storage, the discharge into
#: its node, what the losses take on each way (the draw less the flow) and the self discharge.
FLOW_PARAMETERS = ("charge", "discharge", "charge_loss", "discharge_loss", "self_discharge")


def storage_flows(s) -> pl.DataFrame:
    """``(storage, process)`` of the built-in storages' internal connections (no row without one)."""
    flows = getattr(s, "storage_flow", None)
    return flows if flows is not None else pl.DataFrame(schema={"storage": pl.String, "process": pl.String})


def storage_of_node(s) -> dict[str, str]:
    """``{state node: storage}`` of the storages of the run."""
    return dict(s.storage_state_node.select("node", "storage").iter_rows())


def storage_of_entity(s) -> dict[str, str]:
    """``{state node or internal connection: storage}``: the engine entities whose results a storage reports."""
    return {**storage_of_node(s), **dict(storage_flows(s).select("process", "storage").iter_rows())}


def names_among_processes(s) -> dict[str, str]:
    """``{storage: name}``, how the tables and sets that list the built-in storages among the units and connections name each: by its own name, or, where
    a unit or connection of the run has that name (allowed: ``_validators/_names.py``), with " (storage)" after it, as often as it takes until no unit,
    connection or other storage has the name.  The only way back is this mapping: a storage may be called "x (storage)" itself."""
    flows = storage_flows(s)
    if not flows.height:
        return {}
    others = {*s.process_unit["process"], *s.process_connection["process"]} - {*flows["process"]}
    storages = sorted(set(flows["storage"]))
    taken, names = others.union(storages), {}
    for storage in storages:
        name = storage
        while storage in others and name in taken:
            name += " (storage)"
        taken.add(name)
        names[storage] = name
    return names


def _names_of_flows(s) -> dict[str, str]:
    """``{internal connection: name}`` of :func:`names_among_processes`."""
    names = names_among_processes(s)
    return {process: names[storage] for storage, process in storage_flows(s).select("storage", "process").iter_rows()}


def unit_conversions(s) -> dict[str, float]:
    """``{storage: unit_conversion}`` (node units per storage unit; 1 for a storage without one, and for every
    ``node_is_the_storage`` storage, which is in its node's unit): the model's state-side amounts of a storage are
    this many times its own units (a built-in storage's state node is in its node's unit)."""
    given = getattr(s, "storage_conversion", None) or {}
    return {storage: float(given.get(storage, 1.0)) for storage in storage_of_node(s).values()}


def to_storage_unit(table: ResultTable, s, *, inverse: bool = False) -> ResultTable:
    """*table* with each storage's values (its column or row level ``storage``) in the storage's unit: divided by its
    :func:`unit_conversions` factor (multiplied with *inverse*: a value per state-side unit).  Unchanged when no storage
    converts."""
    factors = {storage: c for storage, c in unit_conversions(s).items() if c != 1.0}
    if not factors:
        return table
    in_columns = "storage" in table.columns.columns
    storages = (table.columns if in_columns else table.rows).select("storage").unique(maintain_order=True)
    per_unit = storages["storage"].replace_strict(factors, default=1.0, return_dtype=pl.Float64)
    per_unit = per_unit if inverse else 1.0 / per_unit
    return (table.times_column(storages.with_columns(per_unit.alias("value"))) if in_columns
            else table.times(ResultTable.total(storages, per_unit, "unit conversions")))


def by_storage(table: ResultTable, s, level: str = "node") -> ResultTable:
    """*table* with its column or row level *level* (state nodes or internal connections) named by their storages, as the level
    ``storage`` in the same place."""
    side = "columns" if level in table.columns.columns else "rows"
    labels = getattr(table, side).with_columns(pl.col(level).replace(storage_of_entity(s))).rename({level: "storage"})
    return replace(table, **{side: labels})


def processes_by_storage(table: ResultTable, s) -> ResultTable:
    """*table* with the internal connections of its column level ``process`` named by their storage (:func:`names_among_processes`), those of
    one storage summed; the level keeps its name, so the storage is one provider among the units and connections (the process reserve tables)."""
    names = _names_of_flows(s)
    if "process" not in table.columns.columns or not table.columns["process"].is_in(list(names)).any():
        return table
    renamed = replace(table, columns=table.columns.with_columns(pl.col("process").replace(names)))
    return renamed.sum_columns(table.columns.columns, nothing="empty")


def _unit_sizes(par) -> pl.DataFrame:
    return par.entity_unitsize.factors(node="entity")


def storage_state(par, s, v, r, debug):
    """The stored energy of each storage at each step (MWh): its state node's ``v_state`` × unit size."""
    # A state node without a state variable has an empty column.
    state = v.state.pick(s.node_state, missing="empty").times_column(_unit_sizes(par))
    return [(to_storage_unit(by_storage(state, s), s), 'storage_state_dt_e')]


def storage_state_rp(par, s, v, r, debug):
    """The stored energy of each blended-weight storage on the timeline steps of its base periods (MWh): the base
    period's chain level plus the weighted deviation of its representative blocks (``v_state_rp_level`` × unit
    size).  Nothing without representative periods."""
    level = v.state_rp_level
    if level is None or level.is_empty:
        return []
    return [(to_storage_unit(by_storage(level.times_column(_unit_sizes(par)), s), s), 'storage_state_rp_dt_e')]


def storage_plan(par, s, v, r, debug):
    """What an upper solve's plan set for each storage at the horizon ends and period ends of the solves it contains,
    and how they met it (MWh): ``target`` (fix_quantity from the level plan of a solve with representative periods,
    or follow_quantity), ``floor`` (follow_quantity), ``level``, ``shortfall`` (follow_quantity) and ``clipped``
    (the plan above the capacity of the solve).  Rows at those steps only.  Nothing without a plan.

    The shortfall is the slack vq_follow_quantity_short, exactly 0 within the solver's noise where the solution
    is read (_solver_noise)."""
    plan = getattr(v, "storage_plan", None)
    if plan is None or plan.is_empty:
        return []
    return [(to_storage_unit(by_storage(plan, s), s), 'storage_plan_dt_ep')]


def storage_usage(par, s, v, r, debug):
    """Net use of each storage with storage_nested_method fix_usage in each realised step (MWh: the flows out
    of its node minus the flows into it, times the step duration), the quantity an upper-level fix_usage caps."""
    return [(to_storage_unit(by_storage(r.storage_usage_dt, s), s), 'storage_usage_dt_e')]


def built_in_storages(s) -> pl.DataFrame:
    """The built-in storages: ``storage``, ``process`` (its internal connection), ``state`` (its state node), ``node`` (the node it
    charges from and discharges to: the other end of the connection), ``first`` and ``second`` (the ends of the connection)
    and ``one_var`` (a signed-flow connection)."""
    one_var = s.process_method.filter(pl.col("method") == "method_2way_1var_off")["process"].to_list()
    return (storage_flows(s).join(s.storage_state_node.rename({"node": "state"}), on="storage", how="left", maintain_order="left")
            .join(s.process_source.rename({"source": "first"}), on="process", how="left", maintain_order="left")
            .join(s.process_sink.rename({"sink": "second"}), on="process", how="left", maintain_order="left")
            .with_columns(node=pl.when(pl.col("first") == pl.col("state")).then("second").otherwise("first"),
                          one_var=pl.col("process").is_in(one_var)))


def built_in_flows_dt(s, flow: ResultTable) -> ResultTable:
    """The flows of the internal connection of each built-in storage in *flow* (``r.flow_dt``, MW, or its floors
    ``r.flow_floor_dt``), columns ``(storage, way)``: *into_storage*, *into_node*, *from_node*, *from_storage*, each at least 0.

    The arcs of a connection p are ``(p, node, p)`` and ``(p, p, node)``.  It is measured where it delivers, so *into_storage*
    is the charge and *into_node* the discharge; the draws are the flows at the sending end.  A signed-flow connection
    (``method_2way_1var_off``) carries both directions in one value on ``(p, first, p)``, positive from its first node to its
    second; it has no losses.  An arc that is not in *flow* gives 0."""
    p, first, state, node = map(pl.col, ("process", "first", "state", "node"))
    charges = pl.when(pl.col("second") == state).then(1.0).otherwise(-1.0)      # the sign of a charge on a signed flow
    storages = built_in_storages(s)
    ways = [("into_storage", p, state, charges), ("into_node", p, node, -charges), ("from_node", node, p, charges),
            ("from_storage", state, p, -charges)]
    arcs = pl.concat([storages.with_row_index("__storage").select(
        "__storage", "storage", "process", pl.lit(way).alias("way"),
        pl.when("one_var").then(first).otherwise(source).alias("source"), pl.when("one_var").then(p).otherwise(sink).alias("sink"),
        pl.when("one_var").then(sign).otherwise(1.0).alias("sign")) for way, source, sink, sign in ways])
    arcs = arcs.sort("__storage", maintain_order=True).drop("__storage")
    signs = arcs.select("storage", "way", value="sign")
    return (flow.pick(arcs.drop("sign"), missing=0).with_levels(storage="storage", way="way")
            .times_column(signs).clipped(lower=0.0))


def _way(flows: ResultTable, way: str) -> ResultTable:
    """One *way* of :func:`built_in_flows_dt` by storage."""
    return flows.where(columns=pl.col("way") == way).with_levels(storage="storage")


def storage_flow(par, s, v, r, debug):
    """The flows of each built-in storage (``storage_flow_dt_ep``, MW; ``storage_flow_d_ep``, MWh a year, annualised
    as the node balance): :data:`FLOW_PARAMETERS`; and its flows at its node: per step the net flow
    (``storage_node_flow_dt_ee``: the discharge into the node less the draw from it), per period *discharge* and
    *charge* (``storage_node_flow_d_eep``, the draw negative).  ``node_is_the_storage`` storages have none (their flows are
    the user's own units and connections)."""
    storages = built_in_storages(s)
    if not storages.height:
        return []
    flows, floors = built_in_flows_dt(s, r.flow_dt), built_in_flows_dt(s, r.flow_floor_dt).filled(0.0)
    into_storage, into_node, from_node, from_storage = (_way(flows, w) for w in ("into_storage", "into_node", "from_node", "from_storage"))
    floor = {w: _way(floors, w) for w in ("into_storage", "into_node", "from_node", "from_storage")}
    # The state side is in the model's units (c × the storage's), the node side in the node's (each where measured): what is
    # measured at the storage is divided by c below.  The losses are differences of flows: 0 within the floors of the flows.
    self_discharge = (r.self_discharge_loss_dt.with_levels(node=pl.nth(0))
                      .pick(storages.select("storage", node="state"), missing="skip").with_levels(storage="storage")
                      .pick(storages.select("storage"), missing=0).on_rows(flows.rows, missing=0))
    at_storage = {"charge": into_storage,
                  "discharge_loss": from_storage.minus(into_node).zero_within(floor["from_storage"].plus(floor["into_node"])),
                  "self_discharge": self_discharge}
    parts = {**{name: to_storage_unit(table, s) for name, table in at_storage.items()}, "discharge": into_node,
             "charge_loss": from_node.minus(into_storage).zero_within(floor["from_node"].plus(floor["into_storage"]))}
    named = [parts[name].with_levels(storage="storage", parameter=pl.lit(name)) for name in FLOW_PARAMETERS]
    order = storages.select("storage").join(pl.DataFrame({"parameter": FLOW_PARAMETERS}), how="cross", maintain_order="left_right")
    dt = named[0].beside(*named[1:]).pick(order).on_rows(s.dt_realize_dispatch, missing=0).filled(0.0)
    # At the node (the node's unit), as the node balance's From / To storages; losses and self discharge are the storage's.
    nodes = storages.select("storage", "node")
    at_node = [table.with_levels(storage="storage", parameter=pl.lit(name)) for name, table in
               (("discharge", into_node), ("charge", from_node.scaled(-1.0)))]
    order = nodes.join(pl.DataFrame({"parameter": ["discharge", "charge"]}), how="cross", maintain_order="left_right")
    gross_dt = (at_node[0].beside(at_node[1]).pick(order).with_levels(storage="storage", node="node", parameter="parameter")
                .on_rows(s.dt_realize_dispatch, missing=0).filled(0.0))
    return [(dt, 'storage_flow_dt_ep'), (annualized(dt, par, power=True), 'storage_flow_d_ep'),
            (gross_dt.sum_columns(["storage", "node"]), 'storage_node_flow_dt_ee'),
            (annualized(gross_dt, par, power=True), 'storage_node_flow_d_eep')]


def storage_slack(par, s, v, r, debug):
    """The slack of each built-in storage's state (its ``inflow`` spilled or left unserved): the internal state
    node's balance slack, by storage (``storage_slack_{up,down}_{dt,d}_e``; MW, MWh a year).  A
    ``node_is_the_storage`` storage's slack is its node's, in the node slack tables."""
    nodes = s.storage_state_node.join(storage_flows(s), on="storage", how="semi", maintain_order="left").select("node")
    results = []
    for direction, slack in (("up", v.q_state_up), ("down", v.q_state_down)):
        slack = slack.pick(nodes, missing="skip")      # penalty_method off: no slack variable
        if slack.columns.height:
            dt = to_storage_unit(by_storage(slack.clipped(lower=0.0), s), s)
            results += [(dt, f'storage_slack_{direction}_dt_e'), (annualized(dt, par, power=True), f'storage_slack_{direction}_d_e')]
    return results


#: ``nodeGroup_flows`` types of a connection's flows (the flow into a group node, the draw from it).
GROUP_PROCESS_TYPES = ("from_connection", "to_connection")


def storage_group_flows(table: ResultTable, s, r, step_duration: ResultTable) -> ResultTable:
    """``nodeGroup_flows_dt_gpe`` (*table*, MWh per step, columns ``(group, type, item)``) with each built-in
    storage's internal connection shown as the storage: its columns replaced by ``from_storage`` (the
    discharge into the group's node) and ``to_storage`` (the charging draw from it, negative), item the storage's
    name, from :func:`built_in_flows_dt` (a signed-flow connection has one column for both directions).  A way that is 0 in every
    step has no column."""
    hit = pl.col("type").is_in(GROUP_PROCESS_TYPES) & pl.col("item").is_in(storage_flows(s)["process"].to_list())
    shown = table.columns.filter(hit).join(storage_flows(s), left_on="item", right_on="process", maintain_order="left")
    if not shown.height:
        return table
    kinds = pl.DataFrame({"type": ["from_storage", "to_storage"], "way": ["into_node", "from_node"], "value": [1.0, -1.0]})
    labels = (shown.select("group", "storage").unique().sort("group", "storage").join(kinds, how="cross", maintain_order="left_right"))
    energy = (built_in_flows_dt(s, r.flow_dt).pick(labels.drop("value")).with_levels(group="group", type="type", item="storage")
              .times_column(kinds.select("type", "value")).times(step_duration))
    return table.where(columns=~hit).beside(energy.on_rows(table.rows, missing=0).without_zero_columns())


def hide_internal_entities(results: dict[str, ResultTable], s) -> None:
    """Drop, in place, the rows and columns of the result tables, and the members of the sets, whose
    entity levels (:data:`ENTITY_LEVELS`, by level name) hold an internal entity of a built-in storage
    (``s.storage_internal``).  The ``storage_*`` tables and :data:`ENGINE_NAMED_TABLES` are not filtered; the sets of
    :data:`STORAGE_NAMED_SETS` name the internal connection by its storage first (:func:`names_among_processes`)."""
    internal = getattr(s, "storage_internal", None)
    if internal is None or not internal.height:
        return
    internal = set(internal["entity"])
    names, storages = _names_of_flows(s), dict(storage_flows(s).select("process", "storage").iter_rows())
    for name in STORAGE_NAMED_SETS & results.keys():
        results[name] = _storage_named(results[name], names, storages)
    for name, table in list(results.items()):
        if not name.startswith("storage_") and name not in ENGINE_NAMED_TABLES:
            results[name] = table.where(rows=_visible(table.rows, internal), columns=_visible(table.columns, internal))


def _storage_named(table: ResultTable, names: dict[str, str], storages: dict[str, str]) -> ResultTable:
    """The set *table* with each internal connection named by its storage: in its level ``process`` as among the units and connections (*names*),
    in its level ``connection`` by the storage's own name (*storages*), by which a reader finds its results."""
    levels = {"process": names, "connection": storages}
    return replace(table, rows=table.rows.with_columns(pl.col(level).replace(of) for level, of in levels.items() if level in table.rows.columns))


def _visible(labels: pl.DataFrame, internal: set[str]) -> "pl.Expr | None":
    """The condition that no entity level of *labels* holds an internal entity, None without an entity level."""
    levels = [level for level in labels.columns if level in ENTITY_LEVELS]
    return pl.all_horizontal(~pl.col(level).is_in(list(internal)).fill_null(False) for level in levels) if levels else None
