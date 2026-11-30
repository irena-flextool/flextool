"""Storage results: the ``storage_*`` tables, keyed by storage name.

The engine models a storage through the node that holds its state (``nodeState``; for ``node_is_the_storage`` the
storage's own node), so the calculations stay in the node vocabulary and the tables are re-keyed once, here, from
that node to the storage (``s.storage_state_node``, from the storage view's ``storage__state_node``).  The internal
entities of the built-in storages (``s.storage_internal``) are hidden from every other table by
:func:`hide_internal_entities`, so a result table shows only the storage (D16).
"""
import numpy as np
import pandas as pd

#: The index / column levels whose values are entities (nodes, units, connections): an internal entity of a
#: built-in storage in one of them is hidden from the table.
ENTITY_LEVELS = ("node", "unit", "connection", "process", "source", "sink", "entity", "node_other")
#: The tables that keep the engine vocabulary, internal entities included (debug only).
ENGINE_NAMED_TABLES = frozenset({"entity_annuity_d_p"})


def storage_of_node(s) -> dict[str, str]:
    """``{state node: storage}`` of the storages of the run."""
    pairs = s.storage_state_node
    return dict(zip(pairs.get_level_values("node"), pairs.get_level_values("storage")))


def by_storage(index: pd.Index, s, level: "str | int" = "node") -> pd.Index:
    """*index* with its *level* (state nodes; a name or a position) re-keyed to the storages that hold their
    state, named ``storage``."""
    names = storage_of_node(s)
    if isinstance(index, pd.MultiIndex):
        position = level if isinstance(level, int) else index.names.index(level)
        arrays = [index.get_level_values(i) for i in range(index.nlevels)]
        arrays[position] = pd.Index([names.get(str(n), n) for n in arrays[position]], dtype=object)
        out_names = list(index.names)
        out_names[position] = "storage"
        return pd.MultiIndex.from_arrays(arrays, names=out_names)
    return pd.Index([names.get(str(n), n) for n in index], name="storage", dtype=object)


def storage_state(par, s, v, r, debug):
    """The stored energy of each storage at each step (MWh): its state node's ``v_state`` × unit size."""
    state = v.state.mul(par.entity_unitsize[s.node_state], level="node")
    state.columns = by_storage(state.columns, s)
    return [(state, 'storage_state_dt_e')]


def storage_usage(par, s, v, r, debug):
    """Net use of each storage with storage_nested_fix_method fix_usage in each realised step (MWh: the flows out
    of its node minus the flows into it, times the step duration), the quantity an upper-level fix_usage caps."""
    usage = r.storage_usage_dt.copy()
    usage.columns = by_storage(usage.columns, s)
    return [(usage, 'storage_usage_dt_e')]


def hide_internal_entities(results: dict, s) -> None:
    """Drop, in place, the rows and columns of the result tables, and the members of the index-valued sets, whose
    entity levels (:data:`ENTITY_LEVELS`, by level name) hold an internal entity of a built-in storage
    (``s.storage_internal``).  The ``storage_*`` tables and :data:`ENGINE_NAMED_TABLES` are not filtered."""
    internal = set(getattr(s, "storage_internal", ()))
    if not internal:
        return
    for name, frame in list(results.items()):
        if name.startswith("storage_") or name in ENGINE_NAMED_TABLES:
            continue
        if isinstance(frame, pd.DataFrame):
            results[name] = frame.loc[_visible(frame.index, internal), _visible(frame.columns, internal)]
        elif isinstance(frame, pd.Series):
            results[name] = frame.loc[_visible(frame.index, internal)]
        elif isinstance(frame, pd.Index):
            results[name] = frame[_visible(frame, internal)]


def _visible(index: pd.Index, internal: set[str]):
    """Boolean mask of the labels of *index* with no internal entity in an entity level."""
    keep = np.ones(len(index), dtype=bool)
    for i, level in enumerate(index.names):
        if level in ENTITY_LEVELS:
            values = index.get_level_values(i) if isinstance(index, pd.MultiIndex) else index
            keep &= ~pd.Index(values).astype(str).isin(internal)
    return keep
