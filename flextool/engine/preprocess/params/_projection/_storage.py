"""Storage sets: storage nodes, the storage view's built-in storage classes, binding and start / end methods.

Part of :mod:`flextool.engine.preprocess.params._projection` (see the package docstring).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._axis_enums import (
    rename_to_axis,
)
from flextool.engine.preprocess.params._projection._common import (
    _empty,
    _try_entities,
    _try_param,
)
from flextool.engine.preprocess.params._projection._topology import (
    node_type_effective,
)

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# §1.11 — Storage Projections
# ---------------------------------------------------------------------------

def nodeState(source: "InputSource") -> pl.DataFrame:
    """Nodes with ``node_type='storage'`` (:func:`node_type_effective`).  Schema: ``[n]``.
    """
    df = node_type_effective(source)
    if df is None:
        return _empty({"n": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") == "storage")
              .pipe(rename_to_axis, {"name": "n"})
              .select("n")
              .sort("n")
              .collect())


def storage_state_node(source: "InputSource") -> pl.DataFrame:
    """The node that holds each storage's state (the storage view's ``storage__state_node``), for the outputs:
    they report the node's state, capacity and costs under the storage's name.  Schema: ``[storage, n]``."""
    return _storage_pairs(source, "storage__state_node", "node", "n")


def storage_unit_conversion(source: "InputSource") -> pl.DataFrame:
    """The explicit ``unit_conversion`` of the storages (node units per storage unit), for the outputs: they report a
    built-in storage's quantities in the unit where each is measured (D57).  Schema: ``[storage, value]``."""
    df = _try_param(source, "storage", "unit_conversion")
    if df is None:
        return _empty({"storage": pl.Utf8, "value": pl.Float64})
    return (df.lazy()
              .select(pl.col("name").cast(pl.Utf8).alias("storage"), pl.col("value").cast(pl.Float64))
              .sort("storage")
              .collect())


def storage_group_scale(source: "InputSource") -> pl.DataFrame:
    """``[n, value]``: 1 / ``unit_conversion`` of the state node of each built-in storage with a conversion other than
    1: the state node is in its node's unit and a group's investment, retirement and cumulative limits count the
    storage in its own (D60; ``model/_common.group_scale``).  (A ``node_is_the_storage`` storage takes no
    ``unit_conversion``.)"""
    empty = _empty({"n": pl.Utf8, "value": pl.Float64})
    conversion = storage_unit_conversion(source).filter(pl.col("value") != 1.0)
    if conversion.height == 0:
        return empty
    out = (storage_state_node(source).join(conversion, on="storage", how="inner")
           .select("n", value=1.0 / pl.col("value")).sort("n"))
    return out if out.height > 0 else empty


def storage_internal_entity(source: "InputSource") -> pl.DataFrame:
    """The internal entities of the built-in storages (the storage view's ``storage__internal_entity``), which the
    outputs hide from the node, unit and connection tables.  Schema: ``[storage, e]``."""
    return _storage_pairs(source, "storage__internal_entity", "entity", "e")


def storage_tie(source: "InputSource") -> pl.DataFrame:
    """The internal connection and state node of each built-in storage whose flow and energy
    capacities are invested and retired together (the storage view's ``storage__tie``; ``model/_storage_ties.py``).
    Schema: ``[p, n]``."""
    return _internal_pairs(source, "storage__tie", ("process", "p"), ("node", "n"))


def storage_combined_limit(source: "InputSource") -> pl.DataFrame:
    """The internal connection of each built-in storage with ``storage_method`` ``round_trip_combined_limit`` (the
    storage view's ``storage__combined_limit``; ``model/core/_flows.py``).  Schema: ``[storage, p]``."""
    return _internal_pairs(source, "storage__combined_limit", ("storage", "storage"), ("process", "p"))


def connection_cost_sink(source: "InputSource") -> pl.DataFrame:
    """``(p, n)``: the arcs of connection p into node n pay its ``other_operational_cost``; a connection without a
    row pays it on every arc (the storage view's ``connection__cost_sink``; ``params/_direct.apply_varcost_params``).
    Schema: ``[p, n]``."""
    return _internal_pairs(source, "connection__cost_sink", ("connection", "p"), ("node", "n"))


def _internal_pairs(source: "InputSource", cls: str, first: tuple[str, str], second: tuple[str, str]) -> pl.DataFrame:
    """``[a, b]`` (text) of the two-dimensional internal class *cls*: its dimensions ``(dimension, column)``."""
    df = _try_entities(source, cls)
    if df is None:
        return _empty({first[1]: pl.Utf8, second[1]: pl.Utf8})
    return (df.lazy()
              .select(pl.col(first[0]).cast(pl.Utf8).alias(first[1]), pl.col(second[0]).cast(pl.Utf8).alias(second[1]))
              .sort(first[1], second[1])
              .collect())


def _storage_pairs(source: "InputSource", cls: str, dim: str, axis: str) -> pl.DataFrame:
    """``[storage, <axis>]`` of the two-dimensional class *cls* (its second dimension *dim*), as text."""
    df = _try_entities(source, cls)
    if df is None:
        return _empty({"storage": pl.Utf8, axis: pl.Utf8})
    return (df.lazy()
              .select(pl.col("storage").cast(pl.Utf8), pl.col(dim).cast(pl.Utf8).alias(axis))
              .sort("storage", axis)
              .collect())


def storage_bind_filter(source: "InputSource", method: str) -> pl.DataFrame:
    """Filter ``node`` set by ``storage_binding_method``."""
    df = _try_param(source, "node", "storage_binding_method")
    if df is None:
        return _empty({"n": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") == method)
              .pipe(rename_to_axis, {"name": "n"})
              .select("n")
              .sort("n")
              .collect())


def storage_bind_within_solve_blended_weights(source: "InputSource") -> pl.DataFrame:
    return storage_bind_filter(source, "bind_within_solve_blended_weights")


def storage_fix_start(source: "InputSource") -> pl.DataFrame:
    """Nodes whose start state is fixed: ``storage_start_end_method`` ``fix_start`` or ``fix_start_end``.
    Schema: ``[n]``."""
    df = _try_param(source, "node", "storage_start_end_method")
    if df is None:
        return _empty({"n": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").is_in(["fix_start", "fix_start_end"]))
              .pipe(rename_to_axis, {"name": "n"})
              .select("n")
              .sort("n")
              .collect())


def storage_fix_end(source: "InputSource") -> pl.DataFrame:
    """Nodes whose end state is fixed: ``storage_start_end_method`` ``fix_end`` or ``fix_start_end``.
    Schema: ``[n]``."""
    df = _try_param(source, "node", "storage_start_end_method")
    if df is None:
        return _empty({"n": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").is_in(["fix_end", "fix_start_end"]))
              .pipe(rename_to_axis, {"name": "n"})
              .select("n")
              .sort("n")
              .collect())


def n_fix_storage_quantity(source: "InputSource") -> pl.DataFrame:
    """Nodes with ``storage_nested_method='fix_quantity'``.  Schema: ``[n]``."""
    df = _try_param(source, "node", "storage_nested_method")
    if df is None:
        return _empty({"n": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") == "fix_quantity")
              .pipe(rename_to_axis, {"name": "n"})
              .select("n")
              .sort("n")
              .collect())
