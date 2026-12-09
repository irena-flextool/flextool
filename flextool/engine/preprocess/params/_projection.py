"""Γ.2 Projection Param helpers.

Each function in this module takes an :class:`InputSource` and returns
the corresponding polar_high frame (or ``None`` if the projection is empty
on the supplied scenario).  A Projection is defined (per the
``audit/db_direct_param_map.md`` spec §1) as a set-algebra layer over
``source.entities(...)`` and ``source.parameter(...)`` results — a
filter, a distinct projection, or a structural join.  No per-row
algorithms, no per-period state cascades.

Lazy-evaluation pattern
-----------------------
``InputSource.parameter()`` and ``.entities()`` already collect at the
source boundary.  Helpers compose those results via :class:`pl.LazyFrame`
chains and ``.collect()`` once at the boundary — so polars can fuse
projections / filter pushdowns across joins.

The helpers are intentionally tiny (5–25 LOC each).  Common patterns:

1. **Filter on a method discriminator.**  Pull the entity-level method
   parameter, filter to a specific value, project the entity column.
   Example: ``process_online_linear`` is the units and connections with
   ``startup_method = linear``.

2. **Distinct projection.**  Pull a Map / 1d_map parameter, take
   ``.unique()`` over the entity dimension(s).  Example:
   ``commodity__tier_ann`` is the distinct ``(commodity, tier)`` pairs
   where the commodity carries an annual ladder.

3. **Structural join.**  Inner-join two membership sets.  Example:
   ``flow_from_commodity_eff`` is ``pss_eff ⋈ commodity__node`` on
   ``source = node``.

4. **Union.**  Concatenate two membership sets with column alignment.
   Example: ``group_entity`` unions ``group__node``, ``group__unit``,
   ``group__connection`` into one ``(group, entity)`` frame.

``flow_to_n`` / ``flow_from_n`` are Derived (``params._block``): every arc
enters the balance of both its nodes.

See ``audit/db_direct_param_map.md`` §1, §5, §7.2 for the contract.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._axis_enums import (
    alias_to_axis,
    cast_dim,
    cast_frame_axes,
    get_global_axis_enums,
    rename_to_axis,
    schema_dtype,
)
from flextool.engine.input._param_shapes import (
    facet_long_frame,
    resolve_facet_groups,
)
from flextool.engine.preprocess._co2_methods import CO2_MAX_PERIOD_METHODS
from flextool.engine.preprocess._reserve_methods import RESERVE_METHODS_BY_PARTITION, RESERVE_NO_RESERVE
from flextool.engine.preprocess.emit._mid_sets import DEFAULT_NODE_TYPE


def _to_e(expr: pl.Expr) -> pl.Expr:
    """Cast *expr* to the entity-union (``e``) axis enum if active.

    Used at ``pl.col("p").alias("source"/"sink")`` sites where a
    process-typed column is reused as an entity-union slot.  Without
    the cast, ``vertical_relaxed`` concat downstream raises
    ``SchemaError: failed to determine supertype of enum and enum``.
    """
    return cast_dim(expr, get_global_axis_enums(), "e")

if TYPE_CHECKING:
    from polar_high import Param

    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# Helpers for the common shape of "rename source to polar_high column names"
# ---------------------------------------------------------------------------

def _empty(schema: dict[str, type[pl.DataType]]) -> pl.DataFrame:
    return pl.DataFrame(schema=schema)


def _try_param(source: "InputSource", entity_class: str,
                parameter_name: str) -> pl.DataFrame | None:
    """Return ``source.parameter(...)`` or ``None`` if unknown / empty."""
    try:
        df = source.parameter(entity_class, parameter_name)
    except KeyError:
        return None
    if df.height == 0:
        return None
    return df


def _try_entities(source: "InputSource", entity_class: str) -> pl.DataFrame | None:
    try:
        df = source.entities(entity_class)
    except KeyError:
        return None
    if df.height == 0:
        return None
    return df


# ---------------------------------------------------------------------------
# §1.2 — nodeBalance (P): node_type ∈ {balance}
# ---------------------------------------------------------------------------

def node_type_effective(source: "InputSource") -> pl.DataFrame | None:
    """Every node's ``node_type``: ``[name, value]``.  A node without a value takes the parameter's default, and
    :data:`DEFAULT_NODE_TYPE` (``balance``) when the default is empty too, as the input checks and the emit path
    take it.  ``None`` without nodes."""
    nodes = _try_entities(source, "node")
    if nodes is None:
        return None
    try:
        default = source.parameter_default("node", "node_type")
    except KeyError:
        default = None
    fill = str(default) if default is not None else DEFAULT_NODE_TYPE
    df = _try_param(source, "node", "node_type")
    nodes = nodes.select("name")
    if df is None:
        return nodes.with_columns(pl.lit(fill).alias("value"))
    return (nodes.join(df.select("name", pl.col("value").cast(pl.Utf8)), on="name", how="left")
                 .with_columns(pl.col("value").fill_null(fill)))


def nodeBalance(source: "InputSource") -> pl.DataFrame:
    """Nodes with ``node_type ∈ {'balance', 'storage'}`` (:func:`node_type_effective`).

    Schema: ``[n]``.  flextool's `node_type_sets.py:69` defines
    `nodeBalance` as the nodes whose type is **either** balance or
    storage — both participate in the LHS of `nodeBalance_eq`.
    """
    df = node_type_effective(source)
    if df is None:
        return _empty({"n": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").is_in(["balance", "storage"]))
              .pipe(rename_to_axis, {"name": "n"})
              .select("n")
              .sort("n")
              .collect())


def nodeBalancePeriod(source: "InputSource") -> pl.DataFrame:
    """Nodes with ``node_type == 'balance_within_period'``.

    Schema: ``[n]``.  Mirrors :func:`nodeBalance` exactly except for the
    filter literal — these nodes enforce their energy balance once per
    period (legacy ``balance_within_period``) and also carry slack vars
    ``vq_state_up/down``, so they participate in the same slack-scaling /
    penalty params as ``nodeBalance``.
    """
    df = node_type_effective(source)
    if df is None:
        return _empty({"n": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").is_in(["balance_within_period"]))
              .pipe(rename_to_axis, {"name": "n"})
              .select("n")
              .sort("n")
              .collect())


# ---------------------------------------------------------------------------
# §1.3 — Process topology Projections
# ---------------------------------------------------------------------------

def process_source_sink(source: "InputSource") -> pl.DataFrame:
    """Union of ``unit__inputNode``, ``unit__outputNode``, and
    ``connection__node__node`` into the canonical ``(p, source, sink)``
    arc table.

    For unit input arcs: ``source = node``, ``sink = unit``.
    For unit output arcs: ``source = unit``, ``sink = node``.
    For connection arcs: a connection's ``node_1 → node_2``, and the
    reverse ``node_2 → node_1`` if the connection is bidirectional —
    here we materialise both directions as the .mod's
    ``process_source_sink`` includes them when the connection is
    bidirectional.  flextool's preprocessor decides directionality
    via ``connection.is_DC`` / transfer-method semantics; for the
    Projection-only port we mirror flextool's CSV: process_source_sink
    is the **union** of the input/output unit arcs and **all**
    (connection, node_1, node_2) and (connection, node_2, node_1)
    pairs.

    Schema: ``[p, source, sink]``.

    This produces the **expanded** form (one arc per input + one arc per
    output) where indirect / no-collapse units appear as ``(p, source, p)``
    and ``(p, p, sink)``.  Use :func:`process_source_sink_collapsed` to
    obtain flextool's preprocessing-side **collapsed** shape (direct-
    method units flattened to ``(p, source, sink)``) — that's the form
    written to ``solve_data/process_source_sink.csv``.
    """
    parts: list[pl.LazyFrame] = []

    uin = _try_entities(source, "unit__inputNode")
    if uin is not None:
        parts.append(uin.lazy().select(
            alias_to_axis("unit", "p"),
            alias_to_axis("node", "source"),
            alias_to_axis("unit", "sink"),
        ))
    uout = _try_entities(source, "unit__outputNode")
    if uout is not None:
        parts.append(uout.lazy().select(
            alias_to_axis("unit", "p"),
            alias_to_axis("unit", "source"),
            alias_to_axis("node", "sink"),
        ))
    cnn = _try_entities(source, "connection__node__node")
    if cnn is not None:
        parts.append(cnn.lazy().select(
            alias_to_axis("connection", "p"),
            alias_to_axis("node_1", "source"),
            alias_to_axis("node_2", "sink"),
        ))

    if not parts:
        return _empty({"p": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8})
    return pl.concat(parts).unique().sort("p", "source", "sink").collect()


# ---------------------------------------------------------------------------
# Δ.17b Gap B — flextool preprocessing-style collapsed pss
# ---------------------------------------------------------------------------
#
# flextool's preprocessing produces ``solve_data/process_source_sink.csv``
# as the union of 10 sub-sets (see preprocessing/process_arc_unions.py
# and process_method_sets.py).  The shape per process depends on the
# internal method:
#
#   * DIRECT methods (method_1way_1var_*, method_2way_1var_*,
#     method_2way_2var_*): cross-product of (p, source) × (p, sink) →
#     ``(p, source, sink)``.  2-way variants also emit reverse arcs
#     ``(p, sink, source)``.
#   * INDIRECT methods (method_*_nvar_*): ``(p, source, p)`` and
#     ``(p, p, sink)`` — the unit name appears as the intermediate
#     "node" in two arcs.  2way_nvar also emits ``(p, p, source)``.
#   * 1way_1var with no source: ``(p, p, sink)`` (process_process_toSink_noConversion).
#   * 1way_1var with no sink: ``(p, source, p)`` (process_source_toProcess_noConversion).
#   * Connections: always ``(c, node_1, node_2)`` (already 1-arc form).
#
# Internal method comes from the classifier (input_writer.METHODS_MAPPING).
# We reuse the classifier from ``_derived/_process_method.py``.


_METHOD_2WAY_NVAR_LOCAL = frozenset(("method_2way_nvar_off",))
_METHOD_2WAY_2VAR_LOCAL = frozenset((
    "method_2way_2var_off", "method_2way_2var_exclude",
    "method_2way_2var_MIP_exclude",
))
_METHOD_1WAY_1VAR_LOCAL = frozenset((
    "method_1way_1var_off", "method_1way_1var_LP", "method_1way_1var_MIP",
))
_METHOD_DIRECT_LOCAL = frozenset((
    "method_1way_1var_off", "method_1way_1var_LP", "method_1way_1var_MIP",
    "method_2way_1var_off", "method_2way_2var_off",
    "method_2way_2var_exclude", "method_2way_2var_MIP_exclude",
))
_METHOD_INDIRECT_LOCAL = frozenset((
    "method_1way_nvar_off", "method_1way_nvar_LP", "method_1way_nvar_MIP",
    "method_2way_nvar_off",
))


def process_source_sink_collapsed(source: "InputSource",
                                     classified: pl.DataFrame | None = None
                                     ) -> pl.DataFrame:
    """flextool-preprocessing-shaped ``process_source_sink`` — same as
    :func:`process_source_sink_canonical` minus the ``method`` column.
    Schema: ``[p, source, sink]``.

    Δ.17b Gap B closure.  Prior to this, ``flex_data/_load_topology.py:_load_process_topology``
    had to read the three preprocessed ``process_source_sink*.csv`` files
    from disk because the canonical helper produced the *expanded*
    ``process_source_sink`` shape (``unit__inputNode`` ∪ ``unit__outputNode``
    — 2 arcs per direct+indirect unit) — not flextool's collapsed shape.
    This helper produces the same 10-way union flextool's
    ``write_process_arc_unions`` builds.
    """
    del classified  # canonical computes its own
    canonical = process_source_sink_canonical(source)
    if canonical.height == 0:
        return _empty({"p": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8})
    return (canonical.lazy()
              .select("p", "source", "sink")
              .unique()
              .sort("p", "source", "sink")
              .collect())


# Conversion methods that are "efficiency-based" (eff partition).  The
# .mod calls these the ``method_X_LP`` family; flextool's preprocessor
# also includes ``min_load_efficiency`` and ``constant_efficiency`` for
# the Projection.  See preprocessing/process_method_sets.py.
_EFF_CONVERSION_METHODS = ("min_load_efficiency", "constant_efficiency",
                            "method_X_LP")


def process_source_sink_canonical(source: "InputSource",
                                    pss: pl.DataFrame | None = None) -> pl.DataFrame:
    """Method-tagged canonical frame for the ``process_source_sink``
    family.  Built once and projected to ``_eff`` / ``_noEff`` by the
    consumers below — replaces the prior pattern of computing each
    partition from scratch.

    Schema: ``[p, source, sink, method]`` where ``method ∈ {'eff', 'noEff'}``.

    Δ.17b Gap B: produces flextool's preprocessing-side **collapsed
    shape** (DIRECT methods flattened to ``(p, source, sink)``; INDIRECT
    methods kept as 2-arc form ``(p, source, p)``+``(p, p, sink)``).
    Partition keyed by internal METHOD (DIRECT → eff, else → noEff),
    not by ``conversion_method``.  This matches flextool's
    ``write_process_arc_unions``:

      * ``_eff``  = ``process_source_toSink ∪ process_sink_toSource``
                  (DIRECT-method arcs).
      * ``_noEff`` = 8-way union of indirect / noConversion / profile
                    sub-sets.

    The legacy ``pss`` parameter is accepted for backward compatibility
    but ignored when the classifier is available — the classifier dictates
    both the shape (collapsed vs expanded) and the eff/noEff partition.
    """
    del pss  # legacy parameter

    # Late import to avoid a circular reference.
    from flextool.engine.preprocess.params._derived._process_method import _classify_process_method
    classified = _classify_process_method(source)

    # Connections are always noEff and 1-arc.
    cnn = _try_entities(source, "connection__node__node")
    parts: list[pl.LazyFrame] = []
    if cnn is not None and cnn.height > 0:
        # Connections classify into the eff partition only when they
        # carry a transfer_method that the .mod treats as efficiency-
        # bearing (i.e. DIRECT-family internal methods).  Use the
        # classifier output rather than re-deriving here.
        cls_conns = (classified.lazy()
                       .filter(pl.col("klass") == "connection")
                       .select("p", "method"))
        cnn_lf = cnn.lazy().pipe(
            rename_to_axis,
            {"connection": "p", "node_1": "source", "node_2": "sink"},
        ).select("p", "source", "sink")
        # Join with classifier to get internal method per arc.
        cnn_with_method = cnn_lf.join(cls_conns, on="p", how="left")
        # Forward direction: tag eff/noEff by method.
        cnn_eff = (cnn_with_method
            .filter(pl.col("method").is_in(list(_METHOD_DIRECT_LOCAL)))
            .select("p", "source", "sink",
                    pl.lit("eff").alias("method")))
        cnn_noEff = (cnn_with_method
            .filter(~pl.col("method").is_in(list(_METHOD_DIRECT_LOCAL))
                    | pl.col("method").is_null())
            .select("p", "source", "sink",
                    pl.lit("noEff").alias("method")))
        parts.append(cnn_eff)
        parts.append(cnn_noEff)
        # Reverse direction for 2way_2var connections.
        rev_eff = (cnn_with_method
            .filter(pl.col("method").is_in(list(_METHOD_2WAY_2VAR_LOCAL)))
            .select("p",
                    alias_to_axis("sink", "source"),
                    alias_to_axis("source", "sink"),
                    pl.lit("eff").alias("method")))
        parts.append(rev_eff)
        # 2way_nvar connections — emits indirect 2-arc form.  In practice
        # connections almost never have 2way_nvar; guard via classifier.
        rev_noEff = (cnn_with_method
            .filter(pl.col("method").is_in(list(_METHOD_2WAY_NVAR_LOCAL)))
            .select("p",
                    alias_to_axis("sink", "source"),
                    alias_to_axis("source", "sink"),
                    pl.lit("noEff").alias("method")))
        parts.append(rev_noEff)

    # Per-unit dispatch keyed by classified method.  Build empty-but-typed
    # source/sink LazyFrames when the entity-class is missing, so the
    # noConversion branches still see "no source rows" / "no sink rows"
    # rather than skipping entirely.  Phase 4: dim columns must carry
    # their canonical Enum dtype so joins against Enum-keyed frames
    # don't SchemaError on the empty branch.
    _enums_empty = get_global_axis_enums()

    def _empty_lf(*cols):
        return pl.DataFrame(
            {c: [] for c in cols},
            schema={c: schema_dtype(_enums_empty, c) for c in cols},
        ).lazy()
    if classified is not None and classified.height > 0:
        cls_units = (classified.lazy()
                       .filter(pl.col("klass") == "unit")
                       .select("p", "method"))
        uin = _try_entities(source, "unit__inputNode")
        sources_lf = (
            uin.lazy().pipe(rename_to_axis,
                              {"unit": "p", "node": "source"})
                      .select("p", "source")
        ) if uin is not None else _empty_lf("p", "source")
        uout = _try_entities(source, "unit__outputNode")
        sinks_lf = (
            uout.lazy().pipe(rename_to_axis,
                              {"unit": "p", "node": "sink"})
                       .select("p", "sink")
        ) if uout is not None else _empty_lf("p", "sink")

        # ── DIRECT methods: cross-join → ``_eff`` partition ──
        direct_p = (cls_units
            .filter(pl.col("method").is_in(list(_METHOD_DIRECT_LOCAL)))
            .select("p"))
        direct_arcs = (sources_lf
            .join(direct_p, on="p", how="inner")
            .join(sinks_lf, on="p", how="inner")
            .select("p", "source", "sink",
                    pl.lit("eff").alias("method")))
        parts.append(direct_arcs)

        # 2way_2var: reverse arcs → also ``_eff``.
        two_way_p = (cls_units
            .filter(pl.col("method").is_in(list(_METHOD_2WAY_2VAR_LOCAL)))
            .select("p"))
        rev_arcs = (sources_lf
            .join(two_way_p, on="p", how="inner")
            .join(sinks_lf, on="p", how="inner")
            .select(pl.col("p"),
                    alias_to_axis("sink", "source"),
                    alias_to_axis("source", "sink"),
                    pl.lit("eff").alias("method")))
        parts.append(rev_arcs)

        # ── INDIRECT methods: 2-arc form → ``_noEff`` partition ──
        indirect_p = (cls_units
            .filter(pl.col("method").is_in(list(_METHOD_INDIRECT_LOCAL)))
            .select("p"))
        indirect_inputs = (sources_lf
            .join(indirect_p, on="p", how="inner")
            .select("p", "source", alias_to_axis(pl.col("p"), "sink"),
                    pl.lit("noEff").alias("method")))
        parts.append(indirect_inputs)

        # 2way_nvar: process_process_toSource — (p, p, source).
        two_way_nvar_p = (cls_units
            .filter(pl.col("method").is_in(list(_METHOD_2WAY_NVAR_LOCAL)))
            .select("p"))
        indirect_inputs_rev = (sources_lf
            .join(two_way_nvar_p, on="p", how="inner")
            .select("p", alias_to_axis(pl.col("p"), "source"),
                    alias_to_axis("source", "sink"),
                    pl.lit("noEff").alias("method")))
        parts.append(indirect_inputs_rev)

        indirect_outputs = (sinks_lf
            .join(indirect_p, on="p", how="inner")
            .select("p", alias_to_axis(pl.col("p"), "source"), "sink",
                    pl.lit("noEff").alias("method")))
        parts.append(indirect_outputs)

        # ── 1way_1var DIRECT, missing one side: noConversion ``_noEff`` ──
        one_way_1var_p = (cls_units
            .filter(pl.col("method").is_in(list(_METHOD_1WAY_1VAR_LOCAL)))
            .select("p"))
        sources_exist = sources_lf.select("p").unique()
        sinks_exist = sinks_lf.select("p").unique()
        no_sink_p = one_way_1var_p.join(sinks_exist, on="p", how="anti")
        no_source_p = one_way_1var_p.join(sources_exist, on="p", how="anti")
        no_sink_arcs = (sources_lf
            .join(no_sink_p, on="p", how="inner")
            .select("p", "source", alias_to_axis(pl.col("p"), "sink"),
                    pl.lit("noEff").alias("method")))
        parts.append(no_sink_arcs)
        no_source_arcs = (sinks_lf
            .join(no_source_p, on="p", how="inner")
            .select("p", alias_to_axis(pl.col("p"), "source"), "sink",
                    pl.lit("noEff").alias("method")))
        parts.append(no_source_arcs)

    # Phase 4.6: when activation is on, the empty fallback must use the
    # canonical Enum dtypes so downstream joins against Enum-typed
    # frames don't SchemaError on the empty branch.
    _enums = get_global_axis_enums()
    _empty_schema = {
        "p": schema_dtype(_enums, "p"),
        "source": schema_dtype(_enums, "source"),
        "sink": schema_dtype(_enums, "sink"),
        "method": pl.Utf8,
    }
    if not parts:
        return _empty(_empty_schema)

    # Final dedup: arcs may appear in multiple partitions due to method
    # categories; flextool's union takes a set-union (dedup).  Tie-break:
    # if same (p, source, sink) appears as both eff and noEff (shouldn't
    # in practice but defensive), prefer eff.
    out = (pl.concat(parts, how="vertical_relaxed")
              .unique(subset=["p", "source", "sink", "method"])
              .sort("p", "source", "sink", "method")
              .collect())
    if out.height == 0:
        return _empty(_empty_schema)
    # Cast dim columns to canonical axis enums.  Many partitions emit
    # ``source``/``sink`` via ``pl.col("p").alias(...)`` (cross-axis from
    # the ``p`` enum into the ``source``/``sink`` slot whose contract
    # axis is ``e``).  The concat above is ``vertical_relaxed`` so
    # types fall to a common supertype (string when mixing enum
    # vocabularies); the cast here re-establishes canonical Enum
    # dtypes once at the boundary.
    enums = get_global_axis_enums()
    if enums is not None:
        out = cast_frame_axes(out, enums)
    return out


def process_source_sink_eff(source: "InputSource",
                              pss: pl.DataFrame | None = None) -> pl.DataFrame:
    """``pss`` filtered to the DIRECT-method arcs, whose source draws
    ``v_flow · slope`` in the node balance: units with an efficiency-based
    ``conversion_method`` and connections with a DIRECT transfer method
    (both directions of a 2way_2var connection).

    Schema: ``[p, source, sink]``.

    Δ.3: thin filter over :func:`process_source_sink_canonical`.
    """
    canonical = process_source_sink_canonical(source, pss)
    if canonical.height == 0:
        return _empty({"p": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8})
    return (canonical.lazy()
              .filter(pl.col("method") == "eff")
              .select("p", "source", "sink")
              .sort("p", "source", "sink")
              .collect())


def process_source_sink_noEff(source: "InputSource",
                                pss: pl.DataFrame | None = None,
                                pss_eff: pl.DataFrame | None = None) -> pl.DataFrame:
    """Complement of ``process_source_sink_eff`` within ``pss`` — the
    arcs whose process is NOT efficiency-based (connections + units
    with ``conversion_method ∉ eff family``).

    Schema: ``[p, source, sink]``.

    Δ.3: thin filter over :func:`process_source_sink_canonical`.  The
    legacy ``pss_eff`` parameter is accepted for backward compatibility
    but no longer used — the canonical frame already encodes the
    partition via the ``method`` column.
    """
    del pss_eff  # legacy parameter; see docstring
    canonical = process_source_sink_canonical(source, pss)
    if canonical.height == 0:
        return _empty({"p": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8})
    return (canonical.lazy()
              .filter(pl.col("method") == "noEff")
              .select("p", "source", "sink")
              .sort("p", "source", "sink")
              .collect())


# ---------------------------------------------------------------------------
# process_source_sink_ramp_limit_* / _ramp_cost helpers
# ---------------------------------------------------------------------------
#
# Five sets:
#
#   * ``process_source_sink_ramp_limit_source_up`` — (p, src, sink) where
#       (p, src, m) ∈ process__node__ramp_method, m ∈ RAMP_LIMIT_METHOD
#       AND p_process_source[p, src, 'ramp_speed_up'] > 0.
#   * Symmetric for sink/up, source/down, sink/down.
#   * ``process_source_sink_ramp_cost`` — the arcs whose ramp cost
#       ``p_ramp_cost_arc`` (:func:`ramp_cost_arc_frame`) is > 0 (no speed-gate).
#
# In Spine, the per-arc ramp_method + ramp_speed_*  parameters live on
# ``unit__inputNode`` (source side) and ``unit__outputNode`` (sink side).
# Connections never carry ramp methods — flextool's preprocessing reads
# only ``input/process__node__ramp_method.csv`` which is the union of
# ``unit__inputNode.ramp_method`` ∪ ``unit__outputNode.ramp_method``.
#
# User-supplied MathProg snippets (Δ.17c dispatch, Gap D):
#
#     set process_source_sink_ramp_limit_source_up :=
#         {(p, source, sink) in process_source_sink :
#             ( sum{(p, source, m) in process_node_ramp_method
#                   : m in ramp_limit_method} 1
#               && p_process_source[p, source, 'ramp_speed_up'] > 0
#             )};


# Mirror of :mod:`flextool.input_derivation._method_constants`.
# Kept locally to avoid an import dependency.
_RAMP_LIMIT_METHOD: frozenset[str] = frozenset(("ramp_limit", "both"))
_RAMP_COST_METHOD: frozenset[str] = frozenset(("ramp_cost", "both"))


def _ramp_pairs(source: "InputSource",
                relationship_class: str,
                method_set: "frozenset[str]") -> "pl.LazyFrame":
    """Return ``[unit, node]`` pairs whose ``ramp_method`` value is in
    *method_set*, drawn from *relationship_class* ∈
    ``{unit__inputNode, unit__outputNode}``.

    Empty / missing parameter → empty LazyFrame with schema ``[unit, node]``.
    """
    df = _try_param(source, relationship_class, "ramp_method")
    if df is None:
        return pl.DataFrame(
            schema={"unit": pl.Utf8, "node": pl.Utf8}).lazy()
    return (df.lazy()
              .filter(pl.col("value").is_in(list(method_set)))
              .select("unit", "node"))


def _ramp_speed_positive_pairs(source: "InputSource",
                                  relationship_class: str,
                                  parameter_name: str) -> "pl.LazyFrame":
    """Return ``[unit, node]`` pairs whose ``parameter_name`` value
    (``ramp_speed_up`` / ``ramp_speed_down``) is strictly > 0.
    """
    df = _try_param(source, relationship_class, parameter_name)
    if df is None:
        return pl.DataFrame(
            schema={"unit": pl.Utf8, "node": pl.Utf8}).lazy()
    return (df.lazy()
              .filter(pl.col("value").is_not_null() & (pl.col("value") > 0.0))
              .select("unit", "node"))


def _ramp_limit_set(source: "InputSource",
                     side: str,
                     direction: str) -> pl.DataFrame:
    """Build ``process_source_sink_ramp_limit_<side>_<direction>``.

    *side* — ``"source"`` or ``"sink"`` (the column the relationship-side
    constraint applies to).
    *direction* — ``"up"`` or ``"down"`` (which speed parameter to gate).
    """
    if side == "source":
        rel_class = "unit__inputNode"
        ramp_pairs = _ramp_pairs(source, rel_class, _RAMP_LIMIT_METHOD) \
                        .pipe(rename_to_axis, {"unit": "p", "node": "source"})
        speed_pairs = _ramp_speed_positive_pairs(
            source, rel_class, f"ramp_speed_{direction}") \
                .pipe(rename_to_axis, {"unit": "p", "node": "source"})
        gated = ramp_pairs.join(speed_pairs, on=["p", "source"],
                                  how="inner")
        canonical = process_source_sink_canonical(source).lazy()
        return (canonical
                  .select("p", "source", "sink")
                  .unique()
                  .join(gated, on=["p", "source"], how="inner")
                  .select("p", "source", "sink")
                  .unique()
                  .sort("p", "source", "sink")
                  .collect())
    if side == "sink":
        rel_class = "unit__outputNode"
        ramp_pairs = _ramp_pairs(source, rel_class, _RAMP_LIMIT_METHOD) \
                        .pipe(rename_to_axis, {"unit": "p", "node": "sink"})
        speed_pairs = _ramp_speed_positive_pairs(
            source, rel_class, f"ramp_speed_{direction}") \
                .pipe(rename_to_axis, {"unit": "p", "node": "sink"})
        gated = ramp_pairs.join(speed_pairs, on=["p", "sink"],
                                  how="inner")
        canonical = process_source_sink_canonical(source).lazy()
        return (canonical
                  .select("p", "source", "sink")
                  .unique()
                  .join(gated, on=["p", "sink"], how="inner")
                  .select("p", "source", "sink")
                  .unique()
                  .sort("p", "source", "sink")
                  .collect())
    raise ValueError(f"_ramp_limit_set: unknown side {side!r}")


def single_input_curve_arc_remap(source: "InputSource") -> pl.DataFrame:
    """``(p, source, sink)`` (Utf8): the one-input, one-output ``piecewise_linear`` units with two or more lines
    in some period (``process_piecewise_remap``, ``specs/piecewise_efficiency_final.md`` §3.4) — the units that
    would be ``fork_no`` (one flow, measured at the output) without their curve — with their input node
    ``source`` and output node ``sink``.  Memoised on the run's reader.

    Their curve makes them indirect (an input and an output flow), but the items that act on the one flow of a
    direct unit keep acting on the output flow, as if authored on ``unit__outputNode (p, sink)``: the input's
    ramp limit, ramp cost, profile and ``constraint_flow_coeff`` (moved to the output arc at the load boundary,
    ``params/_piecewise.remap_input_items``) and its ``input_share_max`` (an output cap
    ``min(capacity_max_coeff, input_share_max)``; the input's own share is 1 —
    ``_derived._arc_capacity._arc_max_capacity_coef_lf`` and ``_direct._p_side_scalar`` read it so).  The rule for the arc
    counts is the classifier's (``_derived._process_method._classify_process_method`` step 6)."""
    from flextool.engine.input._param_shapes import _run_memo

    return _run_memo(source, ("single_input_curve_arc_remap",), lambda: _single_input_curve_arcs(source))


def _single_input_curve_arcs(source: "InputSource") -> pl.DataFrame:
    empty = pl.DataFrame(schema={"p": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8})
    cm = _try_param(source, "unit", "conversion_method")
    if cm is None or not (cm.get_column("value").cast(pl.Utf8) == "piecewise_linear").any():
        return empty
    from flextool.engine.preprocess.params._derived._process_method import _piecewise_flags

    units = set(cm.filter(pl.col("value").cast(pl.Utf8) == "piecewise_linear")
                .get_column("name").cast(pl.Utf8).to_list())
    multi = set(_piecewise_flags(source).filter(pl.col("multi_line")).get_column("p").cast(pl.Utf8).to_list())
    units &= multi
    delay = _try_param(source, "unit", "delay")
    if delay is not None:
        units -= set(delay.get_column("name").cast(pl.Utf8).to_list())
    uin, uout = _try_entities(source, "unit__inputNode"), _try_entities(source, "unit__outputNode")
    if not units or uin is None or uout is None:
        return empty

    def one(df: pl.DataFrame, col: str) -> pl.DataFrame:
        f = df.select(pl.col("unit").cast(pl.Utf8).alias("p"), pl.col("node").cast(pl.Utf8).alias(col))
        n = f.group_by("p").len().filter(pl.col("len") == 1).select("p")
        return f.join(n, on="p", how="semi")

    return (one(uin, "source").join(one(uout, "sink"), on="p", how="inner")
            .filter(pl.col("p").is_in(sorted(units)))
            .select("p", "source", "sink").sort("p"))


def remap_capacity_coef(source: "InputSource", frame: "pl.DataFrame | pl.LazyFrame", side: str,
                        node_col: str, value_col: str) -> "pl.DataFrame | pl.LazyFrame":
    """*frame* ``(p, <node_col>, <value_col>)`` — the per-arc ``unit__inputNode.input_share_max`` (*side*
    ``source``) or ``unit__outputNode.capacity_max_coeff`` (*side* ``sink``) of the units — as the units of
    :func:`single_input_curve_arc_remap` see it: their authored ``input_share_max`` becomes an output cap,

        capacity_max_coeff'[p, o] = min(capacity_max_coeff[p, o], input_share_max[p, s])   (1 where not authored)
        input_share_max'[p, s]    = absent (1)

    and the other rows are unchanged.  The same type (lazy or not) and dtypes as *frame*."""
    remap = single_input_curve_arc_remap(source)
    if remap.height == 0:
        return frame
    lazy = isinstance(frame, pl.LazyFrame)
    f = frame.collect() if lazy else frame
    keys = ["p", node_col]
    if side == "source":
        drop = remap.select("p", pl.col("source").alias(node_col))
        out = (f.with_columns(pl.col(k).cast(pl.Utf8).alias(f"__{k}") for k in keys)
               .join(drop.rename({k: f"__{k}" for k in keys}), on=[f"__{k}" for k in keys], how="anti")
               .select(f.columns))
        return out.lazy() if lazy else out
    from flextool.engine.preprocess.params._derived._scope import _try_param_explicit

    ism = _try_param_explicit(source, "unit__inputNode", "input_share_max")
    if ism is None or ism.height == 0:
        return frame
    shares = (remap.join(ism.select(pl.col("unit").cast(pl.Utf8).alias("p"),
                                    pl.col("node").cast(pl.Utf8).alias("source"),
                                    pl.col("value").cast(pl.Float64).alias("__share")),
                         on=["p", "source"], how="inner")
              .select("p", pl.col("sink").alias(node_col), "__share"))
    if shares.height == 0:
        return frame
    u = f.with_columns(pl.col(k).cast(pl.Utf8).alias(f"__{k}") for k in keys)
    sh = shares.rename({k: f"__{k}" for k in keys})
    kept = (u.join(sh, on=[f"__{k}" for k in keys], how="left")
            .with_columns(pl.when(pl.col("__share").is_not_null())
                          .then(pl.min_horizontal(pl.col(value_col).cast(pl.Float64), pl.col("__share")))
                          .otherwise(pl.col(value_col)).cast(f.schema[value_col]).alias(value_col))
            .select(f.columns))
    added = (sh.join(u.select(f"__{k}" for k in keys), on=[f"__{k}" for k in keys], how="anti")
             .select(*(pl.col(f"__{k}").cast(f.schema[k]).alias(k) for k in keys),
                     pl.min_horizontal(pl.lit(1.0), pl.col("__share")).cast(f.schema[value_col]).alias(value_col)))
    out = pl.concat([kept.select(*keys, value_col), added], how="vertical").select(f.columns) \
        if set(f.columns) == {*keys, value_col} else kept
    if added.height > 0 and set(f.columns) != {*keys, value_col}:
        raise ValueError(f"remap_capacity_coef: cannot add rows to a frame with columns {f.columns}.")
    return out.lazy() if lazy else out


def process_source_sink_ramp_limit_source_up(
    source: "InputSource",
) -> pl.DataFrame:
    """Δ.17c Gap D — see module docstring above for the MathProg shape."""
    return _ramp_limit_set(source, "source", "up")


def process_source_sink_ramp_limit_source_down(
    source: "InputSource",
) -> pl.DataFrame:
    return _ramp_limit_set(source, "source", "down")


def process_source_sink_ramp_limit_sink_up(
    source: "InputSource",
) -> pl.DataFrame:
    return _ramp_limit_set(source, "sink", "up")


def process_source_sink_ramp_limit_sink_down(
    source: "InputSource",
) -> pl.DataFrame:
    return _ramp_limit_set(source, "sink", "down")


def _ramp_cost_side(source: "InputSource", relationship_class: str, side: str) -> "pl.LazyFrame":
    """``[p, <side>, value]``: the ``ramp_cost`` of the ``relationship_class`` sides whose own ``ramp_method`` is
    ``ramp_cost`` or ``both`` (``side`` = ``source`` for ``unit__inputNode``, ``sink`` for ``unit__outputNode``).
    A negative value is an error: the up / down split of ``ramp_change_eq`` needs a cost > 0."""
    df = _try_param(source, relationship_class, "ramp_cost")
    if df is None:
        # Through ``rename_to_axis`` like the found case, so ``p`` / ``side`` take the axis dtype of
        # ``process_source_sink_canonical`` (Enum in axis-Enum mode) and the join keys match.
        empty = pl.DataFrame(schema={"unit": pl.Utf8, "node": pl.Utf8, "value": pl.Float64}).lazy()
        return empty.pipe(rename_to_axis, {"unit": "p", "node": side})
    gated = (df.lazy()
               .filter(pl.col("value").is_not_null())
               .join(_ramp_pairs(source, relationship_class, _RAMP_COST_METHOD), on=["unit", "node"], how="semi")
               .select("unit", "node", pl.col("value").cast(pl.Float64))
               .collect())
    negative = gated.filter(pl.col("value") < 0.0)
    if negative.height > 0:
        from flextool.engine.input._solve_state import FlexToolConfigError
        pairs = ", ".join(f"{u}__{n}" for u, n in negative.select("unit", "node").sort("unit", "node").iter_rows())
        raise FlexToolConfigError(
            f"{relationship_class}.ramp_cost is negative for {pairs}.  A ramp cost is a cost per MW of change "
            "and must be >= 0 (a negative one would pay for ramping without limit).")
    return gated.lazy().pipe(rename_to_axis, {"unit": "p", "node": side})


def ramp_cost_arc_frame(source: "InputSource") -> pl.DataFrame:
    """``[p, source, sink, value]``: the ramp cost of each process arc (CUR/MW of change in its flow), the sum of
    the ``ramp_cost`` of each side whose own ``ramp_method`` is ``ramp_cost`` or ``both``; only arcs with a cost
    > 0.  An indirect unit's input arc ``(p, s, p)`` takes its input side, its output arc ``(p, p, k)`` its output
    side; a direct unit's single arc takes both sides (both price the change of its one flow, as both sides of a
    direct arc limit it)."""
    canonical = process_source_sink_canonical(source).lazy().select("p", "source", "sink").unique()
    via_source = canonical.join(_ramp_cost_side(source, "unit__inputNode", "source"),
                                on=["p", "source"], how="inner")
    via_sink = canonical.join(_ramp_cost_side(source, "unit__outputNode", "sink"),
                              on=["p", "sink"], how="inner")
    return (pl.concat([via_source.select("p", "source", "sink", "value"),
                       via_sink.select("p", "source", "sink", "value")], how="vertical_relaxed")
              .group_by("p", "source", "sink")
              .agg(pl.col("value").sum())
              .filter(pl.col("value") > 0.0)
              .sort("p", "source", "sink")
              .collect())


def process_source_sink_ramp_cost(source: "InputSource") -> pl.DataFrame:
    """``{(p, src, sink) ∈ pss : p_ramp_cost_arc > 0}`` (:func:`ramp_cost_arc_frame`): the arcs whose flow
    change is priced (``ramp_change_eq``).  No speed gate."""
    return ramp_cost_arc_frame(source).select("p", "source", "sink")


def p_ramp_cost_arc_from_source(source: "InputSource") -> "Param | None":
    """``p_ramp_cost_arc`` (p, source, sink): :func:`ramp_cost_arc_frame` as a Param; ``None`` without a ramp
    cost.  Constant only (no ``_param_shapes`` route: ``ramp_cost`` has no period or time shape)."""
    from polar_high import Param
    frame = ramp_cost_arc_frame(source)
    if frame.height == 0:
        return None
    return Param(("p", "source", "sink"), frame.lazy())


_METHOD_2WAY_1VAR_OFF_LOCAL = frozenset(("method_2way_1var_off",))


def process_source_sink_2way_1var(source: "InputSource") -> pl.DataFrame:
    """``{(p, source, sink) ∈ pss : method == method_2way_1var_off}``.

    The single-signed-flow 2-way method (the .mod's ``v_flow ∈ [-cap,
    +cap]``).  The engine emits ``v_flow ≥ 0`` on the FORWARD arc only, so
    these arcs need a non-negative reverse auxiliary ``v_flow_back`` to
    carry sink→source flow.  This set is the union of DC-power-flow and
    non-DC ``method_2way_1var_off`` arcs (the classifier doesn't gate on
    the DC feature); ``model/core/`` declares the shared ``v_flow_back`` over
    it and ``_dc_power_flow`` consumes the same Var on the DC subset.

    Schema: ``[p, source, sink]`` in the canonical forward orientation
    (matching ``process_source_sink``).
    """
    from flextool.engine.preprocess.params._derived._process_method import _classify_process_method

    classified = _classify_process_method(source)
    if classified is None or classified.height == 0:
        return pl.DataFrame(schema={
            "p": schema_dtype(get_global_axis_enums(), "p"),
            "source": schema_dtype(get_global_axis_enums(), "source"),
            "sink": schema_dtype(get_global_axis_enums(), "sink"),
        })
    twovar_p = (classified.lazy()
        .filter(pl.col("method").is_in(list(_METHOD_2WAY_1VAR_OFF_LOCAL)))
        .select("p")
        .unique())
    canonical = process_source_sink_canonical(source).lazy().select(
        "p", "source", "sink").unique()
    return (canonical
              .join(twovar_p, on="p", how="inner")
              .select("p", "source", "sink")
              .unique()
              .sort("p", "source", "sink")
              .collect())


def flow_from_commodity_eff(source: "InputSource",
                             pss_eff: pl.DataFrame | None = None) -> pl.DataFrame:
    """``pss_eff ⋈ commodity__node`` on ``source = node`` →
    ``(p, source, sink, c)``.  Empty if either side is empty.
    """
    if pss_eff is None:
        pss_eff = process_source_sink_eff(source)
    if pss_eff.height == 0:
        return _empty({"p": pl.Utf8, "source": pl.Utf8,
                       "sink": pl.Utf8, "c": pl.Utf8})
    cn = _try_entities(source, "commodity__node")
    if cn is None:
        return _empty({"p": pl.Utf8, "source": pl.Utf8,
                       "sink": pl.Utf8, "c": pl.Utf8})
    return (pss_eff.lazy()
              .join(cn.lazy(), left_on="source", right_on="node", how="inner")
              .pipe(rename_to_axis, {"commodity": "c"})
              .select("p", "source", "sink", "c")
              .sort("p", "source", "sink", "c")
              .collect())


def flow_from_commodity_noEff(source: "InputSource",
                                pss_noEff: pl.DataFrame | None = None) -> pl.DataFrame:
    """``pss_noEff ⋈ commodity__node`` on ``source = node``."""
    if pss_noEff is None:
        pss_noEff = process_source_sink_noEff(source)
    if pss_noEff.height == 0:
        return _empty({"p": pl.Utf8, "source": pl.Utf8,
                       "sink": pl.Utf8, "c": pl.Utf8})
    cn = _try_entities(source, "commodity__node")
    if cn is None:
        return _empty({"p": pl.Utf8, "source": pl.Utf8,
                       "sink": pl.Utf8, "c": pl.Utf8})
    return (pss_noEff.lazy()
              .join(cn.lazy(), left_on="source", right_on="node", how="inner")
              .pipe(rename_to_axis, {"commodity": "c"})
              .select("p", "source", "sink", "c")
              .sort("p", "source", "sink", "c")
              .collect())


def flow_to_commodity(source: "InputSource",
                      pss: pl.DataFrame | None = None) -> pl.DataFrame:
    """``pss ⋈ commodity__node`` on ``sink = node`` →
    ``(p, source, sink, c)``.  Sink-side flow into a priced
    commodity node.
    """
    if pss is None:
        pss = process_source_sink(source)
    if pss.height == 0:
        return _empty({"p": pl.Utf8, "source": pl.Utf8,
                       "sink": pl.Utf8, "c": pl.Utf8})
    cn = _try_entities(source, "commodity__node")
    if cn is None:
        return _empty({"p": pl.Utf8, "source": pl.Utf8,
                       "sink": pl.Utf8, "c": pl.Utf8})
    return (pss.lazy()
              .join(cn.lazy(), left_on="sink", right_on="node", how="inner")
              .pipe(rename_to_axis, {"commodity": "c"})
              .select("p", "source", "sink", "c")
              .sort("p", "source", "sink", "c")
              .collect())


# ---------------------------------------------------------------------------
# §1.4 — CO2 group set Projections
# ---------------------------------------------------------------------------

def group_co2_max_period(source: "InputSource") -> pl.DataFrame:
    """Groups whose ``co2_method`` caps the emissions per period (``period``, ``price_period``,
    ``period_total``, ``price_period_total``).

    The same set as the period-cap rows of the LP (the method-gated ``solve_data/group_co2_max_period``,
    ``emit/_leaf_sets.derive_group_co2``).  A group with ``co2_max_period`` but another method has no cap
    (an input warning); a capping method without the value is an input error
    (``params/_direct.require_co2_cap_values``).

    Schema: ``[g]``.
    """
    df = _try_param(source, "group", "co2_method")
    if df is None:
        return _empty({"g": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").cast(pl.Utf8).is_in(list(CO2_MAX_PERIOD_METHODS)))
              .select(alias_to_axis("name", "g"))
              .unique()
              .sort("g")
              .collect())


# ---------------------------------------------------------------------------
# §1.5 — Indirect-conversion (CHP) Projections
# ---------------------------------------------------------------------------

_INDIRECT_CONVERSION_METHODS = ("method_indirect", "method_indirect_LP")


def process_indirect(source: "InputSource") -> pl.DataFrame:
    """Units with ``conversion_method`` in the indirect family.

    Schema: ``[p]``.
    """
    df = _try_param(source, "unit", "conversion_method")
    if df is None:
        return _empty({"p": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").is_in(_INDIRECT_CONVERSION_METHODS))
              .select(alias_to_axis("name", "p"))
              .sort("p")
              .collect())


def process_input_flows(source: "InputSource",
                          pss: pl.DataFrame | None = None,
                          process_indirect_set: pl.DataFrame | None = None) -> pl.DataFrame:
    """Indirect-process input arcs: ``pss`` filtered to ``sink == p``
    AND ``p ∈ process_indirect``.  In the indirect family the unit
    name appears as both ``p`` and ``sink`` (one row per (p, source)).

    Schema: ``[p, source, sink]``.
    """
    if pss is None:
        pss = process_source_sink(source)
    if process_indirect_set is None:
        process_indirect_set = process_indirect(source)
    if pss.height == 0 or process_indirect_set.height == 0:
        return _empty({"p": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8})
    return (pss.lazy()
              # Cross-axis compare: sink (e) vs p (p).  Per contract
              # p ⊂ e; up-cast p to e so the compare runs in Enum.
              .filter(pl.col("sink") == cast_dim(pl.col("p"), None, "e"))
              .join(process_indirect_set.lazy(), on="p", how="inner")
              .sort("p", "source", "sink")
              .collect())


def process_output_flows(source: "InputSource",
                          pss: pl.DataFrame | None = None,
                          process_indirect_set: pl.DataFrame | None = None) -> pl.DataFrame:
    """Indirect-process output arcs: ``pss`` filtered to ``source == p``
    AND ``p ∈ process_indirect``.

    Schema: ``[p, source, sink]``.
    """
    if pss is None:
        pss = process_source_sink(source)
    if process_indirect_set is None:
        process_indirect_set = process_indirect(source)
    if pss.height == 0 or process_indirect_set.height == 0:
        return _empty({"p": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8})
    return (pss.lazy()
              # Cross-axis compare: source (e) vs p (p).  Per contract
              # p ⊂ e; up-cast p to e so the compare runs in Enum.
              .filter(pl.col("source") == cast_dim(pl.col("p"), None, "e"))
              .join(process_indirect_set.lazy(), on="p", how="inner")
              .sort("p", "source", "sink")
              .collect())


def process_indirect_dt(process_indirect_set: pl.DataFrame,
                          dt: pl.DataFrame) -> pl.DataFrame:
    """``process_indirect × dt`` cross-product.  Schema: ``[p, d, t]``.
    """
    if process_indirect_set is None or process_indirect_set.height == 0:
        return _empty({"p": pl.Utf8, "d": pl.Utf8, "t": pl.Utf8})
    if dt is None or dt.height == 0:
        return _empty({"p": pl.Utf8, "d": pl.Utf8, "t": pl.Utf8})
    # Defensive re-cast: ensure d/t are canonical Enum on the cross-join
    # output (process_indirect_set carries Enum p).
    return (process_indirect_set.lazy()
              .join(dt.lazy()
                       .with_columns(alias_to_axis(pl.col("d"), "d"),
                                     alias_to_axis(pl.col("t"), "t")),
                    how="cross")
              .sort("p", "d", "t")
              .collect())


# ---------------------------------------------------------------------------
# §1.6 — Constraint sense partitions (cdt_eq / cdt_le / cdt_ge)
# ---------------------------------------------------------------------------

def cdt_filter(source: "InputSource", sense: str,
                dt: pl.DataFrame) -> pl.DataFrame | None:
    """Cross-product of constraints with the named ``sense`` and
    ``dt``.  Returns ``None`` when the partition is empty (so the caller
    can skip emitting the constraint group).

    Senses: ``equal`` / ``less_than`` / ``greater_than``.
    """
    s = _try_param(source, "constraint", "sense")
    if s is None or dt is None or dt.height == 0:
        return None
    rows = (s.lazy()
              .filter(pl.col("value") == sense)
              .select(alias_to_axis("name", "cn"))
              .collect())
    if rows.height == 0:
        return None
    # Defensive re-cast: ensure d/t are canonical Enum on the cross-join
    # output (rows carries Enum cn via alias_to_axis above).
    return (rows.lazy()
              .join(dt.lazy()
                       .with_columns(alias_to_axis(pl.col("d"), "d"),
                                     alias_to_axis(pl.col("t"), "t")),
                    how="cross")
              .sort("cn", "d", "t")
              .collect())


# ---------------------------------------------------------------------------
# §1.7 — Profile filter Projections
# ---------------------------------------------------------------------------

def _profile_filter(source: "InputSource",
                     profile_class: str,
                     dim_renames: dict[str, str],
                     out_cols: tuple[str, ...],
                     method: str) -> pl.DataFrame:
    """Filter a profile-method relationship by ``method`` value.

    ``dim_renames`` maps Spine column names → polar_high column names;
    ``out_cols`` is the projection.
    """
    df = _try_param(source, profile_class, "profile_method")
    if df is None:
        empty_schema = {c: pl.Utf8 for c in out_cols}
        return _empty(empty_schema)
    return (df.lazy()
              .filter(pl.col("value") == method)
              .pipe(rename_to_axis, dim_renames)
              .select(*out_cols)
              .sort(*out_cols)
              .collect())


def process_profile_upper(source: "InputSource") -> pl.DataFrame:
    """Unit / connection profile arcs with ``profile_method=upper_limit``.

    Schema: ``[p, source, sink, profile]``.  Each row is keyed by
    ``(p, source, sink, profile)``.  Built as the union of the
    ``unit__node__profile`` (for unit-side arcs) and
    ``connection__profile`` (for connection-side arcs)
    relationships filtered by method.

    For ``unit__node__profile`` the node is either the source (input
    arc) or the sink (output arc); the .mod resolves this from
    ``unit__inputNode`` / ``unit__outputNode``.  We replicate that by
    cross-joining with ``pss_eff`` / ``pss`` on ``(p, node)``.
    """
    return _profile_method_arc(source, "upper_limit")


def process_profile_lower(source: "InputSource") -> pl.DataFrame:
    return _profile_method_arc(source, "lower_limit")


def process_profile_fixed(source: "InputSource") -> pl.DataFrame:
    return _profile_method_arc(source, "fixed")


def _profile_method_arc(source: "InputSource", method: str) -> pl.DataFrame:
    """Internal: the ``(p, source, sink, f)`` arcs of the profile links with ``profile_method`` *method*
    (:func:`profile_arcs`).  Column ``f`` here is flextool's name for the profile."""
    return (profile_arcs(source, method)
              .select("p", "source", "sink", "f")
              .unique()
              .sort("p", "source", "sink", "f"))


def profile_arcs(source: "InputSource", method: "str | None" = None) -> pl.DataFrame:
    """The arcs of the unit and connection profile links: ``[p, source, sink, f, method, n]``, ``method`` the link's
    ``profile_method``, ``n`` the node of a ``unit__node__profile`` link (null for a connection link); only the links
    with *method* when given.  Joins the profile-method rows back to process_source_sink.

    For each ``(unit, node, profile)`` row,
    one row per arc of the unit (the collapsed arc table) that leaves the
    node (a unit__inputNode: source=node) or enters it (a
    unit__outputNode: sink=node).  A connection profile-method row maps to every arc of
    the connection, or to its arcs into the node of its
    ``connection__profile_sink`` row.
    """
    out_schema = {"p": pl.Utf8, "source": pl.Utf8,
                   "sink": pl.Utf8, "f": pl.Utf8, "method": pl.Utf8, "n": pl.Utf8}
    keep = (pl.col("value") == method) if method is not None else pl.lit(True)

    parts: list[pl.LazyFrame] = []

    # Unit profiles: unit__node__profile (by method), then map
    # node to the (unit, node) arc (input or output side).
    unp = _try_param(source, "unit__node__profile", "profile_method")
    if unp is not None:
        unp_lz = (unp.lazy()
                    .filter(keep)
                    .select("unit", "node",
                             alias_to_axis("profile", "f"),
                             pl.col("value").cast(pl.Utf8).alias("method")))
        # Input side (source=node): the unit's arcs out of the node in the collapsed arc table — (unit, node, unit)
        # for an indirect unit, the one direct arc (unit, node, output_node) for a direct unit, on which an input
        # profile acts on the output flow (reference/units.md, a unit with one input and one output; the CSV emit
        # does the same, emit._dispatchers process__source__sink__profile__profile_method_direct).  A bare
        # (unit, node, unit) for a direct unit named a flow that does not exist: the profile row had no flow and the
        # solve stopped.
        uin = _try_entities(source, "unit__inputNode")
        collapsed = None
        if uin is not None:
            collapsed = process_source_sink_collapsed(source)
            in_pf = (unp_lz
                     .join(uin.lazy(), on=["unit", "node"], how="inner")
                     .select(alias_to_axis("unit", "p"),
                             alias_to_axis("node", "source"),
                             "f", "method", pl.col("node").cast(pl.Utf8).alias("n")))
            parts.append(
                in_pf.join(collapsed.lazy(), on=["p", "source"], how="inner")
                     .select("p", "source", "sink", "f", "method", "n"))
        # Output side (sink=node).  The ``source`` slot is the unit's REAL
        # input-node, NOT the unit name: a DIRECT (constant_efficiency)
        # unit with an input node carries its output flow on the arc
        # ``v_flow[unit, input_node, output_node]`` (the preprocessing
        # ``process_source_sink`` collapses the (input × output) cross-
        # product to a single ``(p, source, sink)`` arc).  Aliasing
        # ``source = unit`` here keyed the profile_flow constraint on a
        # non-existent ``(unit, unit, node)`` arc → empty LHS → infeasible
        # ``0 == rhs`` row.  We recover the real source by joining the
        # ``(unit, output_node)`` rows back to the collapsed arc table on
        # ``(p, sink)``.  For a source-less generator
        # (``conversion_method = none``, no input node) the collapsed arc
        # IS ``(p, p, sink)`` so the recovered ``source`` equals the unit
        # name — this branch is then a byte-exact no-op for VRE units.
        uout = _try_entities(source, "unit__outputNode")
        if uout is not None:
            collapsed = process_source_sink_collapsed(source) if collapsed is None else collapsed
            out_pf = (unp_lz
                      .join(uout.lazy(), on=["unit", "node"], how="inner")
                      .select(alias_to_axis("unit", "p"),
                               alias_to_axis("node", "sink"),
                               "f", "method", pl.col("node").cast(pl.Utf8).alias("n")))
            parts.append(
                out_pf.join(collapsed.lazy(), on=["p", "sink"], how="inner")
                      .select("p", "source", "sink", "f", "method", "n"))

    # Connection profiles: connection__profile (connection, profile) on every arc of the connection, or only on the
    # arcs into the node of its connection__profile_sink row (a round_trip storage's charge or discharge profile).
    cp = _try_param(source, "connection__profile", "profile_method")
    if cp is not None:
        arcs = (cp.lazy()
                  .filter(keep)
                  .select(alias_to_axis("connection", "p"), alias_to_axis("profile", "f"),
                          pl.col("value").cast(pl.Utf8).alias("method"), pl.lit(None, dtype=pl.Utf8).alias("n"))
                  .join(process_source_sink_collapsed(source).lazy(), on="p", how="inner"))
        sinks = _try_entities(source, "connection__profile_sink")
        if sinks is not None and sinks.height > 0:
            sinks = sinks.lazy().select(alias_to_axis("connection", "p"), pl.col("node").cast(pl.Utf8).alias("__n"),
                                        alias_to_axis("profile", "f"))
            arcs = (arcs.join(sinks, on=["p", "f"], how="left")
                        .filter(pl.col("__n").is_null() | (pl.col("__n") == pl.col("sink").cast(pl.Utf8)))
                        .drop("__n"))
        parts.append(arcs.select("p", "source", "sink", "f", "method", "n"))

    if not parts:
        return _empty(out_schema)
    return (pl.concat(parts)
              .unique()
              .sort("p", "source", "sink", "f", "method", "n", nulls_last=True)
              .collect())


def profile_nodes(source: "InputSource") -> pl.DataFrame:
    """The storage state profile links (``node__profile``, the storage view's): ``[n, f, method]``, ``method`` the
    link's ``profile_method``."""
    df = _try_param(source, "node__profile", "profile_method")
    if df is None:
        return _empty({"n": pl.Utf8, "f": pl.Utf8, "method": pl.Utf8})
    return (df.lazy()
              .select(alias_to_axis("node", "n"), alias_to_axis("profile", "f"),
                      pl.col("value").cast(pl.Utf8).alias("method"))
              .unique()
              .sort("n", "f")
              .collect())


def node_profile_filter(source: "InputSource", method: str) -> pl.DataFrame:
    """Filter ``node__profile`` by ``profile_method``.

    Schema: ``[n, f]``.  Column ``f`` is flextool's name for the
    profile column.
    """
    df = _try_param(source, "node__profile", "profile_method")
    if df is None:
        return _empty({"n": pl.Utf8, "f": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") == method)
              .select(alias_to_axis("node", "n"),
                       alias_to_axis("profile", "f"))
              .sort("n", "f")
              .collect())


def node_profile_upper(source: "InputSource") -> pl.DataFrame:
    return node_profile_filter(source, "upper_limit")


def node_profile_lower(source: "InputSource") -> pl.DataFrame:
    return node_profile_filter(source, "lower_limit")


def node_profile_fixed(source: "InputSource") -> pl.DataFrame:
    return node_profile_filter(source, "fixed")


# ---------------------------------------------------------------------------
# §1.10 — Online / min_load Projections
# ---------------------------------------------------------------------------

def _online_by_startup(source: "InputSource", methods: tuple[str, ...], *, fix_in_uc: bool = False) -> pl.DataFrame:
    """Modelled units and connections whose startup method is in ``methods`` (with ``fix_in_uc``: only those whose
    ``startup_method`` is a ``_fix_in_uc`` member).  Schema: ``[p]``.

    The startup method is the classifier's (``_derived._process_method._classify_process_method``): the startup class of
    ``startup_method`` of units and connections, promoted to ``linear`` by a unit's ``minimum_time_method``;
    processes whose method triplet is not modelled are left out.  Online-ness comes from the startup method, not
    from the internal method, so a two-way connection keeps its flow shape (and ``exact`` its direction switch).
    """
    from flextool.engine.preprocess.params._derived._process_method import _classify_process_method
    classified = _classify_process_method(source)
    if classified.height == 0:
        return _empty({"p": pl.Utf8})
    return (classified.lazy()
              .filter(pl.col("startup").is_in(list(methods)) & (pl.col("fix_in_uc") | (not fix_in_uc)))
              .select(alias_to_axis("p", "p"))
              .unique()
              .sort("p")
              .collect())


def process_online(source: "InputSource") -> pl.DataFrame:
    """Units and connections with online variables: a ``startup_method`` other than ``no_startup`` (the startup
    classes ``linear`` and ``binary``), incl. the ``minimum_time_method`` promotion.  Schema: ``[p]``."""
    return _online_by_startup(source, ("linear", "binary"))


def process_online_linear(source: "InputSource") -> pl.DataFrame:
    """Units and connections with continuous online variables: ``startup_method`` ``linear`` or
    ``linear_fix_in_uc`` (the startup class ``linear``), incl. the ``minimum_time_method`` promotion.  Schema:
    ``[p]``."""
    return _online_by_startup(source, ("linear",))


def process_online_integer(source: "InputSource") -> pl.DataFrame:
    """Units and connections with whole-unit online variables: ``startup_method`` ``integer`` or
    ``integer_fix_in_uc`` (the startup class ``binary``).  Schema: ``[p]``."""
    return _online_by_startup(source, ("binary",))


def process_online_fix_in_uc(source: "InputSource") -> pl.DataFrame:
    """Units and connections with online variables whose ``startup_method`` is ``linear_fix_in_uc`` or
    ``integer_fix_in_uc``: a separate realization solve keeps their units online at the stochastic solve's value.
    Schema: ``[p]``."""
    return _online_by_startup(source, ("linear", "binary"), fix_in_uc=True)


def process_min_load_eff(source: "InputSource") -> pl.DataFrame:
    """Units with ``conversion_method='min_load_efficiency'``.  Schema: ``[p]``."""
    df = _try_param(source, "unit", "conversion_method")
    if df is None:
        return _empty({"p": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") == "min_load_efficiency")
              .select(alias_to_axis("name", "p"))
              .sort("p")
              .collect())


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
    """``[n, value]``: 1 / ``unit_conversion`` of the state node of each ``round_trip`` storage with a conversion other
    than 1 (its internal connection is a connection): the state node is in its node's unit and a group's investment,
    retirement and cumulative limits count the storage in its own (D60; ``model/_common.group_scale``).  A
    ``separate`` storage's state node is in its own unit already."""
    empty = _empty({"n": pl.Utf8, "value": pl.Float64})
    conversion = storage_unit_conversion(source).filter(pl.col("value") != 1.0)
    connections = _try_entities(source, "connection")
    if conversion.height == 0 or connections is None:
        return empty
    names = connections.select(pl.col("name").cast(pl.Utf8))["name"]
    round_trip = (storage_internal_entity(source).filter(pl.col("e").is_in(names.implode()))
                  .select("storage").unique())
    out = (storage_state_node(source).join(round_trip, on="storage", how="semi")
           .join(conversion, on="storage", how="inner")
           .select("n", value=1.0 / pl.col("value")).sort("n"))
    return out if out.height > 0 else empty


def storage_internal_entity(source: "InputSource") -> pl.DataFrame:
    """The internal entities of the built-in storages (the storage view's ``storage__internal_entity``), which the
    outputs hide from the node, unit and connection tables.  Schema: ``[storage, e]``."""
    return _storage_pairs(source, "storage__internal_entity", "entity", "e")


def storage_tie(source: "InputSource") -> pl.DataFrame:
    """The internal processes (connection or units) and state node of each built-in storage whose flow and energy
    capacities are invested and retired together (the storage view's ``storage__tie``; ``model/_storage_ties.py``).
    Schema: ``[p, n]``."""
    return _internal_pairs(source, "storage__tie", ("process", "p"), ("node", "n"))


def storage_combined_limit(source: "InputSource") -> pl.DataFrame:
    """The internal processes of each built-in storage with ``charge_discharge_method`` ``combined_limit`` (the
    storage view's ``storage__combined_limit``; ``model/core/_flows.py``).  Schema: ``[storage, p]``."""
    return _internal_pairs(source, "storage__combined_limit", ("storage", "storage"), ("process", "p"))


def storage_exclusive(source: "InputSource") -> pl.DataFrame:
    """The two units of each ``separate`` storage with ``charge_discharge_method`` ``exclusive_mip`` (the storage
    view's ``storage__exclusive``; ``model/_exact.py``).  Schema: ``[storage, p]``."""
    return _internal_pairs(source, "storage__exclusive", ("storage", "storage"), ("process", "p"))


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


# ---------------------------------------------------------------------------
# §1.14 — Group-level slack Projections
# ---------------------------------------------------------------------------

def _group_yes(source: "InputSource", parameter_name: str) -> pl.DataFrame:
    """Distinct groups where the boolean param is ``yes``.  Schema: ``[g]``."""
    df = _try_param(source, "group", parameter_name)
    if df is None:
        return _empty({"g": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") == "yes")
              .select(alias_to_axis("name", "g"))
              .unique()
              .sort("g")
              .collect())


def _group_param_equals(
    source: "InputSource", parameter_name: str, match: str
) -> pl.DataFrame:
    """Distinct groups where ``parameter_name`` equals ``match``.  Schema: ``[g]``."""
    df = _try_param(source, "group", parameter_name)
    if df is None:
        return _empty({"g": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") == match)
              .select(alias_to_axis("name", "g"))
              .unique()
              .sort("g")
              .collect())


def groupCapacityMargin(source: "InputSource") -> pl.DataFrame:
    """Groups with a capacity margin: ``capacity_margin_method`` absolute or relative_of_peak_demand.  Schema: ``[g]``."""
    df = _try_param(source, "group", "capacity_margin_method")
    if df is None:
        return _empty({"g": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").is_in(["absolute", "relative_of_peak_demand"]))
              .select(alias_to_axis("name", "g"))
              .unique()
              .sort("g")
              .collect())


def groupCapacityMarginAbsolute(source: "InputSource") -> pl.DataFrame:
    """Groups whose margin is ``capacity_margin_absolute`` MW (``capacity_margin_method = absolute``).  Schema: ``[g]``."""
    return _group_param_equals(source, "capacity_margin_method", "absolute")


def groupCapacityMarginRelative(source: "InputSource") -> pl.DataFrame:
    """Groups whose margin is ``capacity_margin_relative`` times their peak demand (``capacity_margin_method =
    relative_of_peak_demand``).  Schema: ``[g]``."""
    return _group_param_equals(source, "capacity_margin_method", "relative_of_peak_demand")


def groupInertia(source: "InputSource") -> pl.DataFrame:
    return _group_yes(source, "has_inertia")


def groupNonSync(source: "InputSource") -> pl.DataFrame:
    return _group_yes(source, "has_non_synchronous")


def groupStochastic(source: "InputSource") -> pl.DataFrame:
    return _group_yes(source, "include_stochastics")


def group_node(source: "InputSource") -> pl.DataFrame:
    """Membership ``group__node``.  Schema: ``[g, n]``."""
    return _group_node_class(source, "group__node")


def group_follow_node(source: "InputSource") -> pl.DataFrame:
    """A built-in storage's state node in the groups of its node (the storage view's ``group__follow_node``), read
    only by the structural group roles (``flex_data.structural_group_node``).  Schema: ``[g, n]``."""
    return _group_node_class(source, "group__follow_node")


def _group_node_class(source: "InputSource", cls: str) -> pl.DataFrame:
    df = _try_entities(source, cls)
    if df is None:
        return _empty({"g": pl.Utf8, "n": pl.Utf8})
    return (df.lazy()
              .pipe(rename_to_axis, {"group": "g", "node": "n"})
              .select("g", "n")
              .sort("g", "n")
              .collect())


def process_unit(source: "InputSource") -> pl.DataFrame:
    """Unit-typed processes (excludes connections).  Schema: ``[p]``."""
    df = _try_entities(source, "unit")
    if df is None:
        return _empty({"p": pl.Utf8})
    return (df.lazy()
              .pipe(rename_to_axis, {"name": "p"})
              .select("p")
              .sort("p")
              .collect())


def process_sink_inertia(source: "InputSource") -> pl.DataFrame:
    """Output-arcs with non-zero ``inertia_constant``.  Schema: ``[p, sink]``."""
    df = _try_param(source, "unit__outputNode", "inertia_constant")
    if df is None:
        return _empty({"p": pl.Utf8, "sink": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") != 0)
              .pipe(rename_to_axis, {"unit": "p", "node": "sink"})
              .select("p", "sink")
              .sort("p", "sink")
              .collect())


def process_source_inertia(source: "InputSource") -> pl.DataFrame:
    """Input-arcs with non-zero ``inertia_constant``.  Schema: ``[p, source]``."""
    df = _try_param(source, "unit__inputNode", "inertia_constant")
    if df is None:
        return _empty({"p": pl.Utf8, "source": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") != 0)
              .pipe(rename_to_axis, {"unit": "p", "node": "source"})
              .select("p", "source")
              .sort("p", "source")
              .collect())


def process_sink_nonSync(source: "InputSource") -> pl.DataFrame:
    """Arcs whose infeed counts as non-synchronous.  Schema: ``[p, sink]``.

    process_sink_nonSync = {(u, n) : unit__outputNode (u, n) with is_non_synchronous = yes}
                         ∪ {(c, n) : connection c with is_DC = yes, n either node of its connection__node__node}
    (flextool.mod l.1980–1985, ``emit/_mid_sets.derive_process__sink_nonSync``).  A DC connection's flow
    into either of its nodes is non-synchronous.  ``connection.is_DC`` is read directly: the FlexData field
    ``connection_dc_power_flow`` is a different set (DC power-flow lines).
    """
    parts: list[pl.LazyFrame] = []
    df = _try_param(source, "unit__outputNode", "is_non_synchronous")
    if df is not None:
        parts.append(df.lazy()
                     .filter(pl.col("value") == "yes")
                     .pipe(rename_to_axis, {"unit": "p", "node": "sink"})
                     .select("p", "sink"))
    dc = _try_param(source, "connection", "is_DC")
    cnn = _try_entities(source, "connection__node__node")
    if dc is not None and cnn is not None:
        dc_names = dc.filter(pl.col("value") == "yes").get_column("name").cast(pl.Utf8).implode()
        conn = cnn.lazy().filter(pl.col("connection").cast(pl.Utf8).is_in(dc_names))
        for end in ("node_1", "node_2"):
            parts.append(conn.select(alias_to_axis("connection", "p"), alias_to_axis(end, "sink")))
    if not parts:
        return _empty({"p": pl.Utf8, "sink": pl.Utf8})
    return pl.concat(parts, how="vertical").unique().sort("p", "sink").collect()


# ---------------------------------------------------------------------------
# §1.15 — Reserves
# ---------------------------------------------------------------------------

def reserve_upDown_group(source: "InputSource") -> pl.DataFrame:
    """Distinct ``(r, ud, g)`` tuples for reserves with a ``reserve_method``
    other than ``no_reserve`` (the active reserve subset; the same set as
    ``emit/_leaf_sets.derive_reserve_upDown_group``).  A
    ``reserve__upDown__group`` without an explicit method gets the schema
    default ``no_reserve`` from the source, so it is left out as well.  A
    ``no_reserve`` group has no requirement, so it gets no shortfall
    variable or reserve rows.

    Schema: ``[r, ud, g]``.
    """
    df = _try_param(source, "reserve__upDown__group", "reserve_method")
    if df is None:
        return _empty({"r": pl.Utf8, "ud": pl.Utf8, "g": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").cast(pl.Utf8) != RESERVE_NO_RESERVE)
              .pipe(rename_to_axis, {"reserve": "r", "upDown": "ud", "group": "g"})
              .select("r", "ud", "g")
              .unique()
              .sort("r", "ud", "g")
              .collect())


def reserve_upDown_group_method(source: "InputSource", method: str) -> pl.DataFrame:
    """``reserve__upDown__group`` rows whose ``reserve_method`` belongs to partition ``method``.

    ``method`` is the partition name (``timeseries`` / ``dynamic`` / ``n_1``); a group belongs to every
    partition its method names (``RESERVE_METHODS_BY_PARTITION``: ``timeseries_and_dynamic`` is in
    timeseries and dynamic, ``all`` in all three, ``no_reserve`` in none).  The ``method`` column keeps
    the authored value, as the solve_data CSV partition does.
    """
    allowed = RESERVE_METHODS_BY_PARTITION[method]
    df = _try_param(source, "reserve__upDown__group", "reserve_method")
    if df is None:
        return _empty({"r": pl.Utf8, "ud": pl.Utf8, "g": pl.Utf8,
                       "method": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").is_in(sorted(allowed)))
              .pipe(rename_to_axis, {"reserve": "r", "upDown": "ud", "group": "g",
                        "value": "method"})
              .select("r", "ud", "g", "method")
              .sort("r", "ud", "g")
              .collect())


def process_reserve_upDown_node_active(source: "InputSource") -> pl.DataFrame:
    """Union of ``reserve__upDown__unit__node`` and
    ``reserve__upDown__connection__node`` membership.

    Schema: ``[p, r, ud, n]``.
    """
    parts: list[pl.LazyFrame] = []
    u = _try_entities(source, "reserve__upDown__unit__node")
    if u is not None:
        parts.append(u.lazy().select(
            alias_to_axis("unit", "p"),
            alias_to_axis("reserve", "r"),
            alias_to_axis("upDown", "ud"),
            alias_to_axis("node", "n"),
        ))
    c = _try_entities(source, "reserve__upDown__connection__node")
    if c is not None:
        parts.append(c.lazy().select(
            alias_to_axis("connection", "p"),
            alias_to_axis("reserve", "r"),
            alias_to_axis("upDown", "ud"),
            alias_to_axis("node", "n"),
        ))
    if not parts:
        return _empty({"p": pl.Utf8, "r": pl.Utf8, "ud": pl.Utf8, "n": pl.Utf8})
    return (pl.concat(parts).unique().sort("p", "r", "ud", "n").collect())


def _process_reserve_upDown_node_filter(source: "InputSource",
                                          parameter_name: str) -> pl.DataFrame:
    """Union the per-(p, r, ud, n) parameter across the two relationship
    classes, filter to non-zero values, project to membership.
    """
    parts: list[pl.LazyFrame] = []
    u = _try_param(source, "reserve__upDown__unit__node", parameter_name)
    if u is not None:
        parts.append(u.lazy()
                       .filter(pl.col("value") != 0)
                       .select(
                           alias_to_axis("unit", "p"),
                           alias_to_axis("reserve", "r"),
                           alias_to_axis("upDown", "ud"),
                           alias_to_axis("node", "n"),
                       ))
    c = _try_param(source, "reserve__upDown__connection__node", parameter_name)
    if c is not None:
        parts.append(c.lazy()
                       .filter(pl.col("value") != 0)
                       .select(
                           alias_to_axis("connection", "p"),
                           alias_to_axis("reserve", "r"),
                           alias_to_axis("upDown", "ud"),
                           alias_to_axis("node", "n"),
                       ))
    if not parts:
        return _empty({"p": pl.Utf8, "r": pl.Utf8, "ud": pl.Utf8, "n": pl.Utf8})
    return (pl.concat(parts).unique().sort("p", "r", "ud", "n").collect())


def process_reserve_upDown_node_increase_reserve_ratio(source: "InputSource") -> pl.DataFrame:
    return _process_reserve_upDown_node_filter(source, "increase_reserve_ratio")


def process_reserve_upDown_node_large_failure_ratio(source: "InputSource") -> pl.DataFrame:
    return _process_reserve_upDown_node_filter(source, "large_failure_ratio")


# ---------------------------------------------------------------------------
# §1.16 — Cumulative / group-invest Projections
# ---------------------------------------------------------------------------

# Mirror ``invest_total_sets.py:25-32``.
_INVEST_METHODS_INVEST_TOTAL: frozenset[str] = frozenset((
    "invest_total", "invest_period_total",
    "invest_retire_total", "invest_retire_period_total",
))
_INVEST_METHODS_DIVEST_TOTAL: frozenset[str] = frozenset((
    "retire_total", "retire_period_total",
    "invest_retire_total", "invest_retire_period_total",
))
# Mirror ``_mid_sets.py:673`` / the schema's ``invest_methods`` enum.
_CUMULATIVE_METHODS: frozenset[str] = frozenset(("cumulative_limits",))


def _g_invest_method_filter(source: "InputSource",
                              allowed: frozenset[str]) -> pl.DataFrame:
    """Distinct groups whose ``invest_method`` is in ``allowed``.  Schema: ``[g]``.

    Group analogue of :func:`_e_invest_method_filter`: the old
    ``g_invest_total`` / ``g_divest_total`` / ``g_invest_cumulative`` projections picked up any
    group with a positive ``invest_max_total`` / ``retire_max_total`` / ``invest_max_cumulative``
    value, regardless of ``invest_method`` — a group with a max total but a non-total method got
    total rows it never asked for, and a total-method group with only a min total lost its min row
    once another group set a max.  Filtering by method instead (as the CSV-emit reference's
    ``emit_invest_total_sets`` already does) fixes both.
    """
    df = _try_param(source, "group", "invest_method")
    if df is None:
        return _empty({"g": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").is_in(list(allowed)))
              .select(alias_to_axis("name", "g"))
              .unique().sort("g").collect())


def _e_invest_method_filter(source: "InputSource",
                              allowed: frozenset[str]) -> pl.DataFrame:
    """Distinct entities (across unit/node/connection) whose
    ``invest_method`` is in ``allowed``.  Schema: ``[e]``.

    Mirrors ``invest_total_sets.py:74-90``: ``e_invest_total`` is the
    intersection of ``entityInvest`` (allowed-invest method enum) with
    the ``INVEST_TOTAL`` enum subset.
    """
    parts: list[pl.LazyFrame] = []
    for cls in ("unit", "node", "connection"):
        df = _try_param(source, cls, "invest_method")
        if df is None:
            continue
        parts.append(df.lazy()
                       .filter(pl.col("value").is_in(list(allowed)))
                       .select(alias_to_axis("name", "e")))
    if not parts:
        return _empty({"e": pl.Utf8})
    return pl.concat(parts).unique().sort("e").collect()


def e_invest_total(source: "InputSource") -> pl.DataFrame:
    """Entities whose ``invest_method`` ∈ INVEST_TOTAL enum subset.

    Mirrors flextool's ``invest_total_sets.write_invest_total_sets`` —
    filters ``entity__invest_method`` by the four
    ``invest_total / invest_period_total / invest_retire_total /
    invest_retire_period_total`` enum values.
    """
    return _e_invest_method_filter(source, _INVEST_METHODS_INVEST_TOTAL)


def e_divest_total(source: "InputSource") -> pl.DataFrame:
    """Entities whose ``invest_method`` ∈ DIVEST_TOTAL enum subset."""
    return _e_invest_method_filter(source, _INVEST_METHODS_DIVEST_TOTAL)


def group_entity(source: "InputSource") -> pl.DataFrame:
    """Union of ``group__node``, ``group__unit``, ``group__connection`` and the storage view's
    ``group__storage_node`` (a storage's node in the investment, retirement and cumulative limits of a group).

    Schema: ``[g, e]``.
    """
    parts: list[pl.LazyFrame] = []
    _enums = get_global_axis_enums()
    for cls, dim in (("group__node", "node"),
                      ("group__storage_node", "node"),
                      ("group__unit", "unit"),
                      ("group__connection", "connection")):
        df = _try_entities(source, cls)
        if df is None:
            continue
        parts.append(df.lazy().select(
            alias_to_axis("group", "g"),
            # cast across class-specific enum into the entity-union ``e``
            # enum so concat across (group__node, group__unit,
            # group__connection) lines up on a single dtype.
            alias_to_axis(pl.col(dim), "e"),
        ))
    if not parts:
        return _empty({"g": pl.Utf8, "e": pl.Utf8})
    out = pl.concat(parts).unique().sort("g", "e").collect()
    if _enums is not None:
        out = cast_frame_axes(out, _enums)
    return out


def group_process_node(source: "InputSource") -> pl.DataFrame:
    """Union of ``group__unit__node`` and ``group__connection__node``.

    Schema: ``[g, p, n]``.
    """
    parts: list[pl.LazyFrame] = []
    u = _try_entities(source, "flowGroup__unit__node")
    if u is not None:
        parts.append(
            u.lazy().pipe(rename_to_axis,
                           {"flowGroup": "g", "unit": "p", "node": "n"})
                    .select("g", "p", "n"),
        )
    c = _try_entities(source, "flowGroup__connection__node")
    if c is not None:
        parts.append(
            c.lazy().pipe(rename_to_axis,
                           {"flowGroup": "g", "connection": "p", "node": "n"})
                    .select("g", "p", "n"),
        )
    if not parts:
        return _empty({"g": pl.Utf8, "p": pl.Utf8, "n": pl.Utf8})
    return pl.concat(parts).unique().sort("g", "p", "n").collect()


def g_invest_total(source: "InputSource") -> pl.DataFrame:
    """Groups whose ``invest_method`` ∈ INVEST_TOTAL enum subset (method-gated, not
    "any group with a positive invest_max_total")."""
    return _g_invest_method_filter(source, _INVEST_METHODS_INVEST_TOTAL)


def g_divest_total(source: "InputSource") -> pl.DataFrame:
    """Groups whose ``invest_method`` ∈ DIVEST_TOTAL enum subset."""
    return _g_invest_method_filter(source, _INVEST_METHODS_DIVEST_TOTAL)


def g_invest_cumulative(source: "InputSource") -> pl.DataFrame:
    """Groups whose ``invest_method`` is ``cumulative_limits`` (method-gated, not "any
    group with a positive off-schema invest_max_cumulative")."""
    return _g_invest_method_filter(source, _CUMULATIVE_METHODS)


# NB: the instant-flow constraint support (``gdt_*InstantFlow``) used to
# live here as a raw-source projection, but it mis-detected the index
# axis by column name — silently dropping Spine's silent-default ``"x"``
# index_name and constant maps, and crashing on pure period maps (no
# ``t`` column to select).  The ``(g, d, t)`` support is now derived
# directly from the resolved ``pdt_*_instant_flow`` cap inside
# ``_cumulative_invest._eq_instant_flow``, which routes shape detection
# through ``_param_shapes.resolve_param_shape``.


# ---------------------------------------------------------------------------
# §1.17 — Delayed processes
# ---------------------------------------------------------------------------

def process_delayed(source: "InputSource") -> pl.DataFrame:
    """Units with a non-zero ``delay``.

    Non-empty rows yield membership.  Schema: ``[p]``.  A connection
    ``delay`` is not implemented and is ignored (``input_derivation``
    warns about it), so connections are never delayed.
    """
    parts: list[pl.LazyFrame] = []
    for cls in ("unit",):
        df = _try_param(source, cls, "delay")
        if df is None:
            continue
        parts.append(df.lazy()
                       .filter(pl.col("value") != 0)
                       .select(alias_to_axis("name", "p")))
    if not parts:
        return _empty({"p": pl.Utf8})
    return pl.concat(parts).unique().sort("p").collect()


def process_source_delayed(source: "InputSource",
                            pss: pl.DataFrame | None = None,
                            process_delayed_set: pl.DataFrame | None = None) -> pl.DataFrame:
    """Source-side arcs of delayed processes.  Schema: ``[p, source]``."""
    if pss is None:
        pss = process_source_sink(source)
    if process_delayed_set is None:
        process_delayed_set = process_delayed(source)
    if pss.height == 0 or process_delayed_set.height == 0:
        return _empty({"p": pl.Utf8, "source": pl.Utf8})
    return (pss.lazy()
              .join(process_delayed_set.lazy(), on="p", how="inner")
              .select("p", "source")
              .unique()
              .sort("p", "source")
              .collect())


def process_source_undelayed(source: "InputSource",
                              pss: pl.DataFrame | None = None,
                              process_delayed_set: pl.DataFrame | None = None) -> pl.DataFrame:
    """Source-side arcs of NON-delayed processes.  Schema: ``[p, source]``."""
    if pss is None:
        pss = process_source_sink(source)
    if process_delayed_set is None:
        process_delayed_set = process_delayed(source)
    if pss.height == 0:
        return _empty({"p": pl.Utf8, "source": pl.Utf8})
    return (pss.lazy()
              .join(process_delayed_set.lazy(), on="p", how="anti")
              .select("p", "source")
              .unique()
              .sort("p", "source")
              .collect())


def process_source_sink_delayed(source: "InputSource",
                                  pss: pl.DataFrame | None = None,
                                  process_delayed_set: pl.DataFrame | None = None) -> pl.DataFrame:
    """Full pss tuples of delayed processes.  Schema: ``[p, source, sink]``."""
    if pss is None:
        pss = process_source_sink(source)
    if process_delayed_set is None:
        process_delayed_set = process_delayed(source)
    if pss.height == 0 or process_delayed_set.height == 0:
        return _empty({"p": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8})
    return (pss.lazy()
              .join(process_delayed_set.lazy(), on="p", how="inner")
              .sort("p", "source", "sink")
              .collect())


def process_source_sink_undelayed(source: "InputSource",
                                    pss: pl.DataFrame | None = None,
                                    process_delayed_set: pl.DataFrame | None = None) -> pl.DataFrame:
    """Full pss tuples of NON-delayed processes.  Schema: ``[p, source, sink]``."""
    if pss is None:
        pss = process_source_sink(source)
    if process_delayed_set is None:
        process_delayed_set = process_delayed(source)
    if pss.height == 0:
        return _empty({"p": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8})
    return (pss.lazy()
              .join(process_delayed_set.lazy(), on="p", how="anti")
              .sort("p", "source", "sink")
              .collect())


# ---------------------------------------------------------------------------
# §1.19 — Commodity ladder Projections
# ---------------------------------------------------------------------------

_LADDER_METHODS = ("price_ladder_annual", "price_ladder_cumulative")


def commodity_with_ladder(source: "InputSource") -> pl.DataFrame:
    """Commodities with ``price_method`` in the ladder family.  Schema: ``[c]``."""
    df = _try_param(source, "commodity", "price_method")
    if df is None:
        return _empty({"c": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").is_in(_LADDER_METHODS))
              .select(alias_to_axis("name", "c"))
              .sort("c")
              .collect())


def commodity_with_ladder_annual(source: "InputSource") -> pl.DataFrame:
    df = _try_param(source, "commodity", "price_method")
    if df is None:
        return _empty({"c": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") == "price_ladder_annual")
              .select(alias_to_axis("name", "c"))
              .sort("c")
              .collect())


def commodity_with_ladder_cumulative(source: "InputSource") -> pl.DataFrame:
    df = _try_param(source, "commodity", "price_method")
    if df is None:
        return _empty({"c": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") == "price_ladder_cumulative")
              .select(alias_to_axis("name", "c"))
              .sort("c")
              .collect())


def _commodity_tier_pairs(source: "InputSource", parameter_name: str) -> pl.DataFrame:
    """Distinct ``(c, i)`` pairs of a price-ladder parameter, read by shape at every depth it is
    authored (:func:`._param_shapes.resolve_facet_groups`), never by column name — a depth-2 ladder
    (``tier -> {price, quantity}``) has no ``period`` column at all, and an ``x``-labelled ladder has no
    ``tier`` column either (the reader names the tier level ``x`` / ``x_2`` too when its own
    ``index_name`` is unset), so a literal ``"tier" in cols`` check missed both and left this empty.
    """
    groups = resolve_facet_groups(source, "commodity", parameter_name)
    if not groups:
        return _empty({"c": pl.Utf8, "i": pl.Utf8})
    ent_col = groups[0].entity_dim_columns[0]
    frames = [facet_long_frame(g, None) for g in groups]
    long = pl.concat(frames, how="diagonal_relaxed")
    return (long.lazy()
              .pipe(rename_to_axis, {ent_col: "c"})
              .select("c", "i")
              .unique()
              .sort("c", "i")
              .collect())


def commodity__tier_ann(source: "InputSource") -> pl.DataFrame:
    """Distinct ``(c, i)`` pairs from the annual price ladder.

    Schema: ``[c, i]``.  ``commodity.price_ladder_annual`` is a depth-2 Map(tier → {price, quantity})
    (the same ladder in every model period) OR a depth-3 Map(period → tier → {price, quantity}); either
    way every tier of every commodity that authors this parameter is included, independently of the
    active solve's periods (the depth-2 form's per-period cross-join is the emit's job, not this
    membership projection's).
    """
    return _commodity_tier_pairs(source, "price_ladder_annual")


def commodity__tier_cum(source: "InputSource") -> pl.DataFrame:
    """Distinct ``(c, i)`` pairs from the cumulative price ladder (depth-2 only)."""
    return _commodity_tier_pairs(source, "price_ladder_cumulative")


# ---------------------------------------------------------------------------
# Catalog (used by parity tests)
# ---------------------------------------------------------------------------

# Reclassified-Derived list (audit row says "P" but the helper actually
# requires method-aware preprocessing — see flextool's
# preprocessing/process_arc_unions.py 10-way union of method-specific
# arc tuples.  Flagged for Γ.3.):
#   process_source_sink, process_source_sink_eff, process_source_sink_noEff
#   flow_to_commodity, flow_from_commodity_eff, flow_from_commodity_noEff
#   flow_from_co2_priced/_capped (use the eff/noEff partitions)
#   process_indirect, process_input_flows, process_output_flows, process_indirect_dt
#   process_source_delayed, process_source_undelayed,
#   process_source_sink_delayed, process_source_sink_undelayed,
#   pdt_online_linear / pdt_online_integer (depend on p_online_dt — Derived)
#   p_online_dt itself (block-aware — Derived)
#
# These are still implemented in this module (taking pre-built ``pss`` /
# ``process_indirect_set`` / ``process_delayed_set`` arguments) so they
# can be invoked once the prerequisite Derived frames land in Γ.3 — but
# they are NOT wired into ``apply_projection_params``.

# Mapping: FlexData field → callable taking only ``source``.  These are
# clean, source-only Projections — no dependencies on Derived state.
SIMPLE_PROJECTIONS: dict[str, callable] = {
    "nodeBalance": nodeBalance,
    "nodeState": nodeState,
    "storage_state_node": storage_state_node,
    "storage_internal_entity": storage_internal_entity,
    "storage_unit_conversion": storage_unit_conversion,
    "storage_group_scale": storage_group_scale,
    "storage_tie": storage_tie,
    "storage_combined_limit": storage_combined_limit,
    "storage_exclusive": storage_exclusive,
    "connection_cost_sink": connection_cost_sink,
    "process_unit": process_unit,
    "process_min_load_eff": process_min_load_eff,
    "process_online": process_online,
    "process_online_linear": process_online_linear,
    "process_online_integer": process_online_integer,
    "process_online_fix_in_uc": process_online_fix_in_uc,
    "process_delayed": process_delayed,
    # Every storage_bind_* set (plain and blended) is derived authoritatively in
    # ``flex_data._load_storage._load_storage`` from the per-solve
    # ``solve_data/node__storage_binding_method`` frame, so that the
    # cascade-applied silent downgrade
    # (``_run_model._rp_methods._downgrade_rp_methods_for_non_rp_solve``) is honoured.
    # A DB-source projection of the raw method would drop the downgraded
    # nodes (item 127: a downgraded bind_within_solve_blended_weights node
    # lost its storage chain next to plain bind_within_solve nodes).  The
    # helper :func:`storage_bind_within_solve_blended_weights` remains
    # exported below for callers that want raw DB-source projection (e.g.
    # diagnostics), but is not wired here.
    "storage_fix_start": storage_fix_start,
    "storage_fix_end": storage_fix_end,
    "n_fix_storage_quantity": n_fix_storage_quantity,
    "groupCapacityMargin": groupCapacityMargin,
    "groupInertia": groupInertia,
    "groupNonSync": groupNonSync,
    "groupStochastic": groupStochastic,
    "group_node": group_node,
    "group_follow_node": group_follow_node,
    "group_entity": group_entity,
    "group_process_node": group_process_node,
    "group_co2_max_period": group_co2_max_period,
    "process_sink_inertia": process_sink_inertia,
    "process_source_inertia": process_source_inertia,
    "process_sink_nonSync": process_sink_nonSync,
    "node_profile_upper": node_profile_upper,
    "node_profile_lower": node_profile_lower,
    "node_profile_fixed": node_profile_fixed,
    # Δ.29 — process_profile_upper / _lower / _fixed.  The (p, source, sink, f)
    # tuple the slow path's ``_load_profiles`` reconstructs from
    # ``process__source__sink__profile__profile_method.csv`` (itself a
    # 4-way union over ``profileProcess`` connection/direct + indirect
    # source/sink helpers — preprocessing/process_arc_unions.py:1837-1851)
    # is exactly what ``_profile_method_arc`` rebuilds via the
    # ``unit__node__profile`` × ``unit__inputNode`` / ``unit__outputNode``
    # join.  Direct units with a single side (no source OR no sink) — the
    # common VRE case (wind_X with method_1way_1var_off, no source) —
    # land on the output-side branch (``source=unit, sink=node``) which
    # matches the ``no_source_arcs`` partition of
    # :func:`process_source_sink_canonical`.  Connection-side profiles
    # are covered via ``connection__profile`` × the connection's arcs.
    # Without this wiring on the fast path the wind upper-limit cap is
    # absent → the LP satisfies demand from unconstrained wind → coal
    # flow stays at 0 → obj=0 (Δ.28's gap diagnosis).
    "process_profile_upper": process_profile_upper,
    "process_profile_lower": process_profile_lower,
    "process_profile_fixed": process_profile_fixed,
    "reserve_upDown_group": reserve_upDown_group,
    # process_reserve_upDown_node_active / _increase_reserve_ratio /
    # _large_failure_ratio are reclassified Derived: their CSV-side
    # values are intersected with the per-(d, t) reservation > 0
    # "active" set, which itself depends on pdtReserve_upDown_group_
    # reservation (a Direct-Param-fed cascade, Derived in our scope).
    # See preprocessing/reserve_calc_params.py:237 for the gate.
    "e_invest_total": e_invest_total,
    "e_divest_total": e_divest_total,
    "g_invest_total": g_invest_total,
    "g_divest_total": g_divest_total,
    "g_invest_cumulative": g_invest_cumulative,
    "commodity_with_ladder": commodity_with_ladder,
    "commodity_with_ladder_annual": commodity_with_ladder_annual,
    "commodity_with_ladder_cumulative": commodity_with_ladder_cumulative,
    "commodity__tier_ann": commodity__tier_ann,
    "commodity__tier_cum": commodity__tier_cum,
    # Δ.17c Gap D — process_source_sink × ramp_method partitions.
    "process_source_sink_ramp_limit_source_up":
        process_source_sink_ramp_limit_source_up,
    "process_source_sink_ramp_limit_source_down":
        process_source_sink_ramp_limit_source_down,
    "process_source_sink_ramp_limit_sink_up":
        process_source_sink_ramp_limit_sink_up,
    "process_source_sink_ramp_limit_sink_down":
        process_source_sink_ramp_limit_sink_down,
    "process_source_sink_ramp_cost":
        process_source_sink_ramp_cost,
    # method_2way_1var_off arcs — need a non-negative reverse auxiliary
    # ``v_flow_back`` to carry sink→source flow (the engine emits
    # ``v_flow ≥ 0`` forward-only).  Union of DC + non-DC arcs.
    "process_source_sink_2way_1var":
        process_source_sink_2way_1var,
}


# Set projections whose empty result means "no member" (field set to None), not "keep the seed".
_AUTHORITATIVE_SETS: tuple[str, ...] = (
    # Complete reads of the storage view's classes (outputs only): no row means no storage.
    "storage_state_node", "storage_internal_entity", "storage_unit_conversion", "storage_group_scale", "storage_tie", "storage_combined_limit", "storage_exclusive",
    "connection_cost_sink", "group_follow_node",
    "groupCapacityMargin", "groupInertia", "groupNonSync",
    "process_online", "process_online_linear", "process_online_integer", "process_online_fix_in_uc",
    "process_sink_nonSync",
    # Method-gated (invest_method), a complete read of entity__invest_method —
    # "nothing in the DB" must not fall back to a stale/wrong seed.
    "g_invest_total", "g_divest_total", "g_invest_cumulative",
    # Gated by ramp_cost > 0 (ramp_cost_arc_frame): "no priced arc" must not fall back to a seed.
    "process_source_sink_ramp_cost",
    # Gated by ramp_method (ramp_limit / both) and ramp_speed_* > 0 (_ramp_limit_set), complete reads like the seed
    # (emit._arc_unions._compute_ramp_family): "no limited arc" must not fall back to a seed.
    "process_source_sink_ramp_limit_source_up", "process_source_sink_ramp_limit_source_down",
    "process_source_sink_ramp_limit_sink_up", "process_source_sink_ramp_limit_sink_down",
    # Complete reads of unit__node__profile / connection__profile by profile_method, on the arcs of the collapsed
    # arc table: a seed built from another classification must not leave a profile row on an arc the model lacks.
    "process_profile_upper", "process_profile_lower", "process_profile_fixed",
    # Method-gated (co2_method / reserve_method), complete reads: with no period cap / only no_reserve
    # groups the seed is empty too, so a stale seed must not come back.
    "group_co2_max_period", "reserve_upDown_group",
    # Non-zero inertia_constant arcs: the seed (_group_slack._read_inertia_constants) drops the zero
    # constants too, so an empty projection always meets an empty seed.
    "process_sink_inertia", "process_source_inertia",
)


# Set projections whose empty result is kept as an empty frame: "the DB has no member" differs from "not
# loaded" (None).  process_unit: without units every process is a connection (model._reserve connection rows;
# None keeps the process-generic coupling of hand-built data).
_EMPTY_KEPT_SETS: tuple[str, ...] = ("process_unit",)


def apply_projection_params(source: "InputSource",
                              flex_data: object) -> None:
    """Apply the DB-direct construction for Γ.2 Projection Params,
    mutating ``flex_data`` in place.

    Δ.12b — defensive ``try / except: continue`` removed; helper
    exceptions propagate.  The
    ``if v is None or v.height == 0: continue`` guard is retained:
    SIMPLE_PROJECTIONS' SET-frame helpers may return empty when the
    source has rows for a class but none match the projection's
    membership filter, in which case we want to keep the seed's
    populated value rather than zero it out.  Per-helper coverage
    audits (Δ.12-drop preparation) will fold this into helper-side
    "produce-or-raise" once each helper's empty-vs-None semantics
    are pinned.

    The sets in :data:`_AUTHORITATIVE_SETS` are the exception: an empty
    projection sets the field to None.  Their seed may mean something else
    (the group sets were once derived from the limit values), and a
    method / flag / value set read from the DB is complete, so "nothing in
    the DB" must not fall back to the seed.
    """
    # First pass: simple no-deps projections.
    for field_name, fn in SIMPLE_PROJECTIONS.items():
        v = fn(source)
        if v is None or (hasattr(v, "height") and v.height == 0):
            if field_name in _AUTHORITATIVE_SETS:
                setattr(flex_data, field_name, None)
            elif field_name in _EMPTY_KEPT_SETS and v is not None:
                # The DB says "no member": keep the empty frame (not None, which means "not loaded").
                setattr(flex_data, field_name, v)
            continue
        setattr(flex_data, field_name, v)

    # Second pass: projections that need ``dt`` from the CSV-loaded
    # FlexData — they overlay the CSV value of the dependent fields.
    dt = getattr(flex_data, "dt", None)

    # cdt_eq / cdt_le / cdt_ge — only emit when DB has constraints.
    if dt is not None:
        for sense, field_name in (("equal", "cdt_eq"),
                              ("less_than", "cdt_le"),
                              ("greater_than", "cdt_ge")):
            cdt = cdt_filter(source, sense, dt)
            if cdt is not None and cdt.height > 0:
                setattr(flex_data, field_name, cdt)

    # Reserve-method partitions — applied unconditionally; emit only
    # when the DB-side computes a non-empty frame.
    for method, field_name in (
        ("timeseries", "reserve_upDown_group_method_timeseries"),
        ("dynamic", "reserve_upDown_group_method_dynamic"),
        ("n_1", "reserve_upDown_group_method_n_1"),
    ):
        v = reserve_upDown_group_method(source, method)
        if v is not None and v.height > 0:
            setattr(flex_data, field_name, v)
    return {}
