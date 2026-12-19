"""Node types and process topology: the node-type sets, the process arc table (``process_source_sink``,
its collapsed and canonical forms, the eff / noEff partitions), the single-input curve remap, the two-way
one-variable arcs, the indirect-conversion arcs and the delayed processes.

Part of :mod:`flextool.engine.preprocess.params._projection` (see the package docstring).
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
from flextool.engine.preprocess.emit._mid_sets import DEFAULT_NODE_TYPE
from flextool.engine.preprocess.params._projection._common import (
    _empty,
    _try_entities,
    _try_param,
)

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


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
