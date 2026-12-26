"""Per-process feature sets: ramp limits and ramp cost, profile links (process and node), online and
min-load units.

Part of :mod:`flextool.engine.preprocess.params._projection` (see the package docstring).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._axis_enums import (
    alias_to_axis,
    rename_to_axis,
)
from flextool.engine.preprocess.params._projection._common import (
    _empty,
    _try_entities,
    _try_param,
)
from flextool.engine.preprocess.params._projection._topology import (
    process_source_sink_canonical,
    process_source_sink_collapsed,
)

if TYPE_CHECKING:
    from polar_high import Param

    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# process_source_sink_ramp_limit_* / _ramp_cost helpers
# ---------------------------------------------------------------------------
#
# Five sets:
#
#   * ``process_source_sink_ramp_limit_source_up`` — (p, src, sink) where
#       (p, src, m) ∈ process__node__ramp_method, m ∈ RAMP_LIMIT_METHOD
#       AND p_process_source[p, src, 'ramp_speed_up'] is given (above 0: a
#       ramp limit with a speed of 0 or below is an input error).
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
# The MathProg definitions:
#
#     set process_source_sink_ramp_limit_source_up :=
#         {(p, source, sink) in process_source_sink :
#             ( sum{(p, source, m) in process_node_ramp_method
#                   : m in ramp_limit_method} 1
#               && p_process_source[p, source, 'ramp_speed_up'] is given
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


def _ramp_speed_pairs(source: "InputSource",
                      relationship_class: str,
                      parameter_name: str) -> "pl.LazyFrame":
    """Return ``[unit, node]`` pairs that have a ``parameter_name`` value
    (``ramp_speed_up`` / ``ramp_speed_down``).  On an arc with a ramp limit it is above 0
    (``input_derivation._validators.validate_basic_sanity``).
    """
    df = _try_param(source, relationship_class, parameter_name)
    if df is None:
        return pl.DataFrame(
            schema={"unit": pl.Utf8, "node": pl.Utf8}).lazy()
    return (df.lazy()
              .filter(pl.col("value").is_not_null())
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
        speed_pairs = _ramp_speed_pairs(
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
        speed_pairs = _ramp_speed_pairs(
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


def process_source_sink_ramp_limit_source_up(
    source: "InputSource",
) -> pl.DataFrame:
    """See the comment block above for the MathProg shape."""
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


# ---------------------------------------------------------------------------
# §1.7 — Profile filter Projections
# ---------------------------------------------------------------------------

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
    # arcs into the node of its connection__profile_sink row (a built-in storage's charge or discharge profile).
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

def _online_by_startup(source: "InputSource", methods: tuple[str, ...]) -> pl.DataFrame:
    """Modelled units and connections whose startup method is in ``methods``.  Schema: ``[p]``.

    The startup method is the run's classification's (``_derived._process_method.process_methods``): the startup
    class of ``startup_method`` of units and connections, promoted to ``linear`` by a unit's ``minimum_time_method``
    or a piecewise curve; processes whose method triplet is not modelled are left out.  Online-ness comes from the startup method, not
    from the internal method, so a two-way connection keeps its flow shape (and ``exact`` its direction switch).
    """
    from flextool.engine.preprocess.params._derived._process_method import process_methods
    classified = process_methods()
    if classified.height == 0:
        return _empty({"p": pl.Utf8})
    return (classified.lazy()
              .filter(pl.col("startup").is_in(list(methods)))
              .select(alias_to_axis("p", "p"))
              .unique()
              .sort("p")
              .collect())


def process_online(source: "InputSource") -> pl.DataFrame:
    """Units and connections with online variables: a ``startup_method`` other than ``no_startup`` (the startup
    classes ``linear`` and ``binary``), incl. the ``minimum_time_method`` promotion.  Schema: ``[p]``."""
    return _online_by_startup(source, ("linear", "binary"))


def process_online_linear(source: "InputSource") -> pl.DataFrame:
    """Units and connections with continuous online variables: ``startup_method`` ``linear`` (the startup class
    ``linear``), incl. the ``minimum_time_method`` promotion.  Schema: ``[p]``."""
    return _online_by_startup(source, ("linear",))


def process_online_integer(source: "InputSource") -> pl.DataFrame:
    """Units and connections with whole-unit online variables: ``startup_method`` ``integer`` (the startup class
    ``binary``).  Schema: ``[p]``."""
    return _online_by_startup(source, ("binary",))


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
