"""Shared helpers of the Direct Param readers: the period gate (:func:`_periods_of`, :func:`_gate_needed`),
method and group name sets, the entity / group scalar readers and the period filter (:func:`_filter_param_by_periods`).

Part of :mod:`flextool.engine.preprocess.params._direct` (see the package docstring)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from polar_high import Param

from flextool.engine.input._axis_enums import (
    alias_to_axis,
    cast_frame_axes,
    get_global_axis_enums,
    rename_to_axis,
    schema_dtype,
)
from flextool.engine.input._limit_coverage import check_limit_values, drop_no_limit_rows, PeriodNeed

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource
    from flextool.engine.input._param_shapes import ResolvedShape


def _periods_of(period_filter: "pl.DataFrame | None") -> set[str]:
    """The periods of ``period_filter`` (its ``d`` column) as strings; empty without a filter."""
    if period_filter is None or period_filter.height == 0 or "d" not in period_filter.columns:
        return set()
    return {str(d) for d in period_filter.get_column("d").cast(pl.Utf8).unique().to_list()}


def _gate_needed(need_periods: "PeriodNeed | None", resolved: "ResolvedShape | None") -> bool:
    """True when the period check of a reader has something to check: a need and a period map (a row with a
    period) in ``resolved``.  The gate of the limit (a method or flag read from the source) is built only
    then, so a solve or roll without a period map of the parameter does not rebuild it."""
    if not need_periods or resolved is None or resolved.frame is None or resolved.period_index_column is None:
        return False
    return bool(resolved.frame.get_column(resolved.period_index_column).is_not_null().any())


def _names_with_method(source: "InputSource", entity_class: str, parameter_name: str,
                       allowed: "frozenset[str]") -> set[str]:
    """The entities of ``entity_class`` whose ``parameter_name`` (a method) is one of ``allowed``."""
    try:
        df = source.parameter(entity_class, parameter_name)
    except KeyError:
        return set()
    if df.height == 0 or "value" not in df.columns:
        return set()
    return set(df.filter(pl.col("value").cast(pl.Utf8).is_in(list(allowed)))
                 .get_column("name").cast(pl.Utf8).to_list())


def _group_names(frame: pl.DataFrame) -> set[str]:
    """The ``g`` column of a group projection (``groupInertia`` …) as strings."""
    return set(frame.get_column("g").cast(pl.Utf8).to_list())


# ---------------------------------------------------------------------------
# Entity scalar Direct Param helpers.
#
# Each helper below covers a single FlexData field whose CSV-loader path
# in the flex_data loaders is a one-CSV ``rename + select`` of an entity scalar /
# Map / 1d_map parameter.  Helpers return ``Param | None`` (None when
# the DB-side has no explicit row, matching the CSV path's "absent →
# None" contract).  The CSV-side behaviour preserved verbatim — the
# parity tests must continue to pass.

def _entity_scalar_explicit(source: "InputSource", entity_class: str,
                              parameter_name: str,
                              dim: str) -> Param | None:
    """Return ``Param((dim,), [<dim>, value])`` for an entity-class
    scalar, mirroring the CSV path's "explicit rows only" semantics.

    Tolerates a Spine schema that doesn't declare the parameter on the
    class (older fixtures): ``KeyError`` from
    :meth:`InputSource.parameter_explicit` / :meth:`parameter` is
    treated as "no rows".
    """
    try:
        df = source.parameter_explicit(entity_class, parameter_name)
    except (KeyError, AttributeError):
        try:
            df = source.parameter(entity_class, parameter_name)
        except KeyError:
            return None
    if df is None or df.height == 0:
        return None
    return Param((dim,),
                 df.lazy().rename({"name": dim}).select(dim, "value"))


def _e_explicit_param(source: "InputSource", parameter_name: str) -> pl.LazyFrame:
    """``[e, value]`` (Float64): the explicit rows of an entity scalar over unit, node and connection
    (:func:`_entity_scalar_explicit` per class); an entity named in more than one class keeps its last row.  Empty
    when no entity gives the parameter."""
    parts: list[pl.LazyFrame] = []
    for ec in ("unit", "node", "connection"):
        param = _entity_scalar_explicit(source, ec, parameter_name, "e")
        if param is not None:
            parts.append(param.lazy.select(alias_to_axis("e", "e"), pl.col("value").cast(pl.Float64)))
    if not parts:
        return pl.LazyFrame(schema={"e": schema_dtype(None, "e"), "value": pl.Float64})
    return pl.concat(parts).unique(subset=["e"], keep="last")


# ---------------------------------------------------------------------------
# Indexed and relationship Direct Param helpers.
#
# Patterns covered below:
#
#   1. Indexed (1d_map) entity-class scalars — e.g. ``unit.invest_max_period``
#      (``ed_invest_max_period``) which unrolls to ``[entity, period, value]``.
#   2. Indexed Map(period→time) parameters — e.g. ``node.availability``
#      (``p_node_availability``) which unrolls to ``[entity, period, t,
#      value]``.
#   3. Per-(entity, side) relationship scalars — e.g.
#      ``unit__inputNode.ramp_speed_up`` (``p_ramp_speed_up_source``).
#   4. Multi-class union 1d_map — e.g. invest/divest period caps spanning
#      ``unit`` ∪ ``node`` ∪ ``connection``.
#   5. Multi-class union Map — e.g. ``other_operational_cost`` for var-cost.
#
# All helpers honour the CSV path's "drop zero rows" + "explicit rows
# only" semantics — failing loudly if the underlying parameter shape
# doesn't match the expected schema.

def _filter_param_by_periods(p: Param | None,
                                period_filter: pl.DataFrame | None
                                ) -> Param | None:
    """Restrict ``p`` to rows whose ``d`` (and optionally ``t``) column
    matches the active solve's ``period_filter``.  Returns the Param
    with the join chained onto its existing LazyFrame — no eager
    collect.  Returns ``p`` unchanged when there's nothing to filter
    on (``p`` is None, filter is empty, or the Param has no ``d``/
    ``t`` axes to restrict).

    Shape-aware: the join is on whichever of ``d`` / ``t``
    are present in ``p.dims``.  Under the lazified broadcast contract
    a MAP_TIME-authored field is ``(entity, t)`` and a SCALAR-authored
    field is ``(entity,)``; both are handled — the former joins on
    ``t``, the latter passes through unchanged.

    Mirrors the CSV path's ``solve_data/pdtNode.csv inner-join with
    steps_in_use`` semantic when both ``d`` and ``t`` are present.

    Reads ``p.lazy`` directly — does NOT trigger ``polar_high.Param``'s
    eager ``.frame`` cache.
    """
    if p is None or period_filter is None or period_filter.height == 0:
        return p
    p_dims = set(p.dims)
    has_d = "d" in p_dims
    has_t = "t" in p_dims
    if not has_d and not has_t:
        # SCALAR-shape Param (e.g. ``(entity,)``) — nothing to filter on.
        return p
    # The Param's underlying LazyFrame may carry Utf8
    # ``d`` / ``t`` columns from the Direct-Param CSV/scalar path while
    # ``period_filter`` (the ``dt`` frame) is fully Enum-cast under
    # activation.  Defensively cast both sides to the live axis enums
    # so the join keys match — without this the join raises
    # ``SchemaError`` (Utf8 ↔ Enum).
    lf = p.lazy
    _enums = get_global_axis_enums()
    if _enums is not None:
        lf = cast_frame_axes(lf, _enums)
        period_filter = cast_frame_axes(period_filter, _enums)
    pf_cols = set(period_filter.columns)
    if has_d and has_t and {"d", "t"}.issubset(pf_cols):
        keep = period_filter.lazy().select("d", "t").unique()
        out_lf = lf.join(keep, on=["d", "t"], how="inner")
    elif has_d and "d" in pf_cols:
        keep = period_filter.lazy().select("d").unique()
        out_lf = lf.join(keep, on="d", how="inner")
    elif has_t and "t" in pf_cols:
        # A MAP_TIME-authored field is ``(entity, t)`` — no
        # ``d`` to filter on.  Restrict by ``t`` instead.
        keep = period_filter.lazy().select("t").unique()
        out_lf = lf.join(keep, on="t", how="inner")
    else:
        # Param has a d/t axis but the period_filter doesn't carry the
        # matching column — nothing to filter on.
        return p
    return Param(p.dims, out_lf)


# §5.14 — group scalars sliced from input/p_group.csv
def _g_scalar(source: "InputSource", parameter_name: str,
                *, filter_zero: bool = True,
                entity_class: str = "group",
                limit_side: str | None = None) -> Param | None:
    """Group scalar Param ``Param(("g",), [g, value])``, dropping zero
    rows by default (mirrors ``_slice_pgroup``'s ``!= 0`` filter).

    ``entity_class`` defaults to ``"group"`` (all non-flow callers); the
    v58 cumulative-flow callers pass ``"flowGroup"`` since those four
    flow params now live on the dedicated ``flowGroup`` class.

    ``limit_side`` (``"upper"`` / ``"lower"``) marks a limit whose missing row means no limit: an ``inf``
    (``-inf`` for a lower limit) row is left out, the opposite infinity is refused and a huge finite value warned
    about (:func:`check_limit_values`).
    """
    try:
        df = source.parameter_explicit(entity_class, parameter_name)
    except (KeyError, AttributeError):
        try:
            df = source.parameter(entity_class, parameter_name)
        except KeyError:
            return None
    if df is None or df.height == 0:
        return None
    if "value" not in df.columns:
        return None
    lf = df.lazy().pipe(rename_to_axis, {"name": "g"}).filter(pl.col("value").is_not_null())
    if filter_zero:
        lf = lf.filter(pl.col("value") != 0.0)
    # Indexed (period) shapes don't belong here — guard.  (An unnamed index has the column "x".)
    if set(df.columns) - {"name", "value"}:
        return None
    out = lf.select("g", "value").collect()
    if out.height == 0:
        return None
    if limit_side is not None:
        param = Param(("g",), out.lazy())
        check_limit_values(param, ("g",), entity_class=entity_class, parameter_name=parameter_name,
                           side=limit_side)
        out = drop_no_limit_rows(param, limit_side).lazy.collect()
        if out.height == 0:
            return None
    return Param(("g",), out.lazy())
