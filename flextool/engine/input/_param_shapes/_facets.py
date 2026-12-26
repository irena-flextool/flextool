"""Readers of the non-``(d, t)`` leaves: the facet-leaf price ladders (:func:`resolve_facet_groups`,
:func:`facet_long_frame`, :func:`resolve_ladder_param`) and the part-load curves
(:func:`piecewise_curve_frame`).

Part of :mod:`flextool.engine.input._param_shapes` (see the package docstring)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._param_shapes._labels import _check_entity_label_paths, is_ladder_path
from flextool.engine.input._param_shapes._resolve import resolve_param_shape
from flextool.engine.input._param_shapes._source import _try_parameter_frame, _view_without
from flextool.engine.input._param_shapes._table import LADDER_PARAMS, PARAM_ALLOWED_SHAPES, _FACET_SHAPES
from flextool.engine.input._param_shapes._types import ResolvedShape, Shape
from flextool.engine.input._solve_state import FlexToolConfigError

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# Facet-leaf multi-depth resolution (#169) — the commodity price ladders
# ---------------------------------------------------------------------------


def resolve_facet_groups(
    source: "InputSource",
    entity_class: str,
    parameter_name: str,
    *,
    shapes: "frozenset[Shape] | None" = None,
) -> "list[ResolvedShape]":
    """Resolve a facet-leaf parameter (the commodity price ladders) whose entities may author it at more
    than one depth: ``commodity.price_ladder_annual`` admits both the depth-2 form (``tier -> {price,
    quantity}``, the same ladder in every period) and the depth-3 form (``period -> tier -> {price,
    quantity}``).

    Reads each entity's raw label path via :meth:`InputSource.parameter_entity_label_paths` and groups
    entities by path LENGTH (depth) -- never by label, which is user-set per ladder value and tells
    nothing about depth.  With a single depth, returns ``[resolve_param_shape(source, ...)]`` unchanged
    (no view is built).  With several depths, each group is resolved on
    ``_view_without(source, ..., <every OTHER group's entities>, "facet_depth")``, so every view's frame
    is unrolled from exactly one depth -- the reader's "deepest-row-wins" positional unroll
    (:meth:`SpineDbReader._discover_index_cols`) never has to arbitrate between a depth-2 and a depth-3
    row of the SAME parameter, which is what made the depth-2 and ``x``-labelled forms unreadable before
    (the reader always discovered the depth-3 columns from the one deepest row and placed every other
    row's values into them positionally).

    Each element of the result is a facet :class:`ResolvedShape` (``Shape.MAP_TIER_FACET`` /
    ``Shape.MAP_PERIOD_TIER_FACET``).  Each entity's label path is checked first
    (:func:`_check_entity_label_paths`): a depth outside :data:`PARAM_ALLOWED_SHAPES`' allow-list, a level 1 of
    a 3-level ladder named other than ``period``, or a ``period`` / ``time`` name on a tier or price / quantity
    level raises ``FlexToolConfigError`` naming the entity.  Different depths are fine (split here).  A source without
    ``parameter_entity_label_paths`` (or that raises ``KeyError`` for this key) falls back to a single
    whole-frame :func:`resolve_param_shape` call -- the pre-existing behaviour for every reader that
    cannot report per-entity depths.  *shapes* narrows the allow-list (:func:`resolve_param_shape`).
    """
    fn = getattr(source, "parameter_entity_label_paths", None)
    if fn is not None:
        try:
            paths = fn(entity_class, parameter_name)
        except KeyError:
            paths = None
    else:
        paths = None
    if paths is None:
        resolved = resolve_param_shape(source, entity_class, parameter_name, shapes=shapes)
        return [resolved] if resolved is not None else []
    allowed = PARAM_ALLOWED_SHAPES.get((entity_class, parameter_name))
    if allowed is not None:
        _check_entity_label_paths(source, entity_class, parameter_name,
                                  set(shapes) if shapes is not None else allowed)

    by_depth: "dict[int, list[tuple[str, ...]]]" = {}
    for ent, path in paths.items():
        by_depth.setdefault(len(path), []).append(ent)
    if len(by_depth) <= 1:
        resolved = resolve_param_shape(source, entity_class, parameter_name, shapes=shapes)
        return [resolved] if resolved is not None else []

    out: "list[ResolvedShape]" = []
    for depth in sorted(by_depth):
        others = frozenset(e for d, ents in by_depth.items() if d != depth for e in ents)
        view = _view_without(source, entity_class, parameter_name, others, "facet_depth")
        resolved = resolve_param_shape(view, entity_class, parameter_name, shapes=shapes)
        if resolved is not None:
            out.append(resolved)
    return out


def facet_long_frame(
    resolved: "ResolvedShape",
    period_filter: "pl.DataFrame | None",
) -> pl.DataFrame:
    """The long-form frame of one facet-leaf :class:`ResolvedShape`: ``[<entity cols>, (d), i, facet,
    value]`` -- the ``d`` column is present only for :class:`Shape.MAP_PERIOD_TIER_FACET`, or when
    *period_filter* cross-joins one in for a :class:`Shape.MAP_TIER_FACET` group (below).

    The axes are taken BY POSITION, never by label: the frame's non-entity, non-value columns are in
    depth order (the reader builds ``ent_cols + index_cols + value``, and nothing downstream reorders
    them).  For ``MAP_PERIOD_TIER_FACET`` the first three are ``(period, tier, facet)``; for
    ``MAP_TIER_FACET`` the first two are ``(tier, facet)``.  A facet-leaf Map's outer-level
    ``index_name`` is user-set per value (see :func:`_recognise_facet_shape`'s own docstring), so labels
    are never consulted here either.  Raises :class:`FlexToolConfigError` (an internal-error wording,
    not a user-input one) when the column count does not match the shape's expected depth.

    ``d`` and ``i`` are cast to Utf8 so a depth-2 group's cross-joined ``d`` (below) and a depth-3
    group's own, raw ``d`` carry the SAME dtype when a caller concatenates several groups' frames
    (:func:`flextool.engine.preprocess.params._direct._commodity_co2._ladder_split` does, for a commodity that authors
    both depths on different tiers).

    When *period_filter* is given and the shape is ``MAP_TIER_FACET`` (depth 2: "the same ladder in
    every period"), the frame is cross-joined with *period_filter*'s own periods, EXCLUDING the active
    stochastic branch periods (:func:`flextool.engine.preprocess.params._branch.active_branch_anchor_pairs`)
    -- the emit's "same ladder in every period" rule, restricted to the solve's periods the way
    :func:`flextool.engine.preprocess.params._direct._common._filter_param_by_periods` restricts it later anyway.  Branch periods are excluded so a
    depth-2 ladder matches its depth-3 equivalent and the vectorized emit seed: neither of those gives a
    ladder a row for a branch period today (tracked, not fixed, as design.md's O-2).
    """
    ent_cols = list(resolved.entity_dim_columns)
    df = resolved.frame
    if df is None:
        df = pl.DataFrame(schema={c: pl.Utf8 for c in ent_cols})
    non_val_cols = [c for c in df.columns if c not in ent_cols and c != "value"]

    if resolved.shape is Shape.MAP_PERIOD_TIER_FACET:
        if len(non_val_cols) != 3:
            raise FlexToolConfigError(
                f"facet_long_frame: internal error -- a MAP_PERIOD_TIER_FACET frame has "
                f"{len(non_val_cols)} non-entity column(s) (expected 3: period, tier, facet); "
                f"columns={non_val_cols!r}.")
        out = df.select(
            *ent_cols,
            pl.col(non_val_cols[0]).cast(pl.Utf8).alias("d"),
            pl.col(non_val_cols[1]).cast(pl.Utf8).alias("i"),
            pl.col(non_val_cols[2]).alias("facet"),
            "value",
        )
        return out

    if resolved.shape is Shape.MAP_TIER_FACET:
        if len(non_val_cols) != 2:
            raise FlexToolConfigError(
                f"facet_long_frame: internal error -- a MAP_TIER_FACET frame has {len(non_val_cols)} "
                f"non-entity column(s) (expected 2: tier, facet); columns={non_val_cols!r}.")
        out = df.select(
            *ent_cols,
            pl.col(non_val_cols[0]).cast(pl.Utf8).alias("i"),
            pl.col(non_val_cols[1]).alias("facet"),
            "value",
        )
        if period_filter is None or period_filter.height == 0:
            return out
        periods = period_filter.select(pl.col("d").cast(pl.Utf8)).unique(maintain_order=True)
        # Function-local import: input -> preprocess, kept out of the module import order (mirrors
        # ``_with_branch_periods`` / ``_period_time_vocab``).
        from flextool.engine.preprocess.params._branch import active_branch_anchor_pairs
        pairs = active_branch_anchor_pairs()
        if pairs is not None and pairs.height > 0:
            branch_members = pairs.get_column("br").cast(pl.Utf8).to_list()
            periods = periods.filter(~pl.col("d").is_in(branch_members))
        return (out.join(periods, how="cross")
                   .select(*ent_cols, "d", "i", "facet", "value"))

    raise FlexToolConfigError(
        f"facet_long_frame: unsupported shape {resolved.shape!r} (expected a facet-leaf shape).")


def resolve_ladder_param(
    source: "InputSource",
    entity_class: str,
    parameter_name: str,
    period_filter: "pl.DataFrame | None" = None,
) -> "tuple[ResolvedShape | None, list[ResolvedShape]]":
    """``(numbers, ladders)`` of a :data:`LADDER_PARAMS` parameter: the entities whose value is a constant or a
    period / time map resolved as by :func:`resolve_param_shape`, and the facet groups
    (:func:`resolve_facet_groups`) of the entities whose value is a tier ladder (:func:`is_ladder_path`).  Each kind
    is read on a view without the other kind's values, so the reader never meets both in one frame.  Every entity's
    label path is checked against the whole allow-list first (:func:`_check_entity_label_paths`)."""
    key = (entity_class, parameter_name)
    if key not in LADDER_PARAMS:
        raise FlexToolConfigError(f"resolve_ladder_param: {key!r} is not a LADDER_PARAMS parameter.")
    _check_entity_label_paths(source, entity_class, parameter_name, PARAM_ALLOWED_SHAPES[key])
    fn = getattr(source, "parameter_entity_label_paths", None)
    try:
        paths = fn(entity_class, parameter_name) if fn is not None else {}
    except KeyError:
        paths = {}
    ladders = frozenset(e for e, path in paths.items() if is_ladder_path(tuple(path)))
    if not ladders:
        return resolve_param_shape(source, entity_class, parameter_name, period_filter=period_filter), []
    others = frozenset(e for e in paths if e not in ladders)
    numbers = None
    if others:
        view = _view_without(source, entity_class, parameter_name, ladders, "ladder_numbers")
        numbers = resolve_param_shape(view, entity_class, parameter_name, period_filter=period_filter)
    view = _view_without(source, entity_class, parameter_name, others, "ladder_tiers") if others else source
    # A parameter without a period level (fee_above_co2_max_cumulative) takes the ladder without periods only.
    return numbers, resolve_facet_groups(view, entity_class, parameter_name,
                                         shapes=_FACET_SHAPES & PARAM_ALLOWED_SHAPES[key])


# ---------------------------------------------------------------------------
# Part-load curves (unit.piecewise_linear_efficiency)
# ---------------------------------------------------------------------------


def _float_key(value) -> float:
    """A load key read with Python ``float()`` on the stored value (a float index stays the same float; a
    string key is parsed once, never through a polars Float -> Utf8 -> Float round trip)."""
    return float(value)


def piecewise_curve_frame(source: "InputSource", entity_class: str = "unit",
                          parameter_name: str = "piecewise_linear_efficiency") -> pl.DataFrame:
    """The whole authored part-load curves ``(p, d, load, eff)`` of ``entity_class.parameter_name`` (Utf8 ``p`` /
    ``d``, Float64 ``load`` / ``eff``): ``d`` is the period of a curve per period (:data:`Shape.MAP_PERIOD_LOAD`)
    and null for one curve for every period (:data:`Shape.MAP_LOAD`); the load keys go through
    :func:`flextool.engine.input._piecewise_curve.normalise_load`.  Every period of the value is kept (the
    classifiers read the whole curve); a solve's periods are not applied here.

    Each entity's raw label path is checked first (:func:`_check_entity_label_paths`: a constant or a 3-level
    value, a period / time name on the load level, or a level 1 of a 2-level value named other than ``period``
    raises :class:`FlexToolConfigError` naming the entity).  Entities of the two depths are read from separate
    views of the source (:func:`_view_without`), so a 1-level curve's keys are never placed into the period
    column of a 2-level one.  The index columns are taken by position.  Empty when no entity has a curve.
    """
    from flextool.engine.input._piecewise_curve import CURVE_SCHEMA, normalise_load

    empty = pl.DataFrame(schema=CURVE_SCHEMA)
    fn = getattr(source, "parameter_entity_label_paths", None)
    try:
        paths = fn(entity_class, parameter_name) if fn is not None else None
    except KeyError:
        return empty
    allowed = PARAM_ALLOWED_SHAPES[(entity_class, parameter_name)]
    if paths is not None:
        if not paths:
            return empty
        _check_entity_label_paths(source, entity_class, parameter_name, allowed)
        by_depth: "dict[int, list[tuple[str, ...]]]" = {}
        for ent, path in paths.items():
            by_depth.setdefault(len(path), []).append(ent)
        views = []
        for depth in sorted(by_depth):
            others = frozenset(e for dd, ents in by_depth.items() if dd != depth for e in ents)
            views.append(_view_without(source, entity_class, parameter_name, others, "curve_depth")
                         if others else source)
    else:
        views = [source]
    rows: list[tuple[str, "str | None", float, float]] = []
    for view in views:
        df = _try_parameter_frame(view, entity_class, parameter_name)
        if df is None or df.height == 0:
            continue
        ent_col = "name" if "name" in df.columns else df.columns[0]
        idx_cols = [c for c in df.columns if c not in (ent_col, "value")]
        if len(idx_cols) not in (1, 2):
            raise FlexToolConfigError(
                f"piecewise_curve_frame: internal error -- a {entity_class}.{parameter_name} frame has "
                f"{len(idx_cols)} index column(s) (expected 1: load, or 2: period, load); columns={df.columns!r}.")
        period_col = idx_cols[0] if len(idx_cols) == 2 else None
        cols = [ent_col] + ([period_col] if period_col else []) + [idx_cols[-1], "value"]
        for row in df.select(*(pl.col(c) if c in (idx_cols[-1], "value") else pl.col(c).cast(pl.Utf8)
                               for c in cols)).iter_rows():
            if row[-1] is None or row[-2] is None:
                continue
            d = row[1] if period_col else None
            rows.append((row[0], d, normalise_load(_float_key(row[-2])), float(row[-1])))
    if not rows:
        return empty
    return pl.DataFrame(rows, schema=CURVE_SCHEMA, orient="row").sort("p", "d", "load", nulls_last=False)
