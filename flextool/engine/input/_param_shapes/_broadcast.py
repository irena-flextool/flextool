"""Broadcasting a resolved parameter onto the solve: :func:`broadcast_to_period_time`,
:func:`broadcast_to_period`, :func:`promote_param_to_dt`, :func:`fill_default_over_grid`.

Part of :mod:`flextool.engine.input._param_shapes` (see the package docstring)."""
from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING

import polars as pl

from polar_high import Param

from flextool.engine.input._axis_enums import cast_frame_axes, get_global_axis_enums, rename_to_axis
from flextool.engine.input._param_shapes._labels import _allowed_shape_names
from flextool.engine.input._param_shapes._resolve import _LOGGER, resolve_param_shape
from flextool.engine.input._param_shapes._stochastic_time import _warn_entities_without_fold, stochastic_time_values
from flextool.engine.input._param_shapes._types import ResolvedShape, Shape
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._solve_step_aggregation import active_base_steps, aggregate_if_active

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# Allowed shapes for the (entity, period) family — used by
# :func:`broadcast_to_period`.  These parameters never authorise a time
# axis.  Shapes outside ``{SCALAR, MAP_PERIOD}`` raise on detection.
_PERIOD_ONLY_SHAPES: frozenset[Shape] = frozenset(
    (Shape.SCALAR, Shape.MAP_PERIOD)
)


# ---------------------------------------------------------------------------
# Broadcast helpers — produce per-(entity, d, t) and per-(entity, d) frames
# ---------------------------------------------------------------------------


def _resolve_entity_dim_aliases(
    resolved: "ResolvedShape",
    entity_dim_aliases: "str | dict[str, str]",
    helper_name: str,
) -> "tuple[dict[str, str], tuple[str, ...]]":
    """Normalise the ``entity_dim_aliases`` argument into a
    ``(rename_map, target_keys)`` pair.

    Δ.17c-Tier3 — both :func:`broadcast_to_period_time` and
    :func:`broadcast_to_period` accept either a single string (the
    0-dim 1-source-column case — historical signature) or a per-source
    column rename dict (multi-dim relationship classes such as
    ``unit__inputNode``, ``reserve__upDown__group``).

    * ``str`` → renames the entity's sole dim column to that string.
      Defensive when ``resolved.entity_dim_columns`` is multi-dim.
    * ``dict[str, str]`` → per-source-column rename; the helper
      validates every entity dim column has an entry, then orders the
      target keys to match :attr:`ResolvedShape.entity_dim_columns` so
      the output Param's dim tuple is stable across runs (which is
      important for the deterministic LP-column assignment in
      :mod:`polar_high`).

    The returned ``target_keys`` are the post-rename column names in
    source-column order — the helper uses them as the first
    ``len(entity_dim_columns)`` columns of every ``select(...)`` and as
    the leading Param dims.
    """
    ent_cols = resolved.entity_dim_columns
    if isinstance(entity_dim_aliases, str):
        # 0-dim entity class — single "name" column → single alias.
        if ent_cols != ("name",):
            raise FlexToolConfigError(
                f"{helper_name}: entity_dim_aliases was passed as a single "
                f"string {entity_dim_aliases!r} but the entity class has "
                f"multi-dim columns {ent_cols}.  Pass a per-source-column "
                "rename dict instead."
            )
        return ({"name": entity_dim_aliases}, (entity_dim_aliases,))
    if not isinstance(entity_dim_aliases, dict):
        raise FlexToolConfigError(
            f"{helper_name}: entity_dim_aliases must be str or dict; got "
            f"{type(entity_dim_aliases).__name__}.")
    # Multi-dim: every source dim column must have a target name.
    missing = [c for c in ent_cols if c not in entity_dim_aliases]
    if missing:
        raise FlexToolConfigError(
            f"{helper_name}: entity_dim_aliases dict is missing rename "
            f"target(s) for source column(s) {missing}; entity dim "
            f"columns are {ent_cols}.")
    extra = [k for k in entity_dim_aliases if k not in ent_cols]
    if extra:
        raise FlexToolConfigError(
            f"{helper_name}: entity_dim_aliases dict has rename target(s) "
            f"for unknown source column(s) {extra}; entity dim columns "
            f"are {ent_cols}.")
    # Order target keys by source-column order for stable Param dims.
    target_keys = tuple(entity_dim_aliases[c] for c in ent_cols)
    return (dict(entity_dim_aliases), target_keys)


def _with_branch_periods(resolved: ResolvedShape) -> ResolvedShape:
    """``resolved`` with its period-keyed rows copied to the stochastic branch periods of their period.

    Runs on the raw source frame, before the null / zero filters, the period-filter join and the
    axis cast, so "a branch period's own row wins" is judged on authored rows.  Scalar and time-only
    shapes, and calls outside ``load_flextool`` (no active pairs), return ``resolved`` unchanged.
    See :func:`flextool.engine.preprocess.params._branch.inherit_active_branch_periods`.
    """
    if resolved.period_index_column is None:
        return resolved
    # Function-local import: input -> preprocess, kept out of the module import order.
    from flextool.engine.preprocess.params._branch import inherit_active_branch_periods

    frame = inherit_active_branch_periods(
        resolved.frame, group_keys=resolved.entity_dim_columns,
        period_col=resolved.period_index_column)
    if frame is resolved.frame:
        return resolved
    return dataclasses.replace(resolved, frame=frame)


def broadcast_to_period_time(
    resolved: "ResolvedShape | None",
    entity_dim_aliases: "str | dict[str, str]",
    period_filter: "pl.DataFrame | None",
    *,
    filter_zero: bool = False,
) -> "Param | None":
    """Resolve a source frame into a ``Param`` whose dims match the
    authored shape — **without** materialising the (entity, d, t)
    cross-product for sources that don't carry that axis natively.

    Phase E.1: the returned Param's dims depend on the resolved shape:

    ============================  ====================================
    Source shape                  Returned Param dims
    ============================  ====================================
    ``Shape.SCALAR``              ``(*entity_keys,)``
    ``Shape.MAP_PERIOD``          ``(*entity_keys, "d")``
    ``Shape.MAP_TIME``            ``(*entity_keys, "t")``
    ``Shape.MAP_PERIOD_TIME``     ``(*entity_keys, "d", "t")``
    ``Shape.MAP_TIME_PERIOD``     ``(*entity_keys, "d", "t")``
    ============================  ====================================

    ``entity_keys`` is derived from *entity_dim_aliases*:

    * ``str`` — the entity class is 0-dim (sole column ``"name"``); the
      string becomes the only entity key (backwards-compatible).
    * ``dict[str, str]`` — per-source-column rename for n-dim
      relationship classes; ``entity_keys`` is ordered by
      :attr:`ResolvedShape.entity_dim_columns` so the Param's dim tuple
      is deterministic across runs.

    The returned Param is fully lazy — no ``.collect()`` happens inside
    this helper.  ``polar_high.Param`` broadcasts the smaller-dim Params
    against ``(entity, d, t)``-keyed Vars at constraint-emission time
    via shared-dim inner joins on LazyFrames, so the dense cross-product
    only ever lives in the per-term collect that polar_high already
    streams to HiGHS one row at a time.

    *period_filter* must carry ``[d, t]`` columns (typically the active
    solve's ``flex_data.dt`` frame).  For the two-axis shapes
    (``MAP_PERIOD_TIME`` / ``MAP_TIME_PERIOD``) it restricts to active
    ``(d, t)`` pairs.  For ``MAP_PERIOD`` / ``MAP_TIME`` it restricts to
    the active periods / times respectively.  For ``SCALAR`` the filter
    is consulted only as the *gating* signal: when no period is active
    we return ``None`` (no Params produced for an empty solve), but no
    join is needed since SCALAR doesn't carry a d/t axis.

    Period-keyed rows of an anchor period also apply to its stochastic
    branch periods (module docstring, "Stochastic branch periods").

    *filter_zero* mirrors the CSV cascade's "drop rows where the
    explicit value is 0" semantic for fields like ``co2_price``
    (preprocessing emits zero-defaults but downstream gates filter
    them out).

    Stochastic-time entities (:attr:`ResolvedShape.stochastic_entities`) take the solve's folded values:

        out[k, d, t] = the result above for the other entities, on the solve's (d, t)   k not stochastic
                     = stochastic_time_values(...)[k, d, t]                             k stochastic
        ∀ (d, t) ∈ period_filter pairs;  filter_zero applies to both parts

    and the Param is then always ``(*entity_keys, "d", "t")`` (eager, sorted by its keys).  Without
    stochastic entities nothing changes.

    Returns ``None`` when:

    * *resolved* is ``None`` or its frame is empty (and it has no stochastic entities),
    * a required ``period_filter`` is missing or empty.
    """
    if resolved is not None and resolved.stochastic_entities:
        return _broadcast_with_stochastic_entities(resolved, entity_dim_aliases, period_filter,
                                                   filter_zero=filter_zero)
    if resolved is None or resolved.frame is None:
        return None
    resolved = _with_branch_periods(resolved)
    df = resolved.frame
    if df.height == 0:
        return None
    if period_filter is None or period_filter.height == 0:
        return None
    pf_cols = set(period_filter.columns)
    if not {"d", "t"}.issubset(pf_cols):
        return None

    # Δ.17c-Tier3 — multi-dim relationship classes (unit__inputNode,
    # reserve__upDown__group, …) supply a per-source-column rename dict;
    # 0-dim object classes keep the historical single-string signature.
    rename_map, entity_keys = _resolve_entity_dim_aliases(
        resolved, entity_dim_aliases, "broadcast_to_period_time")
    lf = (df.lazy()
            .pipe(rename_to_axis, rename_map)
            .filter(pl.col("value").is_not_null()))
    # A solve with new_stepduration: the time-keyed rows take one value per solve step by the parameter's
    # aggregation kind (_solve_step_aggregation).  Before the zero filter (a 0 hour is part of the step mean)
    # and before the axis cast (the original steps that are not solve-step labels are not in the vocabulary).
    # Only the steps of this solve's dt are aggregated (a roll pays for its own steps).
    if resolved.time_index_column is not None and active_base_steps() is not None:
        lf = aggregate_if_active(lf.collect(), resolved.key, time_col=resolved.time_index_column,
                                 steps=period_filter.get_column("t"), period_col=resolved.period_index_column,
                                 step_periods=period_filter).lazy()
    if filter_zero:
        lf = lf.filter(pl.col("value") != 0.0)
    # Phase 4 — align producer-side dim dtypes to the canonical Enum
    # vocabulary so the downstream join against ``period_filter`` (which
    # carries Enum d/t after :func:`apply_derived_a` runs) doesn't trip
    # over Utf8-vs-Enum on the ``t`` (or entity) axis.  The cascade
    # contract is "Enum when global vocabulary is active"; the resolver
    # reads frames in String land via ``InputSource.parameter*``, so the
    # cast happens here at the broadcast boundary.
    #
    # Failed-cast guard (spec fix_map_reading.md §3.4).  ``cast_frame_axes``
    # runs with ``strict=False``, so a period/time token that is NOT in the
    # model's Enum vocabulary (an unknown or inactive period / timestep)
    # silently becomes ``null`` on cast.  The null-pattern split below reads
    # a ``null`` axis token as a "missing axis" default and broadcasts that
    # row across the WHOLE axis — spreading a bogus value over every (d, t)
    # and producing duplicate / wrong keys (reproduced: a MAP_TIME row for
    # ``t01`` ended up carrying both 50 and 60).  Guard it: record which
    # rows carried a NON-null token BEFORE the cast, then after the cast
    # DROP the rows whose token was non-null before but null after (the cast
    # failures), and drive the null-pattern split off the PRE-cast masks —
    # never the post-cast nulls.  For data whose tokens are all valid/active
    # (the normal case) nothing is dropped and the pre-cast masks equal the
    # post-cast nulls, so this is a byte-for-byte no-op.
    _axis_cols = [c for c in ("period", "t") if c in lf.collect_schema().names()]
    _mask_cols = {c: f"__{c}_was_null" for c in _axis_cols}
    if _axis_cols:
        lf = lf.with_columns(
            pl.col(c).is_null().alias(_mask_cols[c]) for c in _axis_cols)
    _enums = get_global_axis_enums()
    if _enums is not None:
        lf = cast_frame_axes(lf, _enums)
        for c in _axis_cols:
            # Non-null before the cast, null after → unknown/inactive token
            # outside the model's vocabulary.  Drop it (do not let the split
            # treat it as a missing-axis default).
            _failed = (~pl.col(_mask_cols[c])) & pl.col(c).is_null()
            if _LOGGER.isEnabledFor(logging.DEBUG):
                _n = lf.select(_failed.sum().alias("n")).collect().item()
                if _n:
                    _LOGGER.debug(
                        "broadcast_to_period_time: dropped %d row(s) with "
                        "unknown/inactive '%s' token (failed Enum cast)",
                        _n, c)
            lf = lf.filter(~_failed)

    shape = resolved.shape
    if shape in (Shape.MAP_PERIOD_TIME, Shape.MAP_TIME_PERIOD):
        # (d, t)-keyed fill.  Both authoring orders unroll to the same
        # flat frame carrying ``period`` + ``t`` columns (the
        # SpineDbReader flattens a 2d_map regardless of index order), so
        # the two shapes share one code path.  Inner-join on dt to
        # restrict to the active solve's (d, t) grid.
        #
        # Mixed-authoring guard (mirrors the MAP_PERIOD / MAP_TIME
        # branches below): when SOME flowGroups author a full 2d
        # Map(period, time) while OTHERS author only a 1d Map(period)
        # (or a scalar) for the same parameter, the whole frame's
        # resolved shape becomes MAP_PERIOD_TIME — SpineDbReader's
        # ``parameter_shape_info`` reports the DEEPEST row's nesting and
        # ``_unroll_rows`` discovers index columns from the widest row,
        # so the shallower rows arrive with a NULL ``t`` (period-only
        # default) or NULL ``d`` (time-only default).  A plain inner-join
        # on (d, t) SILENTLY DROPS every such row — annihilating those
        # entities' floors/caps entirely (the reported ``min_instant_flow``
        # correctness bug: adding one period-time floor on a new
        # flowGroup made the pre-existing period-scalar floors on other
        # flowGroups vanish, LOWERING the optimum below the un-floored
        # baseline).  Split by which index axes are populated and
        # broadcast the missing axis across the active grid instead of
        # dropping.  For a non-mixed (pure 2d) frame every row is fully
        # keyed, so only the ``lf_full`` branch is non-empty and the
        # result is byte-identical to the old inner-join.
        dt_lf = period_filter.lazy().select("d", "t").unique()
        # Drive the four-way split off the PRE-cast null masks (§3.4) — a
        # post-cast null may be a failed cast, not an authored default.
        _d_null = pl.col(_mask_cols["period"])
        _t_null = pl.col(_mask_cols["t"])
        lf_dt = (lf.pipe(rename_to_axis, {"period": "d"})
                    .select(*entity_keys, "d", "t", "value",
                            _mask_cols["period"], _mask_cols["t"]))
        # Fully-keyed rows: exact (d, t) match against the active grid.
        lf_full = (lf_dt.filter(~_d_null & ~_t_null)
                        .join(dt_lf, on=["d", "t"], how="inner")
                        .select(*entity_keys, "d", "t", "value"))
        # Period-only default (null t): broadcast across every active
        # timestep of the matching active period.
        lf_period = (lf_dt.filter(~_d_null & _t_null)
                          .select(*entity_keys, "d", "value")
                          .join(dt_lf, on="d", how="inner")
                          .select(*entity_keys, "d", "t", "value"))
        # Time-only default (null d): broadcast across every active
        # period of the matching active timestep.
        lf_time = (lf_dt.filter(_d_null & ~_t_null)
                        .select(*entity_keys, "t", "value")
                        .join(dt_lf, on="t", how="inner")
                        .select(*entity_keys, "d", "t", "value"))
        # Scalar default (both null): broadcast across the whole grid.
        lf_scalar = (lf_dt.filter(_d_null & _t_null)
                          .select(*entity_keys, "value")
                          .join(dt_lf, how="cross")
                          .select(*entity_keys, "d", "t", "value"))
        out_lf = pl.concat([lf_full, lf_period, lf_time, lf_scalar])
        return Param((*entity_keys, "d", "t"), out_lf)
    elif shape == Shape.MAP_PERIOD:
        # 1d_map(period) → (entity, d) Param.  Phase E.1: do NOT
        # broadcast across ``t``; polar_high handles the (entity, d) →
        # (entity, d, t) broadcast lazily at constraint emission.
        #
        # Mixed authoring: some entities may carry a scalar default
        # (period column null) while others carry an explicit map.
        # SpineDbReader unifies these into a single frame with a
        # nullable index column; rows with null index represent the
        # entity's scalar default and must be broadcast across all
        # active periods — INNER JOIN on a null index would drop them
        # silently.  Split into scalar-default and explicit branches,
        # broadcast independently across the active-period universe,
        # then concatenate.
        d_lf = period_filter.lazy().select("d").unique()
        # Split off the PRE-cast null mask (§3.4): a post-cast null may be
        # an unknown/inactive period that failed the cast, not a scalar
        # default — those rows were already dropped above.
        _d_null = pl.col(_mask_cols["period"])
        lf_p = lf.pipe(rename_to_axis, {"period": "d"})
        lf_scalar = (lf_p.filter(_d_null)
                          .select(*entity_keys, "value")
                          .join(d_lf, how="cross")
                          .select(*entity_keys, "d", "value"))
        lf_explicit = (lf_p.filter(~_d_null)
                            .select(*entity_keys, "d", "value")
                            .join(d_lf, on="d", how="inner")
                            .select(*entity_keys, "d", "value"))
        out_lf = pl.concat([lf_explicit, lf_scalar])
        return Param((*entity_keys, "d"), out_lf)
    elif shape == Shape.MAP_TIME:
        # 1d_map(time) → (entity, t) Param.  Phase E.1: do NOT
        # broadcast across ``d``; polar_high handles the (entity, t) →
        # (entity, d, t) broadcast lazily at constraint emission.
        #
        # Same mixed-authoring guard as MAP_PERIOD above: rows whose
        # ``t`` index is null are scalar defaults for that entity and
        # must broadcast across all active times instead of being
        # dropped by the inner-join on ``t``.  Covers fixtures like
        # ``network_coal_wind_battery_co2_fullYear_availability`` where
        # ``coal_plant`` is MAP_TIME but ``wind_plant`` is scalar 0.7.
        t_lf = period_filter.lazy().select("t").unique()
        # Split off the PRE-cast null mask (§3.4): a post-cast null may be
        # an unknown/inactive timestep that failed the cast, not a scalar
        # default — those rows were already dropped above.
        _t_null = pl.col(_mask_cols["t"])
        lf_scalar = (lf.filter(_t_null)
                          .select(*entity_keys, "value")
                          .join(t_lf, how="cross")
                          .select(*entity_keys, "t", "value"))
        lf_explicit = (lf.filter(~_t_null)
                            .select(*entity_keys, "t", "value")
                            .join(t_lf, on="t", how="inner")
                            .select(*entity_keys, "t", "value"))
        out_lf = pl.concat([lf_explicit, lf_scalar])
        return Param((*entity_keys, "t"), out_lf)
    elif shape == Shape.SCALAR:
        # Phase E.1: scalar stays scalar — one row per entity, no
        # cross-join with (d, t).  polar_high broadcasts the (entity,)
        # Param against (entity, d, t)-keyed Vars at constraint
        # emission via a shared-dim inner-join on ``entity``.
        # ``period_filter`` already gated us above as the active-solve
        # signal; no further join needed here.
        out_lf = lf.select(*entity_keys, "value")
        return Param(tuple(entity_keys), out_lf)
    else:  # pragma: no cover — guarded by allow-list check.
        raise FlexToolConfigError(
            f"broadcast_to_period_time: unhandled shape {shape!r}")


def _broadcast_with_stochastic_entities(
    resolved: ResolvedShape,
    entity_dim_aliases: "str | dict[str, str]",
    period_filter: "pl.DataFrame | None",
    *,
    filter_zero: bool,
) -> "Param | None":
    """:func:`broadcast_to_period_time` for a resolved shape with stochastic-time entities (see there)."""
    if period_filter is None or period_filter.height == 0 or not {"d", "t"}.issubset(period_filter.columns):
        return None
    key = resolved.stochastic_key
    dim_cols = list(resolved.entity_dim_columns)
    _rename, target = _resolve_entity_dim_aliases(resolved, entity_dim_aliases, "broadcast_to_period_time")
    keys = list(target)
    pairs = period_filter.select("d", "t").unique(maintain_order=True)
    pairs_utf8 = pairs.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8))
    stochastic = pl.DataFrame([list(e) for e in sorted(resolved.stochastic_entities)],
                              schema={c: pl.Utf8 for c in keys}, orient="row")
    parts: list[pl.DataFrame] = []
    direct = broadcast_to_period_time(
        dataclasses.replace(resolved, stochastic_entities=frozenset(), stochastic_key=None),
        entity_dim_aliases, period_filter, filter_zero=filter_zero)
    if direct is not None:
        parts.append(promote_param_to_dt(direct, pairs)
                     .select(*(pl.col(c).cast(pl.Utf8) for c in (*keys, "d", "t")),
                             pl.col("value").cast(pl.Float64))
                     .join(stochastic.lazy(), on=keys, how="anti")
                     .collect())
    folded = (stochastic_time_values(key, resolved.stochastic_entities, dim_cols)
              .rename(dict(zip(dim_cols, keys)))
              .join(pairs_utf8, on=["d", "t"], how="semi"))
    _warn_entities_without_fold(key, resolved.stochastic_entities, folded.select(keys))
    folded = folded.filter(pl.col("value").is_not_null())
    if filter_zero:
        folded = folded.filter(pl.col("value") != 0.0)
    parts.append(folded)
    out = pl.concat(parts)
    enums = get_global_axis_enums()
    if enums is not None:
        out = cast_frame_axes(out, enums)
    out = out.sort(*keys, "d", "t")
    if out.height == 0:
        return None
    return Param((*keys, "d", "t"), out)


def solve_years_represented(source: "InputSource") -> "pl.DataFrame | None":
    """``[name, period, value]`` of ``solve.years_represented`` (Utf8 ``name``, ``period`` in the source's dtype,
    Float64 ``value``), each solve's periods in the order of its map, whatever the map's index name (``period`` or
    Spine's silent ``x``); ``None`` when no solve has a value.

    The one reader of the parameter for the DB-direct consumers.  It resolves the index through
    :func:`resolve_param_shape` (allow-list ``{MAP_PERIOD}``), so a map left with the default index name counts
    the same as one named ``period``; a level named something else stops the run with the resolver's message.
    The map lists the solve's periods in time order (the consumers count the years along it), which their names
    need not sort as (``p2`` before ``p10``): the rows follow the map (the reader's ``parameter_in_map_order``).
    """
    resolved = resolve_param_shape(source, "solve", "years_represented")
    if resolved is None or resolved.frame is None or resolved.period_index_column is None:
        return None
    out = resolved.frame.select(
        pl.col("name").cast(pl.Utf8),
        pl.col(resolved.period_index_column).alias("period"),
        pl.col("value").cast(pl.Float64, strict=False),
    )
    in_order = getattr(source, "parameter_in_map_order", None)
    if in_order is None:
        return out
    ordered = in_order("solve", "years_represented")
    if ordered.height == 0 or len(ordered.columns) != 3:
        return out
    position = (ordered.select(pl.col("name").cast(pl.Utf8), pl.col(ordered.columns[1]).cast(pl.Utf8).alias("__p"))
                .with_row_index("__pos"))
    return (out.with_columns(__p=pl.col("period").cast(pl.Utf8))
               .join(position, on=["name", "__p"], how="left", maintain_order="left")
               .sort("__pos", nulls_last=True, maintain_order=True)
               .select(out.columns))


def broadcast_to_period(
    resolved: "ResolvedShape | None",
    entity_dim_aliases: "str | dict[str, str]",
    period_filter: "pl.DataFrame | None",
    *,
    filter_zero: bool = False,
    filter_null: bool = True,
) -> "Param | None":
    """Resolve a source frame into a ``Param`` for parameters whose
    allow-list excludes time — keeping dims at the authored level.

    Phase E.1 (Δ.17c-Tier3 multi-dim extension):

    ====================  ====================================
    Source shape          Returned Param dims
    ====================  ====================================
    ``Shape.SCALAR``      ``(*entity_keys,)`` / ``(*entity_keys, "d")``
                          (Δ.17c-Tier1 cross-join — see below)
    ``Shape.MAP_PERIOD``  ``(*entity_keys, "d")``
    ====================  ====================================

    ``entity_keys`` is derived from *entity_dim_aliases* (see
    :func:`_resolve_entity_dim_aliases`):

    * ``str`` — the entity class is 0-dim (sole column ``"name"``); the
      string becomes the only entity key (backwards-compatible with all
      pre-Tier3 callers).
    * ``dict[str, str]`` — per-source-column rename for n-dim
      relationship classes; ``entity_keys`` is ordered by
      :attr:`ResolvedShape.entity_dim_columns` so the Param's dim tuple
      is deterministic across runs.

    The returned Param is fully lazy.  For ``MAP_PERIOD`` we inner-join
    on ``period_filter['d']`` to restrict to the active solve's periods.
    For ``SCALAR`` the filter is only consulted as the gating signal —
    no join is needed since a scalar doesn't carry a ``d`` axis.

    Period-keyed rows of an anchor period also apply to its stochastic
    branch periods (module docstring, "Stochastic branch periods").

    Other shapes raise :class:`FlexToolConfigError` (the resolver should
    have rejected them already; this is a defensive guard), as do
    stochastic-time entities (no period-only parameter takes them).
    """
    if resolved is not None and resolved.stochastic_entities:
        raise FlexToolConfigError(
            f"broadcast_to_period: {resolved.stochastic_key} has stochastic-time values, which have a time "
            "axis; read them with broadcast_to_period_time.")
    if resolved is None or resolved.frame is None:
        return None
    resolved = _with_branch_periods(resolved)
    df = resolved.frame
    if df.height == 0:
        return None

    # Δ.17c-Tier3 — multi-dim relationship classes supply a per-source-
    # column rename dict; 0-dim object classes keep the historical
    # single-string signature.  See :func:`_resolve_entity_dim_aliases`.
    rename_map, entity_keys = _resolve_entity_dim_aliases(
        resolved, entity_dim_aliases, "broadcast_to_period")
    lf = df.lazy().pipe(rename_to_axis, rename_map)
    if filter_null:
        lf = lf.filter(pl.col("value").is_not_null())
    if filter_zero:
        lf = lf.filter(pl.col("value") != 0.0)
    # Phase 4 — align producer-side dim dtypes to the canonical Enum
    # vocabulary so the downstream join against ``period_filter`` (which
    # carries Enum d after :func:`apply_derived_a` runs) doesn't trip
    # over Utf8-vs-Enum on the ``d`` (or entity) axis.  See the matching
    # comment in :func:`broadcast_to_period_time`.
    #
    # Failed-cast guard (item 65; mirrors the §3.4 guard of
    # :func:`broadcast_to_period_time`): ``cast_frame_axes`` runs with
    # ``strict=False``, so a ``period`` token outside the model's Enum
    # vocabulary becomes ``null``, and the MAP_PERIOD split below reads a
    # null ``d`` as a scalar default and broadcasts it over every active
    # period.  Drop the rows whose ``period`` was non-null before the cast
    # and null after (DEBUG log); never treat them as a scalar.
    #
    # The cast runs only while an axis-Enum vocabulary is live
    # (``provider.axis_enums``; production loads leave it None, so there
    # the explicit rows meet the solve's periods in the inner join below
    # and an inactive key drops out the same way).  The input check
    # (``validate_period_keys``) stops a mistyped key before this runs,
    # but valid data can still carry a key outside the Enum: a period of
    # another scenario's solve, or one only in ``model.periods_available``
    # (the Enum is the scenario's periods and branch periods).  Without
    # the guard such a row was spread as a scalar over every period, next
    # to the entity's own rows (duplicate (entity, d) keys).
    _has_period = "period" in lf.collect_schema().names()
    if _has_period:
        lf = lf.with_columns(pl.col("period").is_null().alias("__period_was_null"))
    _enums = get_global_axis_enums()
    if _enums is not None:
        lf = cast_frame_axes(lf, _enums)
        if _has_period:
            _failed = (~pl.col("__period_was_null")) & pl.col("period").is_null()
            if _LOGGER.isEnabledFor(logging.DEBUG):
                _n = lf.select(_failed.sum().alias("n")).collect().item()
                if _n:
                    _LOGGER.debug(
                        "broadcast_to_period: dropped %d row(s) with unknown/inactive "
                        "'period' token (failed Enum cast)", _n)
            lf = lf.filter(~_failed)
    if _has_period:
        lf = lf.drop("__period_was_null")

    shape = resolved.shape
    if shape == Shape.SCALAR:
        # Δ.17c-Tier1 — emit ``(entity, d)`` even for scalar sources by
        # cross-joining with the active solve's period axis (one
        # (entity, d, value) row per active period) so eager consumers
        # like :mod:`flextool.engine.model._cumulative_invest` (which
        # does ``cap_param.frame.select("g", "d")``) keep working.
        #
        # Phase E.1's "scalar stays (entity,)" optimisation was designed
        # for Vars/Params consumed exclusively through polar_high's
        # lazy broadcast.  The (entity, d) parameters declared on
        # :class:`FlexData` (e.g. ``p_co2_max_period``,
        # ``pd_max_cumulative_flow``) are documented with a ``(g, d)``
        # contract — emitting ``(entity, d)`` keeps the contract
        # consistent across SCALAR / MAP_PERIOD source shapes.
        if period_filter is None or period_filter.height == 0:
            return None
        d_lf = period_filter.lazy().select("d").unique()
        out_lf = (lf.select(*entity_keys, "value")
                    .join(d_lf, how="cross")
                    .select(*entity_keys, "d", "value"))
        return Param((*entity_keys, "d"), out_lf)
    elif shape == Shape.MAP_PERIOD:
        # Mixed authoring: some entities may carry a scalar default
        # (period column null) while others carry an explicit map.
        # SpineDbReader unifies these into a single frame with a
        # nullable index column; rows with null index represent the
        # entity's scalar default and must be broadcast across all
        # active periods — an INNER JOIN on a null index would drop
        # them silently.  Mirrors the matching split in
        # :func:`broadcast_to_period_time`'s MAP_PERIOD branch.
        #
        # Observed in practice: within a single group parameter one
        # entity authors its value as Map(period→…) while a sibling
        # carries a scalar (Map index null) — without this split the
        # scalar entity drops from the LP.
        lf_p = lf.pipe(rename_to_axis, {"period": "d"})
        if period_filter is not None and period_filter.height > 0:
            d_lf = period_filter.lazy().select("d").unique()
            lf_scalar = (lf_p.filter(pl.col("d").is_null())
                              .select(*entity_keys, "value")
                              .join(d_lf, how="cross")
                              .select(*entity_keys, "d", "value"))
            lf_explicit = (lf_p.filter(pl.col("d").is_not_null())
                                .select(*entity_keys, "d", "value")
                                .join(d_lf, on="d", how="inner")
                                .select(*entity_keys, "d", "value"))
            out_lf = pl.concat([lf_explicit, lf_scalar])
        else:
            # No period_filter — only explicit-period rows can be
            # carried; null-index scalars have no axis to broadcast on.
            out_lf = (lf_p.filter(pl.col("d").is_not_null())
                            .select(*entity_keys, "d", "value"))
        return Param((*entity_keys, "d"), out_lf)
    else:
        raise FlexToolConfigError(
            f"broadcast_to_period: shape {shape.value} is not supported "
            f"for (entity, period) parameters.  Allowed: "
            f"{_allowed_shape_names(_PERIOD_ONLY_SHAPES)}")


def promote_param_to_dt(
    param: "Param",
    dt: "pl.DataFrame | pl.LazyFrame",
) -> "pl.LazyFrame":
    """Return a LazyFrame view of ``param`` whose columns include both
    ``"d"`` and ``"t"`` — promoting via lazy joins on ``dt`` when the
    Param's authored shape is narrower.

    Phase E.1 makes flex_data Params keep their authored dims
    (``(entity,)`` / ``(entity, d)`` / ``(entity, t)`` / ``(entity, d,
    t)``).  Polar_high algebra handles the broadcast lazily at
    constraint emission, but a small number of consumers in the cascade
    do eager ``.frame.join(..., on=["x", "d", "t"], how="left")`` style
    densification (e.g. ``model/core/`` flow_upper_rhs availability fold,
    ``_region_filter._region_data._inject_half_flows``).  Those consumers need a
    (entity, d, t)-shaped LazyFrame on the right-hand side; this helper
    gives it to them without forcing the source Param to materialise
    eagerly.

    * ``(entity, d, t)`` Params — returned unchanged.
    * ``(entity, d)`` — inner-join on ``d`` against ``dt[d, t].unique()``.
    * ``(entity, t)`` — inner-join on ``t`` against ``dt[d, t].unique()``.
    * ``(entity,)`` — cross-join against ``dt[d, t].unique()``.
    """
    lf = param.lazy
    has_d = "d" in param.dims
    has_t = "t" in param.dims
    dt_lf = dt.lazy() if isinstance(dt, pl.DataFrame) else dt
    if has_d and has_t:
        return lf
    dt_sel = dt_lf.select("d", "t").unique()
    if has_d:  # missing t
        return lf.join(dt_sel, on="d", how="inner")
    if has_t:  # missing d
        return lf.join(dt_sel, on="t", how="inner")
    # missing both — scalar-per-entity broadcast over (d, t).
    return lf.join(dt_sel, how="cross")


def fill_default_over_grid(
    param: "Param | None",
    entities: pl.DataFrame,
    steps: pl.DataFrame,
    default: object,
    *,
    name: str,
) -> "Param | None":
    """``param`` over every cell of ``entities × steps``: the authored value where ``param`` has one, else
    ``default``.

        value[k] = param[k restricted to param.dims]    where param has a row
                 = default                              otherwise                ∀ k ∈ entities × steps

    ``entities`` holds the entity key column(s), ``steps`` the solve's ``(d, t)`` **pairs**
    (``dt.select("d", "t")``) or periods (``.select("d")``) — never ``d.unique() × t.unique()``: that product
    is not the timeline and explodes on long runs (CLAUDE.md invariant #2).  The grid is the unique sorted
    entities × the unique sorted steps (after the axis-enum cast; an entity-major cross join that keeps
    order), so the result is already in key order and needs no dedupe or sort of the product.
    ``param.dims`` must be a subset of the grid columns (any shape from :func:`broadcast_to_period` /
    :func:`broadcast_to_period_time`), so one left join on ``param.dims`` broadcasts the narrower shapes.
    ``param=None`` means nothing is authored.  A non-numeric or None ``default`` (no schema default)
    keeps only the grid cells that have an authored value (inner join).

    The authored rows must be unique on ``param.dims``: a duplicate would duplicate grid rows and every
    term built on them would count twice, so it raises :class:`FlexDataIntegrityError` naming ``name``.

    Returns an eager Param (dims = the entity columns then the step columns, rows sorted by them;
    consumers such as the Benders hosted-node checks and the warm-start compare read ``.frame`` as a
    DataFrame), or None when the result is empty.
    """
    from flextool.spinedb_backend._axis_enums import FlexDataIntegrityError

    enums = get_global_axis_enums()
    if enums is not None:
        entities = cast_frame_axes(entities, enums)
        steps = cast_frame_axes(steps, enums)
    entity_keys, step_keys = list(entities.columns), list(steps.columns)
    keys = entity_keys + step_keys
    grid = (entities.unique().sort(entity_keys)
            .join(steps.unique().sort(step_keys), how="cross", maintain_order="left_right"))
    numeric = isinstance(default, (int, float)) and not isinstance(default, bool)
    if param is None:
        if not numeric:
            return None
        out = grid.with_columns(pl.lit(float(default), dtype=pl.Float64).alias("value"))
    else:
        dims = list(param.dims)
        missing = [c for c in dims if c not in keys]
        if missing:
            raise ValueError(f"fill_default_over_grid({name}): Param dims {dims} are not all grid columns {keys}")
        authored = param.lazy.select(*dims, pl.col("value").cast(pl.Float64)).collect()
        dup = authored.select(dims).is_duplicated()
        if dup.any():
            first = authored.filter(dup).row(0, named=True)
            raise FlexDataIntegrityError(
                f"{name}: {int(dup.sum())} authored rows share their key on {dims} (e.g. {first}); each "
                "cell may carry one value.")
        if enums is not None:
            authored = cast_frame_axes(authored, enums)
        mismatched = [c for c in dims if authored.schema[c] != grid.schema[c]]
        if mismatched:
            # Cross-vocabulary dtypes on a key: compare on the grid's dtype; values outside it join nothing.
            authored = authored.with_columns(
                pl.col(c).cast(pl.Utf8).cast(grid.schema[c], strict=False) for c in mismatched)
        out = grid.join(authored, on=dims, how="left" if numeric else "inner", maintain_order="left")
        if numeric:
            out = out.with_columns(pl.col("value").fill_null(float(default)))
    out = out.select(*keys, "value")
    if out.height == 0:
        return None
    return Param(tuple(keys), out)
