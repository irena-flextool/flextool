""":func:`resolve_param_shape`: DB-driven shape detection and the per-parameter allow-list check, per
variant, per entity and per map depth.

Part of :mod:`flextool.engine.input._param_shapes` (see the package docstring)."""
from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._param_shapes._labels import (
    _SHAPE_LABELS,
    _UnrecognisedIndex,
    _allowed_shape_names,
    _check_entity_label_paths,
    _disambiguate_shape_by_value_domain,
    _entity_text,
    _infer_silent_default_labels,
    _levels,
    _normalise_label,
    _period_time_vocab,
    _read_index_names_from_source,
    _shape_from_indices,
    has_silent_labels,
)
from flextool.engine.input._param_shapes._source import (
    _entity_dim_columns_for_frame,
    _run_memo,
    _try_parameter_frame,
    _view_without,
)
from flextool.engine.input._param_shapes._stochastic_time import _stochastic_view, stochastic_time_entities
from flextool.engine.input._param_shapes._table import LADDER_PARAMS, PARAM_ALLOWED_SHAPES, _FACET_SHAPES
from flextool.engine.input._param_shapes._types import LeafKind, ResolvedShape, Shape, _SHAPE_AXES
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.spinedb_backend._axis_enums import FlexDataIntegrityError

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# resolve_param_shape — DB-driven shape detection + validation
# ---------------------------------------------------------------------------


def _recognise_facet_shape(
    raw_labels: "list[str | None]",
    allowed: "set[Shape]",
) -> "Shape | None":
    """Registry-driven detection for facet-leaf shapes.

    Spine-side ``index_name`` labels are user-set per parameter value —
    the user may author ``Map(<anything>)`` with any label they like
    (the spinedb_api default is ``"x"``).  This therefore identifies
    facet-leaf shapes (``MAP_TIER_FACET``, ``MAP_PERIOD_TIER_FACET``)
    from the **shape + position** of the value, not from the labels:

    * Depth of the raw shape info matches the candidate facet shape's
      depth in :data:`_SHAPE_AXES` (``len(map_levels) + 1`` because the
      facet itself sits at the innermost level).
    * The allow-list contains exactly one facet shape at that depth —
      so the structural match is unambiguous.

    When both conditions hold the helper returns the matching facet
    shape.  Otherwise ``None`` and the caller falls back to the legacy
    label-based detection via :func:`_shape_from_indices`.

    The helper does NOT inspect *raw_labels* values — that's the whole
    point: facet recognition is label-agnostic.  We only need the depth
    (``len(raw_labels)``).
    """
    depth = len(raw_labels)
    facet_candidates = [
        s for s in allowed
        if _SHAPE_AXES[s].leaf is LeafKind.FACET_PRICE_QUANTITY
        and len(_SHAPE_AXES[s].map_levels) + 1 == depth
    ]
    if len(facet_candidates) == 1:
        return facet_candidates[0]
    # Zero candidates → not a facet shape; >1 candidates → registry has
    # multiple facet shapes at this depth (no current entries do, but
    # be defensive — fall back to the legacy path which will surface
    # the ambiguity through its own checks).
    return None


# ---------------------------------------------------------------------------
# Per-variant allow-list check (spec fix_map_reading.md §3.3)
# ---------------------------------------------------------------------------


# Dedupe the per-(class, param) INFO line to "one per run" (spec §3.3).
# resolve_param_shape may be called once per sub-solve; this keeps the log
# to a single line for a mixed-shape parameter across the whole process.
_MIXED_SHAPE_LOGGED: "set[tuple[str, str]]" = set()


def _variant_to_shape(variant: "tuple[str, ...]") -> "Shape | None":
    """Map one classified axis path (e.g. ``("period",)``) to a Shape.

    Returns ``None`` for a path that does not correspond to a recognised
    period/time shape (treated as a violation by the caller)."""
    try:
        return _shape_from_indices(list(variant))
    except _UnrecognisedIndex:
        return None


def _entity_axes_map(
    df: "pl.DataFrame",
    ent_cols: "tuple[str, ...]",
) -> "dict[tuple[str, ...], tuple[str, ...]]":
    """Group *df* rows by entity and return each entity's classified axis
    path (``("period",)`` / ``("time",)`` / ``("period", "time")`` / ``()``)
    derived from the non-null ``period`` / ``t`` columns.

    Used only on the error / mixed-shape-logging paths to name entities
    and count per-shape multiplicities — never on the hot path.
    """
    axis_cols = [c for c in ("period", "t") if c in df.columns]
    ent_present = [c for c in ent_cols if c in df.columns]
    out: "dict[tuple[str, ...], set[str]]" = {}
    if not ent_present:
        return {}
    for row in df.select(ent_present + axis_cols).iter_rows(named=True):
        ent = tuple(str(row[c]) for c in ent_present)
        axes = out.setdefault(ent, set())
        if "period" in axis_cols and row.get("period") is not None:
            axes.add("period")
        if "t" in axis_cols and row.get("t") is not None:
            axes.add("time")
    canonical: "dict[tuple[str, ...], tuple[str, ...]]" = {}
    for ent, axes in out.items():
        path: list[str] = []
        if "period" in axes:
            path.append("period")
        if "time" in axes:
            path.append("time")
        canonical[ent] = tuple(path)
    return canonical


def _validate_shape_variants(
    variants: "set[tuple[str, ...]]",
    allowed: "set[Shape]",
    df: "pl.DataFrame",
    ent_cols: "tuple[str, ...]",
    entity_class: str,
    parameter_name: str,
) -> None:
    """Check each per-row shape variant against *allowed* (spec §3.3).

    A combined ``MAP_PERIOD_TIME`` is accepted for a parameter whose
    allow-list lacks it (e.g. ``commodity.price``) as long as every
    individual row shape is allowed.  A genuine 2-D row, or a time map
    on a period-only parameter, is rejected with a
    :class:`FlexToolConfigError` naming the offending entities and the
    shape each was authored with.  Logs one INFO line per (class, param)
    per run when there is more than one variant.
    """
    bad_variants = {
        var for var in variants
        if (_variant_to_shape(var) is None
            or _variant_to_shape(var) not in allowed)
    }
    if bad_variants:
        ent_axes = _entity_axes_map(df, ent_cols)
        parts: list[str] = []
        for var in sorted(bad_variants, key=lambda t: "+".join(t)):
            offenders = sorted(
                "/".join(ent) for ent, path in ent_axes.items()
                if path == var
            )
            shape_name = (
                _variant_to_shape(var).value
                if _variant_to_shape(var) is not None
                else ("+".join(var) if var else "scalar")
            )
            who = ", ".join(offenders[:10]) if offenders else "(unknown)"
            parts.append(f"{shape_name} authored by {who}")
        raise FlexToolConfigError(
            f"Parameter ({entity_class!r}, {parameter_name!r}) has rows "
            f"whose shape is not allowed: {'; '.join(parts)}.  Allowed "
            f"shapes: {_allowed_shape_names(allowed)}.  Edit the source "
            "database so every entity uses an allowed shape, or extend "
            "PARAM_ALLOWED_SHAPES."
        )
    key = (entity_class, parameter_name)
    if len(variants) > 1 and key not in _MIXED_SHAPE_LOGGED:
        _MIXED_SHAPE_LOGGED.add(key)
        from collections import Counter
        ent_axes = _entity_axes_map(df, ent_cols)
        counts = Counter(ent_axes.values())
        rendered = ", ".join(
            f"{('+'.join(path) if path else 'scalar')}: {n}"
            for path, n in sorted(counts.items(), key=lambda kv: "+".join(kv[0]))
        )
        _LOGGER.info(
            "%s.%s: mixed shapes {%s} -> (d,t)",
            entity_class, parameter_name, rendered,
        )


# ---------------------------------------------------------------------------
# Per-entity silent-label fallback (#167, #168)
# ---------------------------------------------------------------------------


def _silent_entity_axes(
    source: "InputSource",
    entity_class: str,
    parameter_name: str,
    df: "pl.DataFrame",
    ent_cols: "list[str]",
    period_filter: "pl.DataFrame | None",
) -> "tuple[frozenset[tuple[str, ...]], dict[tuple[str, ...], str]]":
    """Per-entity classification of a depth-1 silent-label Map's axis, read from
    :meth:`InputSource.parameter_entity_label_paths`.

    Called by :func:`resolve_param_shape` only after the whole-frame probe
    (:func:`_disambiguate_shape_by_value_domain`) stayed ambiguous.  Returns ``(drop, axis_of)``:

    * ``drop`` — silent entities whose keys match NEITHER the active solve's periods nor its timesteps
      (:func:`_period_time_vocab`): they have no value in this solve, exactly like an entity that
      authored nothing.  The caller re-resolves the parameter on a view without them.
    * ``axis_of`` — for every OTHER silent entity, the axis its keys matched (``"period"`` or ``"t"``).
      A labelled entity (an explicit, non-silent ``index_name``) is never a key of this dict: its path
      length is not 1-and-silent, so it is outside this fallback entirely and keeps resolving through the
      normal structural / label path once the drop set (if any) has been removed.

    Both are empty when the source has no ``parameter_entity_label_paths`` (no fallback: the caller keeps
    today's ``None``), when no entity's value is a silent depth-1 map, or when the solve has neither a
    period nor a timestep vocabulary to classify against (*period_filter* without ``d`` or ``t``).

    One vectorized pass over *df* — a ``group_by(ent_cols)`` plus a value-domain membership test, never a
    Python loop per entity: the fallback runs once per roll of a rolling / stochastic solve, and a
    silent-label time map can carry thousands of rows across thousands of entities.  Entity dim columns
    are compared as Utf8 (the frame may be Enum-cast by the axis contract).

    Raises :class:`FlexToolConfigError` naming the entity when a silent entity's keys match both
    vocabularies.
    """
    fn = getattr(source, "parameter_entity_label_paths", None)
    if fn is None:
        return frozenset(), {}
    try:
        paths = fn(entity_class, parameter_name)
    except KeyError:
        return frozenset(), {}
    silent_entities = [ent for ent, path in paths.items()
                       if len(path) == 1 and _normalise_label(path[0]) is None]
    if not silent_entities:
        return frozenset(), {}
    periods_set, timesteps_set = _period_time_vocab(period_filter)
    if periods_set is None and timesteps_set is None:
        return frozenset(), {}

    non_val_cols = [c for c in df.columns if c not in ent_cols and c != "value"]
    if not non_val_cols:
        return frozenset(), {}
    ent_schema = {c: pl.Utf8 for c in ent_cols}
    ent_df = pl.DataFrame([list(e) for e in silent_entities], schema=ent_schema, orient="row")
    keys = (
        df.lazy()
          .select(*(pl.col(c).cast(pl.Utf8) for c in ent_cols),
                  pl.coalesce([pl.col(c).cast(pl.Utf8) for c in non_val_cols]).alias("__key"))
          .join(ent_df.lazy(), on=ent_cols, how="semi")
          .filter(pl.col("__key").is_not_null())
          .group_by(ent_cols, maintain_order=True)
          .agg(pl.col("__key").unique().alias("__keys"))
          .collect()
    )
    periods = sorted(periods_set) if periods_set else []
    timesteps = sorted(timesteps_set) if timesteps_set else []
    classified = keys.with_columns(
        pl.col("__keys").list.eval(pl.element().is_in(periods)).list.any().fill_null(False).alias("__hits_d"),
        pl.col("__keys").list.eval(pl.element().is_in(timesteps)).list.any().fill_null(False).alias("__hits_t"),
    )
    both = classified.filter(pl.col("__hits_d") & pl.col("__hits_t"))
    if both.height > 0:
        bad = "/".join(str(v) for v in both.row(0)[:len(ent_cols)])
        raise FlexToolConfigError(
            f"{entity_class} {bad!r}, parameter {parameter_name!r}: the map keys match both periods and time steps of "
            "the solve; set the map's index name to 'period' or 'time'.")
    axis_of: "dict[tuple[str, ...], str]" = {}
    for row in classified.filter(pl.col("__hits_d") & ~pl.col("__hits_t")).select(ent_cols).iter_rows():
        axis_of[tuple(str(v) for v in row)] = "period"
    for row in classified.filter(pl.col("__hits_t") & ~pl.col("__hits_d")).select(ent_cols).iter_rows():
        axis_of[tuple(str(v) for v in row)] = "t"
    drop = frozenset(
        tuple(str(v) for v in row)
        for row in classified.filter(~pl.col("__hits_d") & ~pl.col("__hits_t")).select(ent_cols).iter_rows()
    )
    return drop, axis_of


def _per_entity_resolved(
    df: "pl.DataFrame",
    ent_cols: "list[str]",
    axis_of: "dict[tuple[str, ...], str]",
    allowed: "set[Shape]",
    entity_class: str,
    parameter_name: str,
) -> "ResolvedShape":
    """Split a depth-1 parameter frame's single, Spine-silent index column into ``period`` / ``t`` per
    entity, using ``axis_of`` (:func:`_silent_entity_axes`'s per-entity classification).

    Only reached without the reader's own axis Enums (:class:`InMemoryReader`): with axis Enums, the recursive retry in :func:`resolve_param_shape` (after
    any ``drop`` entities are removed) has the reader classify every remaining row itself, through its own
    per-row classifier against the reader's GLOBAL vocabulary — which is at least as wide as the active
    solve's — so this helper never runs there.  By the time control reaches here, ``resolve_param_shape``
    has already established that the WHOLE parameter carries exactly one non-entity, non-value column
    (``len(resolved_labels) == 1``): every entity's value, silent or not, was unrolled into that single
    column by the legacy positional path.  A map with a named level over the other axis is not among them: it was
    read in a group of its own (:func:`_separate_map_groups`).  An entity outside ``axis_of`` is therefore always a
    plain scalar (no map at all): its one column is null and its own ``value`` is untouched.

    Builds the per-entity shape ``variants`` exactly as :meth:`SpineDbReader.parameter_shape_info` reports
    them on the reader path (``()`` / ``("period",)`` / ``("time",)``), validates them with
    :func:`_validate_shape_variants` and returns the union :class:`ResolvedShape` (``MAP_PERIOD_TIME``
    when both axes occur among the entities, otherwise the lone one), with the canonical column order
    (``period`` before ``t``) — never ``MAP_TIME_PERIOD``.

    Row order of *df* is preserved throughout (a ``maintain_order`` left join plus ``with_columns`` /
    ``select`` only — the LP-determinism memo); the caller's eventual ``.sort(...)`` in
    ``broadcast_to_period[_time]`` is unaffected either way.
    """
    non_val_cols = [c for c in df.columns if c not in ent_cols and c != "value"]
    shared_col = non_val_cols[0] if non_val_cols else None

    ent_schema = {c: pl.Utf8 for c in ent_cols}
    axis_rows = [[*e, a] for e, a in sorted(axis_of.items())]
    axis_lookup = (
        pl.DataFrame(axis_rows, schema={**ent_schema, "__axis": pl.Utf8}, orient="row")
        if axis_rows else pl.DataFrame(schema={**ent_schema, "__axis": pl.Utf8})
    )
    joined = (
        df.with_columns(pl.col(c).cast(pl.Utf8) for c in ent_cols)
          .join(axis_lookup, on=ent_cols, how="left", maintain_order="left")
    )
    shared = pl.col(shared_col) if shared_col is not None else pl.lit(None, dtype=pl.Utf8)
    out = joined.with_columns(
        period=pl.when(pl.col("__axis") == "period").then(shared).otherwise(None),
        t=pl.when(pl.col("__axis") == "t").then(shared).otherwise(None),
    ).select(*ent_cols, "period", "t", "value")

    return _axis_frame_resolved(out, ent_cols, allowed, entity_class, parameter_name)


def _axis_frame_resolved(
    out: "pl.DataFrame",
    ent_cols: "list[str]",
    allowed: "set[Shape]",
    entity_class: str,
    parameter_name: str,
) -> "ResolvedShape":
    """The :class:`ResolvedShape` of a frame ``[*ent_cols, period, t, value]`` whose rows carry a null
    ``period`` and / or ``t`` where their entity's value has no such level: each entity's shape (its non-null
    axes) is checked with :func:`_validate_shape_variants`, and the result is ``MAP_PERIOD_TIME`` when both
    axes occur, otherwise the lone one (or ``SCALAR``), with the canonical column order (``period`` before
    ``t``)."""
    variants: "set[tuple[str, ...]]" = set()
    for row in out.select(*ent_cols, "period", "t").unique(subset=ent_cols, maintain_order=True).iter_rows(
            named=True):
        path: list[str] = []
        if row["period"] is not None:
            path.append("period")
        if row["t"] is not None:
            path.append("time")
        variants.add(tuple(path))
    _validate_shape_variants(variants, allowed, out, tuple(ent_cols), entity_class, parameter_name)

    any_period = any(v[:1] == ("period",) for v in variants)
    any_time = any("time" in v for v in variants)
    if any_period and any_time:
        shape = Shape.MAP_PERIOD_TIME
        frame = out
    elif any_period:
        shape = Shape.MAP_PERIOD
        frame = out.select(*ent_cols, "period", "value")
    elif any_time:
        shape = Shape.MAP_TIME
        frame = out.select(*ent_cols, "t", "value")
    else:
        shape = Shape.SCALAR
        frame = out.select(*ent_cols, "value")

    return ResolvedShape(
        shape=shape,
        frame=frame,
        entity_dim_columns=tuple(ent_cols),
        period_index_column="period" if shape in (Shape.MAP_PERIOD, Shape.MAP_PERIOD_TIME) else None,
        time_index_column="t" if shape in (Shape.MAP_TIME, Shape.MAP_PERIOD_TIME) else None,
    )


def _separate_map_groups(source: "InputSource", entity_class: str, parameter_name: str,
                         allowed: "set[Shape]") -> "dict[tuple[str, int], list[tuple[str, ...]]] | None":
    """The entities whose maps the reader's one frame may not hold together, by group, or None when it can (also for
    a source without per-entity label paths).  Memoised on the run's reader (the paths do not depend on the solve).

    The reader places a named level by its name and an unnamed one by position, so an unnamed level can go wrong next
    to a map of another axis or depth.  Groups: ``("named", 0)`` the constants and the maps with every level named,
    ``("unnamed", depth)`` the maps of that depth with an unnamed level.  None without an unnamed level, with one
    kind of maps, and for one depth of a parameter that takes only one shape of it (position is then right)."""
    fn = getattr(source, "parameter_entity_label_paths", None)
    if fn is None:
        return None

    def group():
        try:
            paths = fn(entity_class, parameter_name)
        except KeyError:
            return None
        if not has_silent_labels(set(paths.values())):
            return None
        groups: "dict[tuple[str, int], list[tuple[str, ...]]]" = {}
        kinds: "set[tuple[bool, int]]" = set()
        for entity, path in paths.items():
            unnamed = any(_normalise_label(label) is None for label in path)
            groups.setdefault(("unnamed", len(path)) if unnamed else ("named", 0), []).append(entity)
            if path:
                kinds.add((unnamed, len(path)))
        one_depth = len({depth for _unnamed, depth in kinds}) == 1
        if len(kinds) < 2 or (one_depth and not {Shape.MAP_PERIOD, Shape.MAP_TIME} <= allowed):
            return None
        return groups

    return _run_memo(source, ("separate_map_groups", entity_class, parameter_name), group)


def _timeline_steps(source: "InputSource") -> "frozenset[str]":
    """Every time step of the scenario's timelines (empty for a source without them), memoised on the run's reader."""
    def steps() -> "frozenset[str]":
        df = _try_parameter_frame(source, "timeline", "timestep_duration")
        if df is None:
            return frozenset()
        return frozenset(str(v) for c in df.columns if c not in ("name", "value")
                         for v in df.get_column(c).drop_nulls().to_list())
    return _run_memo(source, ("timeline_steps",), steps)


def _keyed_axes(source: "InputSource", view: "InputSource", entity_class: str, parameter_name: str) -> "set[str]":
    """The axes of the one-level maps of *view* (all unnamed), told from the steps of the whole timeline and not from the
    solve's: ``time`` for a map with a key that is a time step, else ``period``.  Empty when *source* has no timeline.
    Memoised on the view."""
    def axes() -> "set[str]":
        steps = _timeline_steps(source)
        df = _try_parameter_frame(view, entity_class, parameter_name) if steps else None
        if df is None:
            return set()
        ent_cols = _entity_dim_columns_for_frame(df, view, entity_class)
        key_cols = [c for c in df.columns if c not in ent_cols and c != "value"]
        if not key_cols:
            return set()
        timed = (df.select(*ent_cols, pl.coalesce([pl.col(c).cast(pl.Utf8) for c in key_cols]).alias("__key"))
                   .filter(pl.col("__key").is_not_null())
                   .group_by(ent_cols).agg(pl.col("__key").is_in(list(steps)).any().alias("__timed")))
        return {"time" if t else "period" for t in timed.get_column("__timed").unique().to_list()}
    return _run_memo(view, ("keyed_axes", entity_class, parameter_name), axes)


def _group_axes_differ(source: "InputSource", entity_class: str, parameter_name: str,
                       groups: "dict[tuple[str, int], list[tuple[str, ...]]]",
                       period_filter: "pl.DataFrame | None") -> bool:
    """Whether the *groups* must be read apart in this solve: maps with more than one level, or one-level maps over
    both axes.  When the unnamed one-level maps are over the axis of the named ones, one frame places them rightly, and
    a map without a value for the solve stays in it for the coverage checks.  A map without a key in the solve is told
    by the whole timeline (:func:`_keyed_axes`): a time map of another roll is not a period map without a value.
    Raises :class:`FlexToolConfigError` for an unnamed map whose keys are on both axes (:func:`_silent_entity_axes`)."""
    paths = source.parameter_entity_label_paths(entity_class, parameter_name)
    if any(len(p) > 1 for p in paths.values()):
        return True
    named = {"period" if _normalise_label(p[0]) == "period" else "time"
             for p in paths.values() if p and _normalise_label(p[0]) is not None}
    if len(named) > 1:
        return True
    view = _view_without(source, entity_class, parameter_name, frozenset(groups["named", 0]), "map_group")
    resolved = _resolve_param_shape(view, entity_class, parameter_name, period_filter, own_values_only=True)
    axes = _keyed_axes(source, view, entity_class, parameter_name)
    if resolved is not None:
        axes = axes | {a for a, c in (("period", resolved.period_index_column),
                                      ("time", resolved.time_index_column)) if c}
    return not axes <= named


def _resolve_by_group(
    source: "InputSource",
    entity_class: str,
    parameter_name: str,
    allowed: "set[Shape]",
    groups: "dict[tuple[str, int], list[tuple[str, ...]]]",
    period_filter: "pl.DataFrame | None",
) -> "ResolvedShape | None":
    """Resolve each group of :func:`_separate_map_groups` on a view without the other groups' values (the usual rules
    per group: labels, allow-list, value-domain probe, per-entity split) and union the groups into one
    ``[entities, period, t, value]`` :class:`ResolvedShape` (:func:`_axis_frame_resolved`).

    A group that resolves to nothing has no value in this solve (its keys are not periods or time steps of
    the solve), except without *period_filter*, where its unnamed levels cannot be told apart: that raises
    :class:`FlexDataIntegrityError` naming the entities.  When a one-level group is read over time next to
    deeper maps, the behaviour-change notice ``unnamed_maps_read_per_depth`` names those entities (before,
    their keys were read as periods)."""
    parts: list[pl.DataFrame] = []
    ent_cols: "list[str] | None" = None
    for group in sorted(groups):
        depth = group[1]
        others = frozenset(e for g, ents in groups.items() if g != group for e in ents)
        view = _view_without(source, entity_class, parameter_name, others, "map_group")
        resolved = _resolve_param_shape(view, entity_class, parameter_name, period_filter, own_values_only=True)
        if resolved is None:
            if period_filter is None:
                names = ", ".join(repr(_entity_text(e)) for e in sorted(groups[group])[:5])
                raise FlexDataIntegrityError(
                    f"{entity_class} {names}, parameter {parameter_name!r}: the value is a map with "
                    f"{_levels(depth)} without index names next to other maps, and here there are no "
                    "solve periods or time steps to tell its levels apart. Name the index levels "
                    "('period' / 'time').")
            continue
        ent_cols = list(resolved.entity_dim_columns)
        frame = resolved.frame
        parts.append(frame.select(
            *(pl.col(c).cast(pl.Utf8) for c in ent_cols),
            (pl.col(resolved.period_index_column).cast(pl.Utf8) if resolved.period_index_column
             else pl.lit(None, dtype=pl.Utf8)).alias("period"),
            (pl.col(resolved.time_index_column).cast(pl.Utf8) if resolved.time_index_column
             else pl.lit(None, dtype=pl.Utf8)).alias("t"),
            "value"))
    if not parts or ent_cols is None:
        return None
    out = pl.concat(parts, how="vertical_relaxed")
    if ("unnamed", 1) in groups and out.filter(pl.col("period").is_not_null() & pl.col("t").is_not_null()).height:
        one_level = pl.DataFrame([list(e) for e in groups["unnamed", 1]], schema={c: pl.Utf8 for c in ent_cols},
                                 orient="row")
        over_time = (out.join(one_level, on=ent_cols, how="semi")
                        .filter(pl.col("t").is_not_null() & pl.col("period").is_null())
                        .select(ent_cols).unique().sort(ent_cols))
        if over_time.height > 0:
            from flextool.engine import _behaviour_changes
            _behaviour_changes.notice(
                "unnamed_maps_read_per_depth", f"{entity_class} {parameter_name} values",
                [_entity_text(row) for row in over_time.iter_rows()])
    return _axis_frame_resolved(out, ent_cols, allowed, entity_class, parameter_name)


_AXIS_WORDS: "dict[tuple[bool, bool], str]" = {
    (True, True): "periods and time", (True, False): "periods", (False, True): "time",
}


def _shape_read_notice(source: "InputSource", entity_class: str, parameter_name: str,
                       resolved: "ResolvedShape") -> None:
    """Print once per (class, parameter) and run which axes the unnamed maps of the parameter were read
    over (their shape was taken from their depth or keys).  Price ladders are left out: their levels are
    placed by depth by definition."""
    if resolved.shape in _FACET_SHAPES or resolved.frame is None:
        return
    from flextool.engine import _behaviour_changes
    key = ("shape_read_from_depth", entity_class, parameter_name)
    if _behaviour_changes.already_warned(key):
        return
    fn = getattr(source, "parameter_entity_label_paths", None)
    if fn is None:
        return
    try:
        paths = fn(entity_class, parameter_name)
    except KeyError:
        return
    unnamed = [e for e, p in paths.items() if p and any(_normalise_label(lbl) is None for lbl in p)]
    if not unnamed:
        return
    ent_cols = list(resolved.entity_dim_columns)
    frame = resolved.frame
    has_p = (pl.col(resolved.period_index_column).is_not_null().any() if resolved.period_index_column
             else pl.lit(False))
    has_t = (pl.col(resolved.time_index_column).is_not_null().any() if resolved.time_index_column
             else pl.lit(False))
    wanted = pl.DataFrame([list(e) for e in unnamed], schema={c: pl.Utf8 for c in ent_cols}, orient="row")
    axes = (frame.lazy()
                 .with_columns(pl.col(c).cast(pl.Utf8) for c in ent_cols)
                 .join(wanted.lazy(), on=ent_cols, how="semi")
                 .group_by(ent_cols).agg(has_p.alias("p"), has_t.alias("t"))
                 .sort(ent_cols).collect())
    groups: "dict[str, list[str]]" = {}
    for row in axes.iter_rows(named=True):
        words = _AXIS_WORDS.get((bool(row["p"]), bool(row["t"])))
        if words is not None:
            groups.setdefault(words, []).append(_entity_text(tuple(row[c] for c in ent_cols)))
    if not groups:
        return
    from flextool import run_warnings
    read = []
    for words, names in groups.items():
        more = f" and {len(names) - 3} more" if len(names) > 3 else ""
        read.append(f"{', '.join(repr(n) for n in names[:3])}{more} over {words}")
    if _behaviour_changes.mark_once(key):
        name = f"{entity_class}.{parameter_name}"
        run_warnings.note("W-0515", [name], details={name: "read " + "; ".join(read)})


def resolve_param_shape(
    source: "InputSource",
    entity_class: str,
    parameter_name: str,
    period_filter: "pl.DataFrame | None" = None,
    *,
    shapes: "frozenset[Shape] | None" = None,
) -> "ResolvedShape | None":
    """DB-driven shape detection + per-parameter allow-list validation.

    Steps:

    1. Look up :data:`PARAM_ALLOWED_SHAPES` for ``(entity_class,
       parameter_name)``.  Missing entry → :class:`FlexToolConfigError`
       (the registry must explicitly list every parameter routed
       through the resolver).
    2. Fetch the parameter frame via
       :meth:`InputSource.parameter_explicit` (falling back to
       :meth:`parameter`).  Empty / None → return ``None`` (the caller
       drops this parameter from FlexData).
    3. Read the raw per-level ``index_name`` labels from the DB.
    4. Map the labels to a :class:`Shape`.  Unrecognised labels OR a
       shape outside the allow-list → :class:`FlexToolConfigError`
       with full context (parameter name, observed labels, allowed
       shapes).

    When the index_name labels are silent-default (e.g. spinedb_api's
    ``"x"``) AND ``period_filter`` is supplied, the resolver probes the
    index column values against the active solve's known periods /
    timesteps (mirroring the legacy CSV pipeline's value-domain
    discrimination in
    :func:`flextool.engine.input._timeline.separate_period_and_timeseries_data`).
    This recovers databases where ``group.co2_price`` is
    authored as ``Map(period→value)`` but the author omitted
    ``index_name`` so the DB stores the silent ``"x"`` label.  Without
    this probing the resolver returns ``None`` and ``p_co2_price`` is
    silently dropped while the feature gate (driven by topology, not
    data) stays active — :func:`flextool.engine.model.core.build_flextool`
    then skips the CO2 cost term with a warning.

    For a :data:`STOCHASTIC_TIME_PARAMS` parameter, the entities authoring a stochastic-time map
    (:func:`stochastic_time_entities`) are left out of the classification: the result describes the
    other entities (an empty ``SCALAR`` frame when there are none) and carries the stochastic ones in
    :attr:`ResolvedShape.stochastic_entities`.

    Per-entity silent-label fallback (#167, #168) — when the whole-frame value-domain probe above
    stays ambiguous (depth 1, the allow-list admits both ``MAP_PERIOD`` and ``MAP_TIME``, and
    *period_filter* is given), the resolver does not give up on the whole parameter: each silent entity
    is classified on its own against the solve's own periods / timesteps
    (:func:`_silent_entity_axes`).  An entity with no key in the solve has no value in this solve — the
    same as an entity that authored nothing at all — and is dropped (re-resolved on a view without it,
    recursively, until nothing more can be dropped); an entity whose keys match BOTH axes raises
    :class:`FlexToolConfigError` naming it.
    This never changes the ``ResolvedShape | None`` contract below — it only changes which entities the
    returned shape (or the ``None``) describes.  Re-evaluated on every call (every roll of a rolling or
    stochastic solve may drop a different set, since *period_filter* is the roll's own window); only the
    view per distinct drop set is memoised (:func:`_view_without`), never the drop set itself.

    Returns ``None`` only when the parameter has no explicit rows AND no scalar default to broadcast
    (the source plugin's None-skip per §4.5), or when every entity was dropped by the per-entity fallback
    and the source has no default to broadcast over the rest.  Otherwise returns a :class:`ResolvedShape`
    carrying everything :func:`broadcast_to_period_time` / :func:`broadcast_to_period` need.

    Every entity's own label path is checked first (:func:`_check_entity_label_paths`): a depth the
    parameter does not take, or a ``period`` / ``time`` name on the wrong level, raises
    :class:`FlexToolConfigError` naming the entity.  When unnamed maps stand
    beside named ones or maps of another depth, each group is read on its own (:func:`_resolve_by_group`).  When a shape was read from
    an unnamed map's depth or keys, a one-line note says so (once per parameter and run).
    """
    resolved = _resolve_param_shape(source, entity_class, parameter_name, period_filter, shapes)
    if resolved is not None:
        _shape_read_notice(source, entity_class, parameter_name, resolved)
        if resolved.key != (entity_class, parameter_name):
            resolved = dataclasses.replace(resolved, key=(entity_class, parameter_name))
    return resolved


def _resolve_param_shape(
    source: "InputSource",
    entity_class: str,
    parameter_name: str,
    period_filter: "pl.DataFrame | None",
    shapes: "frozenset[Shape] | None" = None,
    own_values_only: bool = False,
) -> "ResolvedShape | None":
    """:func:`resolve_param_shape` without the note.  *own_values_only*: None when no entity's own value has a key in
    the solve, instead of the parameter's default for every entity (a part of the entities only: the others have
    values of their own).  *shapes* narrows the allow-list (a subset of it); a
    :data:`LADDER_PARAMS` parameter without it is read as a number / period / time value (its ladders are read by
    :func:`resolve_ladder_param`)."""
    key = (entity_class, parameter_name)
    allowed = PARAM_ALLOWED_SHAPES.get(key)
    if allowed is None:
        raise FlexToolConfigError(
            f"resolve_param_shape: parameter {key!r} is not in "
            f"PARAM_ALLOWED_SHAPES.  Add an explicit allow-list entry "
            f"to flextool/engine/input/_param_shapes/_table.py.")
    if shapes is not None:
        if not set(shapes) <= allowed:
            raise FlexToolConfigError(f"resolve_param_shape: shapes {sorted(s.value for s in shapes)} of {key!r} "
                                      "are not all in its PARAM_ALLOWED_SHAPES entry.")
        allowed = set(shapes)
    elif key in LADDER_PARAMS:
        allowed = allowed - _FACET_SHAPES

    stochastic = stochastic_time_entities(source, entity_class, parameter_name)
    if stochastic:
        # Stochastic-time entities come from the solve's emit; the other entities are resolved on a view
        # without them, so the period / time classifier never sees a depth-3 value.
        view = _stochastic_view(source, entity_class, parameter_name, stochastic)
        view_df = _try_parameter_frame(view, entity_class, parameter_name)
        if view_df is None or view_df.height == 0:
            ent_cols = _entity_dim_columns_for_frame(pl.DataFrame(), source, entity_class)
            resolved = ResolvedShape(
                shape=Shape.SCALAR,
                frame=pl.DataFrame(schema={**{c: pl.Utf8 for c in ent_cols}, "value": pl.Float64}),
                entity_dim_columns=tuple(ent_cols), period_index_column=None, time_index_column=None)
        else:
            resolved = resolve_param_shape(view, entity_class, parameter_name, period_filter=period_filter,
                                           shapes=shapes)
            if resolved is None:
                return None
        return dataclasses.replace(resolved, stochastic_entities=stochastic, stochastic_key=key)

    _check_entity_label_paths(source, entity_class, parameter_name, allowed)
    groups = None
    if not allowed & _FACET_SHAPES:
        groups = _separate_map_groups(source, entity_class, parameter_name, allowed)
        if groups and _group_axes_differ(source, entity_class, parameter_name, groups, period_filter):
            return _resolve_by_group(source, entity_class, parameter_name, allowed, groups, period_filter)

    df = _try_parameter_frame(source, entity_class, parameter_name)
    if df is None or df.height == 0:
        return None

    ent_cols = _entity_dim_columns_for_frame(df, source, entity_class)
    raw_labels = _read_index_names_from_source(
        source, entity_class, parameter_name)
    if groups:
        # Unnamed maps over the axis of the named ones: the reader placed all under the named label, whichever value
        # comes first in the database.
        paths = source.parameter_entity_label_paths(entity_class, parameter_name)
        raw_labels = [next(p[0] for p in paths.values() if p and _normalise_label(p[0]) is not None)]

    # Registry-driven facet recognition.  The legacy
    # label-based ``_shape_from_indices`` can't see the new facet
    # shapes structurally (and shouldn't: facet outer-axis labels are
    # user-set per parameter value).  Try a label-agnostic depth match
    # against the allow-list first; on a hit, build the ResolvedShape
    # straight away — facet shapes share no columns with the legacy
    # period/time rename block, so the rest of the function (which
    # exists for legacy period/time disambiguation) does not apply.
    facet_shape = _recognise_facet_shape(raw_labels, allowed)
    if facet_shape is not None:
        # No column rename needed: the frame's outer-axis column names
        # are user-set and are projected by the facet reader using
        # :func:`facet_keys` against the inner facet level.
        period_col = "period" if "period" in df.columns else None
        time_col = "t" if "t" in df.columns else None
        return ResolvedShape(
            shape=facet_shape,
            frame=df,
            entity_dim_columns=tuple(ent_cols),
            period_index_column=period_col,
            time_index_column=time_col,
        )

    # Disambiguate silent-default ``index_name`` labels
    # against the per-parameter allow-list.  For parameters whose
    # registry entry permits a unique shape at the observed (depth,
    # position), the silent default is unambiguous and we can recover
    # the author's intent without rewriting the DB.  Required to keep
    # the Spine path on parity with the legacy CSV pipeline, which
    # picks index dimensionality from value-domain probing (period
    # tokens vs. timestep tokens) rather than the index_name label —
    # see :func:`flextool.engine.input._timeline.separate_period_and_timeseries_data`.
    resolved_labels = _infer_silent_default_labels(raw_labels, allowed)
    try:
        shape = _shape_from_indices(resolved_labels)
    except _UnrecognisedIndex as exc:
        # User advice: "If does not match, error to the user."
        # We're strict only about *explicit* mismatches (e.g. ``branch`` on
        # a parameter whose allow-list is {scalar, period, time}).  Silent
        # defaults (empty / None / ``x``) collapse to ``shape=None`` below
        # via :func:`_shape_from_indices` and trigger the soft-fallback
        # path instead.
        raise FlexToolConfigError(
            f"Parameter ({entity_class!r}, {parameter_name!r}) carries an "
            f"unrecognised dimension index label {exc.label} (depth "
            f"{exc.depth}).  Allowed shapes: {_allowed_shape_names(allowed)}. "
            "Edit the source database so the Map's index_name reads "
            "'period' or 'time' (matching one of the allowed shapes), or "
            "extend PARAM_ALLOWED_SHAPES if a new shape is intended."
        ) from None

    if shape is None:
        # Ambiguous shape — at least one Map level carries the spinedb_api
        # silent default and the per-parameter allow-list permits multiple
        # interpretations at that depth.  Try value-domain probing against
        # the active solve's known periods / timesteps when *period_filter*
        # is supplied — this mirrors the legacy CSV pipeline's
        # ``separate_period_and_timeseries_data`` discriminator (a Map's
        # index values reveal whether it indexes by period or timestep,
        # regardless of the silent ``"x"`` index_name).
        # Not for unnamed maps over both axes, told by the whole timeline: a time map of another roll would be taken for
        # a period map without a value; the per-entity fallback leaves it out of this solve.
        if len(resolved_labels) != 1 or len(_keyed_axes(source, source, entity_class, parameter_name)) < 2:
            shape = _disambiguate_shape_by_value_domain(
                df, ent_cols, resolved_labels, allowed, period_filter,
            )
        if shape is None:
            # Still ambiguous after the whole-frame probe.  Per-entity fallback (#167, #168): an entity
            # whose silent-label map has no key that is a period or a timestep of this solve has no value
            # in this solve — the same as an entity that authored nothing — so it is dropped and the rest
            # of the parameter is re-resolved without it; when the remaining silent entities split across
            # both axes (only reachable without the reader's own axis Enums — see
            # :func:`_per_entity_resolved`), the frame is built directly.  Runs only for the parameters
            # whose allow-list admits both ``MAP_PERIOD`` and ``MAP_TIME`` at depth 1 (the 21 keys of
            # :data:`PARAM_ALLOWED_SHAPES` that can reach this branch) and only
            # with an active *period_filter* (the probe above already requires one; spelled out again here
            # because this is where the fallback actually changes behaviour).
            if period_filter is not None and {Shape.MAP_PERIOD, Shape.MAP_TIME} <= allowed:
                drop, axis_of = _silent_entity_axes(
                    source, entity_class, parameter_name, df, ent_cols, period_filter,
                )
                if drop:
                    view = _view_without(
                        source, entity_class, parameter_name, drop, "no_key_in_solve",
                    )
                    if own_values_only and not view.parameter_explicit(entity_class, parameter_name).height:
                        return None
                    return _resolve_param_shape(view, entity_class, parameter_name, period_filter, shapes,
                                                own_values_only=own_values_only)
                if axis_of:
                    return _per_entity_resolved(
                        df, ent_cols, axis_of, allowed, entity_class, parameter_name,
                    )
            # Nothing silent was classifiable (no period_filter, no ``parameter_entity_label_paths`` on
            # the source, or no entity at all matches one axis and not the other).  The depth is an allowed
            # one: a depth the parameter does not take was raised by _check_entity_label_paths above.
            # Don't raise; return None so the caller falls back to its non-resolver pathway (typically the
            # seed CSV).
            return None
        # Update the resolved labels so the downstream rename block sees
        # the disambiguated label and renames the silent-default column
        # (typically ``"x"``) to ``"period"`` or ``"t"``.
        resolved_labels = list(_SHAPE_LABELS[shape])

    # Depth-0 string-leaf promotion.  ``_shape_from_indices``
    # only sees the Map-nesting structure — every scalar (numeric or
    # string) collapses to :class:`Shape.SCALAR`.  When the registry
    # entry permits :class:`Shape.SCALAR_STR` but not :class:`Shape.SCALAR`,
    # the author's intent is a constrained-string leaf (per the
    # ``parameter_value_list``); promote so the allow-list check below
    # accepts it.  The leaf type is not confirmed against the DB column
    # dtype: the structural depth-0 match plus the registry's
    # exclusivity unambiguously identifies these params.
    if (shape is Shape.SCALAR
            and Shape.SCALAR_STR in allowed
            and Shape.SCALAR not in allowed):
        shape = Shape.SCALAR_STR

    # Per-variant allow-list check.  When
    # the source exposes ``parameter_shape_variants`` (SpineDbReader /
    # InMemoryReader, for PERIOD_TIME_PARAMS keys), validate each
    # per-row shape against ``allowed`` instead of the combined shape.
    # So a mixed period+time frame (combined ``MAP_PERIOD_TIME``) is
    # accepted for e.g. ``commodity.price`` — whose allow-list lacks
    # ``MAP_PERIOD_TIME`` — as long as every individual row shape is
    # allowed; a genuine 2-D row, or a time map on a period-only
    # parameter, is still rejected.  Falls back to the combined check
    # when the source doesn't expose variants (test stubs) or returns an
    # empty set (non-PERIOD_TIME keys).
    variants: "set[tuple[str, ...]] | None" = None
    variants_fn = getattr(source, "parameter_shape_variants", None)
    if variants_fn is not None:
        try:
            raw_variants = variants_fn(entity_class, parameter_name)
        except (KeyError, AttributeError):
            raw_variants = None
        if raw_variants:
            variants = {tuple(v) for v in raw_variants}
    if variants:
        _validate_shape_variants(
            variants, allowed, df, tuple(ent_cols),
            entity_class, parameter_name,
        )
    elif shape not in allowed:
        # Render observed shape for the message — labels can be empty
        # so reconstruct from the labels list.
        observed = (shape.value if shape is not None
                     else f"index_names={resolved_labels}")
        raise FlexToolConfigError(
            f"Parameter ({entity_class!r}, {parameter_name!r}) was authored "
            f"as {observed} but allowed shapes are: "
            f"{_allowed_shape_names(allowed)}.  Edit the source database "
            "or extend PARAM_ALLOWED_SHAPES."
        )

    # When the resolver filled silent-default
    # ``index_name`` labels from the allow-list, the source frame's
    # columns still carry the silent-default names (e.g. ``"x"``) used
    # by :meth:`SpineDbReader._discover_index_cols`.  Rename them to the
    # canonical broadcast keys (``"period"`` / ``"t"``) so downstream
    # broadcasters can locate the index columns.
    df_for_broadcast = df
    if any(_normalise_label(r) is None for r in raw_labels):
        rename_map: "dict[str, str]" = {}
        # raw_labels and resolved_labels are aligned per depth.  The
        # SpineDbReader put non-entity, non-value columns in depth order;
        # walk them in parallel.
        non_ent_cols = [
            c for c in df.columns if c not in ent_cols and c != "value"
        ]
        for col, raw, resolved_lbl in zip(
            non_ent_cols, raw_labels, resolved_labels,
        ):
            if _normalise_label(raw) is not None:
                continue
            if resolved_lbl == "period" and col != "period":
                rename_map[col] = "period"
            elif resolved_lbl in ("time", "t") and col != "t":
                rename_map[col] = "t"
        if rename_map:
            df_for_broadcast = df.rename(rename_map)

    # Resolve the column names per the (possibly renamed) frame.
    period_col = "period" if "period" in df_for_broadcast.columns else None
    time_col = "t" if "t" in df_for_broadcast.columns else None
    return ResolvedShape(
        shape=shape,
        frame=df_for_broadcast,
        entity_dim_columns=tuple(ent_cols),
        period_index_column=period_col,
        time_index_column=time_col,
    )
