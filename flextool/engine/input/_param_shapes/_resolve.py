""":func:`resolve_param_shape`: DB-driven shape detection and the per-parameter allow-list check, per
variant, per entity and per map depth.

Part of :mod:`flextool.engine.input._param_shapes` (see the package docstring)."""
from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._param_shapes._labels import (
    _UnrecognisedIndex,
    _allowed_shape_names,
    _check_entity_label_paths,
    _entity_text,
    _infer_silent_default_labels,
    _normalise_label,
    _read_index_names_from_source,
    _shape_from_indices,
)
from flextool.engine.input._param_shapes._source import (
    _entity_dim_columns_for_frame,
    _try_parameter_frame,
)
from flextool.engine.input._param_shapes._stochastic_time import _stochastic_view, stochastic_time_entities
from flextool.engine.input._param_shapes._table import LADDER_PARAMS, PARAM_ALLOWED_SHAPES, _FACET_SHAPES
from flextool.engine.input._param_shapes._types import LeafKind, ResolvedShape, Shape, _SHAPE_AXES
from flextool.engine.input._param_shapes._unnamed import named_view
from flextool.engine.input._solve_state import FlexToolConfigError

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

    A map level without an index name (Spine's silent ``x``) is named first, each value by itself, from the allow-list or
    from its own keys (:func:`._unnamed.named_view`): the parameter is read as if its author had written the names, so no
    entity's map changes how another's is read, and a roll does not change it either.

    For a :data:`STOCHASTIC_TIME_PARAMS` parameter, the entities authoring a stochastic-time map
    (:func:`stochastic_time_entities`) are left out of the classification: the result describes the
    other entities (an empty ``SCALAR`` frame when there are none) and carries the stochastic ones in
    :attr:`ResolvedShape.stochastic_entities`.

    Returns ``None`` only when the parameter has no explicit rows AND no scalar default to broadcast
    (the source plugin's None-skip per §4.5), or when an unnamed map cannot be told apart (no timeline in the source and
    no *period_filter*).  Otherwise returns a :class:`ResolvedShape` carrying everything
    :func:`broadcast_to_period_time` / :func:`broadcast_to_period` need.

    Every entity's own label path is checked first (:func:`_check_entity_label_paths`): a depth the
    parameter does not take, or a ``period`` / ``time`` name on the wrong level, raises
    :class:`FlexToolConfigError` naming the entity.  For unnamed maps a one-line note says over which
    axes they were read (once per parameter and run).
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
) -> "ResolvedShape | None":
    """:func:`resolve_param_shape` without the note.  *shapes* narrows the allow-list (a subset of it); a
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
    if not allowed & _FACET_SHAPES:
        named = named_view(source, entity_class, parameter_name, allowed, period_filter)
        if named is None:
            return None
        source = named

    df = _try_parameter_frame(source, entity_class, parameter_name)
    if df is None or df.height == 0:
        return None

    ent_cols = _entity_dim_columns_for_frame(df, source, entity_class)
    raw_labels = _read_index_names_from_source(
        source, entity_class, parameter_name)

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

    # Every level has a name now (:func:`named_view`), except from a source without a label path per entity: there the
    # allow-list names a level when it has one shape for it.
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
        # A level without a name from a source that cannot name it (:func:`named_view`: no label path per entity), and
        # the allow-list has two shapes for it: the caller falls back to its non-resolver pathway.
        return None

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
