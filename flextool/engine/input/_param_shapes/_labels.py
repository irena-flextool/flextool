"""The raw ``index_name`` labels of a parameter's values: label normalisation, the label path of a value
against the allow-list (and its user message), the value-domain probe for silent labels, and reading the
labels from the source.

Part of :mod:`flextool.engine.input._param_shapes` (see the package docstring)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._param_shapes._source import _entity_dim_columns_for_frame, _run_memo, _try_parameter_frame
from flextool.engine.input._param_shapes._table import (
    PARAM_ALLOWED_SHAPES,
    PERIOD_TIME_PARAMS,
    _CURVE_SHAPES,
    _FACET_SHAPES,
)
from flextool.engine.input._param_shapes._types import Shape
from flextool.engine.input._solve_state import FlexToolConfigError

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


def _allowed_shape_names(allowed: "set[Shape]") -> str:
    """Render a stable, sorted comma-separated name list for error messages."""
    return ", ".join(sorted(s.value for s in allowed))


# Labels that the spinedb_api default-fills when the author didn't
# specify ``index_name`` on a Map.  Treated as "silent default" — when the whole parameter stays
# ambiguous even after value-domain probing, the resolver no longer gives up on every entity: each
# silent entity is classified on its own (:func:`_silent_entity_axes`), and only an entity with no key
# in the solve falls through to the seed / leaves the field unset (the same thing an un-authored entity
# does).  The caller never sees this per-entity work directly — it only ever gets back the same
# ``ResolvedShape | None`` contract.  Per the user advice, the error path (raising) applies to
# *explicit* mismatches, not authoring oversights — that still holds per entity (one entity's keys
# matching both axes raises, naming it, instead of silently returning None for the whole parameter).
_SILENT_DEFAULT_LABELS: frozenset[str] = frozenset(("x", ""))


def _normalise_label(n: "str | None") -> "str | None":
    """Lowercase / strip / collapse silent defaults to ``None``."""
    if n is None:
        return None
    if not isinstance(n, str):
        return None
    s = n.strip().lower()
    if not s or s in _SILENT_DEFAULT_LABELS:
        return None
    return s


# Per-shape depth + per-level canonical label, used to disambiguate
# silent-default ``index_name`` labels by consulting the per-parameter
# allow-list.  Each entry: shape → tuple of canonical labels per depth
# level (length 0/1/2).  Mirrors the enum membership.
# For facet-leaf shapes every slot is ``None`` — the author chooses the
# ``index_name`` per parameter value (``"tier"``, ``"i"``, ``"x"``, ...
# are all valid) so structural detection MUST NOT rely on a canonical
# label.  Phase A routes facet recognition through the registry
# allow-list in :func:`resolve_param_shape` instead (see
# :func:`_recognise_facet_shape`).  Listing the slots as ``None`` here
# documents "label-agnostic" semantics — and keeps
# :func:`_infer_silent_default_labels` consistent for these depths
# (the helper only fills slots when the candidate set agrees on a
# canonical label; ``None`` won't promote to anything).
_SHAPE_LABELS: "dict[Shape, tuple[str | None, ...]]" = {
    Shape.SCALAR:                   (),
    Shape.SCALAR_STR:               (),
    Shape.MAP_PERIOD:               ("period",),
    Shape.MAP_TIME:                 ("time",),
    Shape.MAP_PERIOD_TIME:          ("period", "time"),
    Shape.MAP_TIME_PERIOD:          ("time", "period"),
    Shape.MAP_TIER_FACET:           (None, None),
    Shape.MAP_PERIOD_TIER_FACET:    (None, None, None),
    # The load level of a part-load curve: any name except ``period`` / ``time`` (label-agnostic, like a tier).
    Shape.MAP_LOAD:                 (None,),
    Shape.MAP_PERIOD_LOAD:          ("period", None),
}


def _infer_silent_default_labels(
    raw_labels: "list[str | None]",
    allowed: "set[Shape]",
) -> "list[str | None]":
    """Fill silent-default ``index_name`` slots from the allow-list.

    When the DB authored a Map without ``index_name`` (the spinedb_api
    silent default ``"x"``), the raw label collapses to ``None`` through
    :func:`_normalise_label`.  For parameters whose allow-list has a
    *unique* choice at the observed depth + position, the silent default
    is unambiguous: the registry only permits one shape with that
    depth/position, so the author's intent is recoverable without
    rewriting the DB.

    Example: ``("group", "co2_max_period")`` admits
    ``{SCALAR, MAP_PERIOD}``.  Depth=1 admits only ``MAP_PERIOD`` →
    position-0 label is unambiguously ``"period"``.  Depth=1 for
    ``("commodity", "price")`` admits both ``MAP_PERIOD`` and
    ``MAP_TIME``: position-0 stays ``None`` (genuinely ambiguous; the
    caller falls back).

    Returns a fresh list with disambiguated labels filled in; original
    non-silent labels are passed through unchanged.  The output has the
    same length as ``raw_labels``.
    """
    normalised = [_normalise_label(n) for n in raw_labels]
    depth = len(normalised)
    if all(n is not None for n in normalised):
        # No silent defaults to disambiguate.
        return normalised
    # Per the allow-list, which canonical-label tuples have matching
    # depth?  Only shapes at the observed depth.
    candidates = [
        _SHAPE_LABELS[s] for s in allowed if len(_SHAPE_LABELS[s]) == depth
    ]
    if not candidates:
        # No allowed shape at this depth — leave it for the post-resolve
        # allow-list check / unresolved-shape branch.
        return normalised
    # For each position, the unique label across all candidates fills
    # silent defaults.  Mixed positions stay ambiguous.
    filled: "list[str | None]" = list(normalised)
    for pos in range(depth):
        if filled[pos] is not None:
            continue
        labels_at_pos = {cand[pos] for cand in candidates}
        if len(labels_at_pos) == 1:
            filled[pos] = next(iter(labels_at_pos))
    return filled


def _shape_from_indices(index_names: "list[str | None]",
                        ) -> "Shape | None":
    """Map a depth-ordered list of raw ``index_name`` labels to a
    :class:`Shape`.

    The user advice "If it says period, it is period; if it says time,
    it is time. If does not match, error to the user." is enforced
    here for *explicit* mismatches.  Empty / ``None`` / spinedb_api's
    ``"x"`` silent default propagate as ambiguity → ``return None``,
    letting the caller fall through to whatever non-resolver pathway
    the seed used to fill (see Δ.18+ punch-list to clean up fixtures
    that author Maps without ``index_name``).

    Returns ``None`` when at least one level is a silent default
    (cannot disambiguate without DB-side authoring fix).
    Returns the resolved :class:`Shape` when every level is explicitly
    "period" or "time" / "t".
    Raises :class:`_UnrecognisedIndex` when at least one level carries
    an explicit label outside that set (e.g. "tier", "branch").
    """
    # Canonical normalisation: silent defaults collapse to None.
    normalised = [_normalise_label(n) for n in index_names]

    # Silent defaults at any level → return None (ambiguous; caller
    # falls back).  We DON'T raise here because the spinedb_api default
    # is a silent oversight, not a deliberate mismatch.
    #
    # Phase A note: registry-driven recognition of facet-leaf shapes
    # (``MAP_TIER_FACET``, ``MAP_PERIOD_TIER_FACET``) does NOT live
    # here — :func:`resolve_param_shape` handles it via the allow-list
    # because the user can author any ``index_name`` they want for the
    # outer Map levels (``index_name`` is user-set; ``"x"`` is the
    # spinedb_api default when unset).  The shape + position is what
    # identifies the parameter family; label inspection only
    # disambiguates the legacy depth-1 / depth-2 period-vs-time case
    # below.
    if any(n is None for n in normalised):
        return None

    if len(normalised) == 0:
        return Shape.SCALAR
    if len(normalised) == 1:
        n0 = normalised[0]
        if n0 == "period":
            return Shape.MAP_PERIOD
        if n0 in ("time", "t"):
            return Shape.MAP_TIME
        raise _UnrecognisedIndex(n0, depth=0)
    if len(normalised) == 2:
        n0, n1 = normalised[0], normalised[1]
        if n0 == "period" and n1 in ("time", "t"):
            return Shape.MAP_PERIOD_TIME
        if n0 in ("time", "t") and n1 == "period":
            return Shape.MAP_TIME_PERIOD
        raise _UnrecognisedIndex(f"({n0!r}, {n1!r})", depth=0)
    # Higher depth — not supported here.
    raise _UnrecognisedIndex(
        f"depth {len(normalised)} (got {normalised})", depth=0,
    )


def check_index_name_path(entity_class: str, parameter_name: str, entity_name: str,
                          index_names: "list[str | None]") -> Shape:
    """The :class:`Shape` of one value with raw per-level ``index_name`` labels ``index_names``
    (``[]`` = scalar), validated against :data:`PARAM_ALLOWED_SHAPES`.

    The same label rules as :func:`resolve_param_shape`: a silent label (``x`` / empty / None) takes
    the allow-list's unique label at its depth.  For readers that see the raw Spine values without an
    :class:`InputSource` (``_timeline.TimelineConfig``).  Raises :class:`FlexToolConfigError` when the
    labels are not a valid axis, stay ambiguous, or give a shape outside the allow-list.
    """
    key = (entity_class, parameter_name)
    allowed = PARAM_ALLOWED_SHAPES.get(key)
    if allowed is None:
        raise FlexToolConfigError(
            f"check_index_name_path: parameter {key!r} is not in PARAM_ALLOWED_SHAPES.")
    labels = _infer_silent_default_labels(list(index_names), allowed)
    try:
        shape = _shape_from_indices(labels)
    except _UnrecognisedIndex as exc:
        raise FlexToolConfigError(
            f"Parameter ({entity_class!r}, {parameter_name!r}) of {entity_name!r} carries an unrecognised "
            f"index_name {exc.label}.  Allowed shapes: {_allowed_shape_names(allowed)}.") from None
    if shape is None or shape not in allowed:
        observed = shape.value if shape is not None else f"index_names={list(index_names)}"
        raise FlexToolConfigError(
            f"Parameter ({entity_class!r}, {parameter_name!r}) of {entity_name!r} was authored as {observed} "
            f"but allowed shapes are: {_allowed_shape_names(allowed)}.")
    return shape


def shape_rank(shape: Shape) -> int:
    """The number of index levels of a value of *shape* (0 for a constant): the length of its
    :data:`_SHAPE_LABELS` entry.  The single source of a shape's depth (also the schema's map rank)."""
    return len(_SHAPE_LABELS[shape])


#: What each map shape is over, in user words (:func:`allowed_shapes_in_words`).
_SHAPE_WORDS: "dict[Shape, str]" = {
    Shape.MAP_PERIOD: "periods",
    Shape.MAP_TIME: "time",
    Shape.MAP_PERIOD_TIME: "periods and time",
    Shape.MAP_TIME_PERIOD: "time and periods",
    Shape.MAP_TIER_FACET: "tiers and price / quantity",
    Shape.MAP_PERIOD_TIER_FACET: "periods, tiers and price / quantity",
}
#: A shape said as a whole in user words (:func:`allowed_shapes_in_words`), instead of "a map over ...".
_SHAPE_PHRASES: "dict[Shape, str]" = {
    Shape.MAP_LOAD: "a curve (map over load shares)",
    Shape.MAP_PERIOD_LOAD: "a curve per period (map over periods of maps over load shares)",
}


def is_ladder_path(path: "tuple[str | None, ...]") -> bool:
    """Whether a value with the raw per-level labels *path* is a tier ladder of a :data:`LADDER_PARAMS` parameter:
    two or three levels, the one above the last (the price / quantity level) named ``tier``."""
    return len(path) in (2, 3) and _normalise_label(path[-2]) == "tier"


def _levels(n: int) -> str:
    return f"{n} level" if n == 1 else f"{n} levels"


def allowed_shapes_in_words(allowed: "set[Shape]") -> str:
    """*allowed* for a user message: ``a constant, or a map over periods or over time (1 level)``."""
    parts: list[str] = []
    if allowed & {Shape.SCALAR, Shape.SCALAR_STR}:
        parts.append("a constant")
    for shape in sorted(allowed & set(_SHAPE_PHRASES), key=shape_rank):
        parts.append(_SHAPE_PHRASES[shape])
    by_rank: "dict[int, list[Shape]]" = {}
    for shape in allowed:
        if shape_rank(shape) and shape not in _SHAPE_PHRASES:
            by_rank.setdefault(shape_rank(shape), []).append(shape)
    for rank in sorted(by_rank):
        over = " or over ".join(_SHAPE_WORDS[s] for s in sorted(by_rank[rank], key=lambda s: s.value))
        parts.append(f"a map over {over} ({_levels(rank)})")
    return ", or ".join(parts)


def _entity_text(entity: "tuple[str, ...]") -> str:
    return "/".join(str(e) for e in entity)


def _label_path_problem(path: "tuple[str | None, ...]", allowed: "set[Shape]",
                        period_time_param: bool) -> "str | None":
    """Why one value with raw per-level labels *path* cannot be one of the *allowed* shapes, or None.

    (1) its depth is not the rank of an allowed shape; (2) an explicit label is one that no allowed shape of
    that depth has at that level (a period / time parameter places its levels by label, so there the order of
    ``period`` and ``time`` is free).  Silent labels (``x`` / empty) are accepted: their axis is decided from
    the value's keys later.  Price-ladder levels: level 1 of a 3-level ladder is the period (named ``period``
    or unnamed); the tier and price / quantity levels may have any name except ``period`` / ``time``.  Part-load
    curve levels: level 1 of a 2-level curve is the period (named ``period`` or unnamed); the load level may have
    any name except ``period`` / ``time``.  A parameter that takes both numbers and ladders (:data:`LADDER_PARAMS`):
    a value whose tier level is named ``tier`` (:func:`is_ladder_path`) is checked as a ladder, any other as a
    constant or a period / time map.
    """
    if allowed & _FACET_SHAPES and allowed - _FACET_SHAPES:
        if is_ladder_path(tuple(path)):
            return _label_path_problem(path, allowed & _FACET_SHAPES, False)
        allowed = allowed - _FACET_SHAPES
    norm = ["time" if n == "t" else n for n in (_normalise_label(lbl) for lbl in path)]
    depth = len(norm)
    candidates = [s for s in allowed if shape_rank(s) == depth]
    if not candidates:
        return ("the value is a constant" if depth == 0
                else f"the value has {depth} index level{'' if depth == 1 else 's'}")
    explicit = [(pos, n) for pos, n in enumerate(norm) if n is not None]
    if not explicit:
        return None
    if all(s in _FACET_SHAPES for s in candidates):
        for pos, n in explicit:
            if depth == 3 and pos == 0:
                if n != "period":
                    return (f"level 1 of the value is named {path[pos]!r}; level 1 of a 3-level ladder is the "
                            "period (name it 'period' or leave it unnamed)")
                continue
            if n in ("period", "time"):
                return (f"level {pos + 1} of the value is named {path[pos]!r}, but that is a tier or a "
                        "price / quantity level")
        return None
    if all(s in _CURVE_SHAPES for s in candidates):
        for pos, n in explicit:
            if depth == 2 and pos == 0:
                if n != "period":
                    return (f"level 1 of the value is named {path[pos]!r}; level 1 of a 2-level curve is the "
                            "period (name it 'period' or leave it unnamed)")
                continue
            if n in ("period", "time"):
                return f"level {pos + 1} of the value is named {path[pos]!r}, but that is the load share level"
        return None
    for shape in candidates:
        labels = _SHAPE_LABELS[shape]
        if period_time_param:
            names = [n for _pos, n in explicit]
            if all(n in labels for n in names) and len(set(names)) == len(names):
                return None
        elif all(labels[pos] == n for pos, n in explicit):
            return None
    named = ", ".join(f"level {pos + 1} {path[pos]!r}" for pos, _n in explicit)
    return f"the index levels of the value are named {named}"


def _check_entity_label_paths(source: "InputSource", entity_class: str, parameter_name: str,
                              allowed: "set[Shape]") -> None:
    """Check every entity's raw label path (:meth:`InputSource.parameter_entity_label_paths`) against
    *allowed* (:func:`_label_path_problem`) and raise :class:`FlexToolConfigError` naming the entities whose
    value cannot be one of the allowed shapes.  A source without per-entity paths is not checked.  Memoised on
    the run's reader (the paths do not depend on the solve)."""
    fn = getattr(source, "parameter_entity_label_paths", None)
    if fn is None:
        return

    def check() -> bool:
        try:
            paths = fn(entity_class, parameter_name)
        except KeyError:
            return True
        message = entity_label_path_error(entity_class, parameter_name, paths, allowed)
        if message is not None:
            raise FlexToolConfigError(message)
        return True

    _run_memo(source, ("entity_label_path_check", entity_class, parameter_name), check)


def entity_label_path_error(entity_class: str, parameter_name: str,
                            paths: "dict[tuple[str, ...], tuple[str | None, ...]]",
                            allowed: "set[Shape] | None" = None) -> "str | None":
    """The error message for the entities whose raw label path (``{entity: path}``, ``()`` for a constant) cannot
    be one of the *allowed* shapes (default: the parameter's :data:`PARAM_ALLOWED_SHAPES` entry), or ``None``.

    Shared by the reader's check (:func:`_check_entity_label_paths`) and the input derivation's checks of the raw
    database values (``input_derivation._validators``), so both give the same message."""
    if allowed is None:
        allowed = PARAM_ALLOWED_SHAPES[(entity_class, parameter_name)]
    pt = (entity_class, parameter_name) in PERIOD_TIME_PARAMS
    problems = []
    for entity, path in sorted(paths.items()):
        problem = _label_path_problem(tuple(path), allowed, pt)
        if problem is not None:
            problems.append(f"{entity_class} {_entity_text(entity)!r}, parameter {parameter_name!r}: {problem}")
    if not problems:
        return None
    more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
    if allowed <= _CURVE_SHAPES:
        hint = "Name level 1 of a curve per period 'period' or leave it unnamed."
    elif allowed & _FACET_SHAPES and allowed - _FACET_SHAPES:
        hint = ("Name the map's index levels 'period' / 'time' as the parameter expects, or leave them unnamed; name "
                "the tier level of a ladder 'tier'.")
    else:
        hint = "Name the map's index levels 'period' / 'time' as the parameter expects, or leave them unnamed."
    return (f"{'; '.join(problems[:5])}{more}. This parameter takes {allowed_shapes_in_words(allowed)}. "
            f"{hint}")


class _UnrecognisedIndex(Exception):
    """Internal sentinel for :func:`_shape_from_indices` — caller maps
    to :class:`FlexToolConfigError` with full context."""

    def __init__(self, label: str, depth: int):
        super().__init__(label)
        self.label = label
        self.depth = depth


def _period_time_vocab(
    period_filter: "pl.DataFrame | None",
) -> "tuple[set[str] | None, set[str] | None]":
    """The period / timestep vocabularies a silent-default Map's keys are classified against.

    Periods are the active solve's own ``d`` plus, when a stochastic load has armed them
    (:func:`flextool.engine.preprocess.params._branch.active_branch_anchor_pairs`), the anchor periods of
    the active branch-anchor pairs — a labelled ``{anchor: v}`` row keeps its value for the branch periods
    through :func:`_with_branch_periods` / ``inherit_active_branch_periods`` even when the anchor itself
    has left ``d`` (a non-realized forecast branch under the forecasts-only stochastic fan).  Classifying
    a silent-label row against the same, wider universe keeps the silent and the labelled path from
    diverging.  Timesteps are the active solve's own ``t``, unchanged.

    Shared by :func:`_disambiguate_shape_by_value_domain` (the whole-parameter probe) and
    :func:`_silent_entity_axes` (the per-entity fallback) so the two cannot disagree.  Either element is
    ``None`` when *period_filter* is ``None`` or lacks that column.
    """
    if period_filter is None:
        return None, None
    pf_cols = period_filter.columns
    periods_set: "set[str] | None" = None
    timesteps_set: "set[str] | None" = None
    if "d" in pf_cols:
        periods_set = set(
            period_filter.lazy()
                         .select(pl.col("d").cast(pl.Utf8))
                         .unique()
                         .collect()
                         .get_column("d")
                         .to_list()
        )
        # Function-local import: input -> preprocess, kept out of the module import order (mirrors
        # ``_with_branch_periods``).
        from flextool.engine.preprocess.params._branch import active_branch_anchor_pairs
        pairs = active_branch_anchor_pairs()
        if pairs is not None and pairs.height > 0:
            periods_set = periods_set | set(pairs.get_column("anchor").cast(pl.Utf8).to_list())
    if "t" in pf_cols:
        timesteps_set = set(
            period_filter.lazy()
                         .select(pl.col("t").cast(pl.Utf8))
                         .unique()
                         .collect()
                         .get_column("t")
                         .to_list()
        )
    return periods_set, timesteps_set


def _disambiguate_shape_by_value_domain(
    df: "pl.DataFrame",
    ent_cols: "list[str]",
    resolved_labels: "list[str | None]",
    allowed: "set[Shape]",
    period_filter: "pl.DataFrame | None",
) -> "Shape | None":
    """Value-domain probing fallback for silent-default ``index_name`` Maps.

    When the registry permits multiple shapes at the observed depth
    (e.g. ``("group", "co2_price")`` admits both ``MAP_PERIOD`` and
    ``MAP_TIME``) and the DB carried no ``index_name`` label, we
    cannot decide structurally.  Mirroring the legacy CSV pipeline
    (``_timeline.separate_period_and_timeseries_data``), we look at
    the Map's actual index values: a Map keyed by ``y2019, y2020, ...``
    is :class:`Shape.MAP_PERIOD`; a Map keyed by ``t0001, t0002, ...``
    is :class:`Shape.MAP_TIME`.

    Requires *period_filter* with columns ``d`` (periods) and ``t``
    (timesteps); the period universe also includes the active stochastic
    branch-anchor periods (:func:`_period_time_vocab`), so a labelled and
    a silent-default map of the same entity never disagree.  Returns
    ``None`` when probing is impossible (no filter, no candidates, mixed
    values matching neither set).

    Currently only handles depth-1 ambiguity (a single Map level).  For
    depth-2 Maps we don't yet probe — the registry's allow-list usually
    fixes the ordering by allowing only one 2d shape at a time, so the
    silent-default case there is rare; the standard structural pathway
    handles every fixture observed in the cascade gate as of 2026-05.
    """
    if period_filter is None:
        return None
    depth = len(resolved_labels)
    if depth != 1:
        return None
    # Identify the silent-default level (the only position with None
    # in resolved_labels — every other depth-1 case yielded a definite
    # shape above and never reached this fallback).
    if resolved_labels[0] is not None:
        return None
    # The candidate set at depth 1 is the intersection of *allowed* with
    # depth-1 shapes: at most MAP_PERIOD and MAP_TIME.
    candidates = {s for s in allowed
                  if len(_SHAPE_LABELS[s]) == 1
                  and s in (Shape.MAP_PERIOD, Shape.MAP_TIME)}
    if not candidates:
        return None
    # Locate the index column (the first non-entity, non-value column).
    non_ent_cols = [
        c for c in df.columns if c not in ent_cols and c != "value"
    ]
    if len(non_ent_cols) != 1:
        # Defensive: depth-1 frame should carry exactly one index column.
        return None
    idx_col = non_ent_cols[0]
    # Get distinct index values from the frame.
    try:
        idx_values = (
            df.lazy()
              .select(pl.col(idx_col).cast(pl.Utf8))
              .unique()
              .collect()
              .get_column(idx_col)
              .to_list()
        )
    except Exception:
        return None
    if not idx_values:
        return None
    idx_set = {str(v) for v in idx_values if v is not None}
    # Build the period / timestep universes from period_filter (+ active branch anchors).
    periods_set, timesteps_set = _period_time_vocab(period_filter)
    # Intersects-and-not-the-other: the index must overlap exactly one
    # universe and not the other.  We use intersection (not subset) so a
    # Map authored with more periods than the active solve realises still
    # resolves cleanly — extra (inactive-period) keys are dropped
    # downstream by ``_filter_param_by_periods``.  Mixed (overlaps both)
    # or no-overlap → genuinely ambiguous → don't guess.
    hits_periods   = bool(periods_set)   and bool(idx_set & periods_set)
    hits_timesteps = bool(timesteps_set) and bool(idx_set & timesteps_set)
    if hits_periods and not hits_timesteps and Shape.MAP_PERIOD in candidates:
        return Shape.MAP_PERIOD
    if hits_timesteps and not hits_periods and Shape.MAP_TIME in candidates:
        return Shape.MAP_TIME
    return None


def _read_index_names_from_source(
    source: "InputSource",
    entity_class: str,
    parameter_name: str,
) -> "list[str | None]":
    """Read the raw per-level ``index_name`` labels from the source.

    Honours the user advice "read from database the dimensionality of
    the parameter" and "read the dimension index label from the
    database".

    Implementation:

    * If the source provides :meth:`parameter_shape_info`, use it (the
      canonical path — see :class:`SpineDbReader.parameter_shape_info`).
    * Otherwise (e.g. :class:`InMemoryReader` in unit tests), inspect
      the parameter frame's columns directly.  This is the legacy path;
      InMemoryReader test fixtures author frames with column names
      already matching the resolved shape.

    Returns a list of raw labels per nesting depth (length 0 for
    scalar; length 1/2 for maps).  Labels may be ``None`` when the DB
    didn't author one — the caller will raise via the
    :class:`_UnrecognisedIndex` path.
    """
    fn = getattr(source, "parameter_shape_info", None)
    if fn is not None:
        return list(fn(entity_class, parameter_name))
    # Fallback path (InMemoryReader): infer from the frame's column
    # names, treating the first non-entity column as depth-0 etc.
    df = _try_parameter_frame(source, entity_class, parameter_name)
    if df is None or df.height == 0:
        return []
    ent_cols = _entity_dim_columns_for_frame(df, source, entity_class)
    cols = [c for c in df.columns if c not in ent_cols and c != "value"]
    # The frame's column names are the post-normalisation labels
    # (period stays "period"; time → "t" via SpineDbReader).  We translate
    # back to canonical labels for the shape resolver.
    out: list[str | None] = []
    for c in cols:
        if c == "period":
            out.append("period")
        elif c in ("t", "time"):
            out.append("time")
        else:
            out.append(c)
    return out


def parameter_index_label_paths(
    source: "InputSource",
    entity_class: str,
    parameter_name: str,
) -> "set[tuple[str | None, ...]]":
    """The distinct raw ``index_name`` paths of the parameter's values (``()`` = scalar), read without
    classifying any level.

    The period / time classifier (``parameter_shape_info`` on a ``PERIOD_TIME_PARAMS`` key) raises on an
    explicit label that is not ``period`` / ``time`` (e.g. ``branch`` of a stochastic-time map), so a
    caller that must recognise rank 3 before resolving asks this first.  Uses the source's own
    ``parameter_index_label_paths`` when it has one (``SpineDbReader``, ``InMemoryReader``); other
    sources fall back to the raw label list.  An unknown parameter has no paths.
    """
    fn = getattr(source, "parameter_index_label_paths", None)
    try:
        if fn is not None:
            return set(fn(entity_class, parameter_name))
        labels = _read_index_names_from_source(source, entity_class, parameter_name)
    except (KeyError, AttributeError):
        return set()
    return {tuple(labels)}


def has_silent_labels(paths: "set[tuple[str | None, ...]]") -> bool:
    """Whether some Map level carries Spine's silent default label (``x`` / empty / None), whose axis the
    resolver may decide by probing the solve's periods and timesteps."""
    return any(_normalise_label(lbl) is None for p in paths for lbl in p)
