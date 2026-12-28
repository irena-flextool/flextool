"""Reading a parameter from the input source: the run memo, a view without some entities' values, the
parameter frame and its entity dim columns.

Part of :mod:`flextool.engine.input._param_shapes` (see the package docstring)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._solve_state import FlexToolConfigError

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


def _run_memo(source: "InputSource", key: tuple, factory):
    """``factory()`` memoised on the run's reader when it has ``run_memo`` (data-only values)."""
    memo = getattr(source, "run_memo", None)
    return memo(key, factory) if memo is not None else factory()


def _run_memo_on(source: "InputSource", key: tuple, anchors: tuple, factory):
    """:func:`_run_memo` under ``key`` and the identity of each object of ``anchors``: the state of the load
    being built that the value depends on besides the reader's data (the live axis-enum vocabulary, the load's
    process classification frame).  One run shares the same anchor objects across its loads (the level Providers
    copy the cascade's frames by reference), so they hit; a load with other anchors computes, and memoises, its
    own value.  The entry holds the anchors, so no other object can take their ids while it lives."""
    return _run_memo(source, (*key, *(id(a) for a in anchors)), lambda: (anchors, factory()))[1]


def _view_without(source: "InputSource", entity_class: str, parameter_name: str,
                  entities: "frozenset[tuple[str, ...]]", tag: str) -> "InputSource":
    """``source`` without ``entities``' values of ``(entity_class, parameter_name)``, memoised on the run's
    reader under ``(tag, entity_class, parameter_name, entities)``.

    ``tag`` separates callers with different memo-validity assumptions:

    * ``"stochastic_time_view"`` (:func:`_stochastic_view`) — the entity set is solve-agnostic (every
      stochastic-time entity of the parameter, independent of the active roll), so one view serves every
      call of a run.
    * ``"no_key_in_solve"`` (the silent-label fallback, :func:`resolve_param_shape`) — the entity set is
      the active solve's own drop set (:func:`_silent_entity_axes`), so it is recomputed, and a fresh view
      memoised, on every roll; the number of distinct views is bounded by the number of distinct drop sets,
      at most one per solve.
    * ``"map_group"`` (:func:`_resolve_by_group`) — the other groups of :func:`_separate_map_groups`, which come from
      the authored index names, so one view per group serves every call of a run.

    Raises :class:`FlexToolConfigError` when the source has no ``without_entities`` (every production
    reader does; a test stub that doesn't is not expected to reach a caller).
    """
    fn = getattr(source, "without_entities", None)
    if fn is None:
        raise FlexToolConfigError(
            f"{entity_class}.{parameter_name}: the input source {type(source).__name__} reports values to hide "
            "from the period / time reader but cannot (no without_entities).")
    return _run_memo(source, (tag, entity_class, parameter_name, frozenset(entities)),
                     lambda: fn(entity_class, parameter_name, sorted(entities)))


def _try_parameter_frame(
    source: "InputSource",
    entity_class: str,
    parameter_name: str,
) -> "pl.DataFrame | None":
    """Wrap ``source.parameter_explicit`` / ``source.parameter`` with
    None-on-KeyError semantics.  Used by both the InMemory shape-info
    fallback and by :func:`resolve_param_shape` to fetch the data.

    When ``parameter_explicit`` returns an empty frame (no
    explicit overrides for any entity), fall through to ``parameter``
    so the schema default (e.g. ``availability = 1.0``) is consulted.
    Without this fall-through, the resolver dropped fields whose
    Spine value is purely the default (``p_process_availability`` on
    fixtures where every unit/connection inherits the 1.0 default,
    e.g. ``work_lh2_three_region``) — the slow path's CSV
    preprocessing always writes the default-broadcast rows so the
    fast path was missing data.

    Parameters with ``default_value=None`` (the §4.5 None-skip family)
    behave unchanged: ``parameter`` still returns the explicit-only
    frame, so an empty result remains an empty result and the resolver
    correctly drops the field.
    """
    try:
        explicit = source.parameter_explicit(entity_class, parameter_name)
    except (KeyError, AttributeError):
        explicit = None
    if explicit is not None and explicit.height > 0:
        return explicit
    try:
        return source.parameter(entity_class, parameter_name)
    except (KeyError, AttributeError):
        # AttributeError covers stub ``InputSource`` implementations in
        # unit tests that only override ``parameter_explicit`` (e.g.
        # ``_ZeroStartupSource`` in ``test_a04_a05_online_ramp.py``).
        return explicit


def _entity_dim_columns_for_frame(
    df: "pl.DataFrame",
    source: "InputSource",
    entity_class: str,
) -> list[str]:
    """Best-effort recovery of the entity dim columns of *df* by
    consulting :meth:`InputSource.entities` for the class.

    For 0-dim classes the column name is ``"name"``; for n-relationships
    it's the dim-class names with repeats disambiguated.  When
    :meth:`entities` raises KeyError (unknown class), fall back to
    ``["name"]`` — defensive; the registry only references known
    classes.
    """
    try:
        ent = source.entities(entity_class)
        cols = ent.columns
        if cols:
            return list(cols)
    except (KeyError, AttributeError):
        # AttributeError covers stub InputSource implementations in
        # unit-tests that only override ``parameter_explicit`` and don't
        # implement ``entities`` (e.g. the ``_ZeroStartupSource`` stub
        # in ``test_a04_a05_online_ramp.py``).
        pass
    return ["name"]
