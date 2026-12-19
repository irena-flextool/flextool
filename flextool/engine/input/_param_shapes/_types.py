"""The shape vocabulary: :class:`AxisName`, :class:`LeafKind`, :class:`Shape`, the :class:`ParamAxes` view of
each shape and the resolver's output :class:`ResolvedShape`.

Part of :mod:`flextool.engine.input._param_shapes` (see the package docstring)."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import polars as pl


# ---------------------------------------------------------------------------
# Shape enum + per-parameter allow-list
# ---------------------------------------------------------------------------


class AxisName(Enum):
    """Canonical axis identifiers for parameter-shape declarations.

    Sourced from ``flextool/schemas/flextool_axis_contract.json`` axes —
    each member's value is the axis's `name` in that contract.  Phase A
    introduces only the axes that participate in declared parameter
    shapes today (period ``d``, time ``t``, tier ``i``).  Adding
    ``block`` / ``branch`` / etc. is a follow-up when the registry
    grows entries that use them.

    Note: the model-internal ``ROLL`` axis is intentionally NOT included
    — rolling boundaries are an engine concern, never authored as a
    parameter index in input/output data.
    """

    D = "d"     # period
    T = "t"     # time
    I = "i"     # tier (price-ladder)  # noqa: E741 — axis name from contract
    # Load share of a part-load curve (``unit.piecewise_linear_efficiency``).  A shape-level label only: the
    # authored load level is a float, read into the non-dim ``Float64`` column ``load`` (no enum is built for
    # it; ``flextool_axis_contract.json`` lists ``load`` / ``eff`` as non-dim columns).
    L = "load"


class LeafKind(Enum):
    """Leaf value kind for parameter shape declarations.

    Phase A introduces three kinds:

    * ``NUMERIC`` — the historical default; a scalar Float (or Int that
      casts cleanly).  Every pre-existing :class:`Shape` member declares
      this leaf kind.
    * ``STR_FROM_LIST`` — a scalar string constrained by a
      ``parameter_value_list`` (e.g. ``invest_methods``).  The reader
      writes whichever token the DB carries; the registry just records
      that this is a constrained-string leaf.
    * ``FACET_PRICE_QUANTITY`` — a depth-1 ``Map(facet -> value)`` whose
      facet keys are exactly ``{"price", "quantity"}``.  Used by the
      commodity price-ladder shapes — Spine encodes the per-tier
      ``{price, quantity}`` record as a third Map level.

    Phase A consumers only need the leaf kind for documentation and
    Phase B reader-routing.  ``resolve_param_shape`` accepts the new
    leaf-kind shapes structurally; the reader/writer wiring is Phase B.
    """

    NUMERIC = "numeric"
    STR_FROM_LIST = "str_from_list"
    FACET_PRICE_QUANTITY = "facet[price,quantity]"


# Frozen facet sets — kept here so ``ParamAxes`` and any Phase B reader
# can share a single source of truth without re-importing across modules.
_FACET_PRICE_QUANTITY: frozenset[str] = frozenset(("price", "quantity"))


class Shape(Enum):
    """Recognised parameter shapes.

    The string values mirror the user's notation in the dispatch /
    open-issues doc (e.g. ``"1d_map[period]"``).  Each member maps to a
    ``ParamAxes(map_levels, leaf)`` view via :data:`_SHAPE_AXES` for
    callers that prefer the (axes, leaf) decomposition over the enum tag.

    The original (period, time)-broadcast family — ``SCALAR``,
    ``MAP_PERIOD``, ``MAP_TIME``, ``MAP_PERIOD_TIME``, ``MAP_TIME_PERIOD``
    — covers every entry routed through ``broadcast_to_period[_time]``
    today.  Phase A adds three new members:

    * ``SCALAR_STR`` — terminal scalar string (no map levels), value
      constrained by a ``parameter_value_list``.  Used by the
      ``{node, unit, connection}.invest_method`` family.
    * ``MAP_TIER_FACET`` — depth-2 Map ``Map(tier -> {price, quantity})``
      via :data:`LeafKind.FACET_PRICE_QUANTITY`.  Used by
      ``commodity.price_ladder_cumulative`` and the depth-2 variant of
      ``commodity.price_ladder_annual``.
    * ``MAP_PERIOD_TIER_FACET`` — depth-3 Map
      ``Map(period -> Map(tier -> {price, quantity}))``.  Used by the
      depth-3 variant of ``commodity.price_ladder_annual``.

    The Phase A choice was (a) — extend this enum in-place — because the
    existing ``Shape`` use sites (3 test files + ``params._direct``
    imports only the resolver / broadcasters, not the enum members
    directly) confine the blast radius to this module.  A natural
    follow-up (option b in the Phase A design doc) is to make ``Shape``
    a derived view over ``ParamAxes(map_levels, leaf)`` and let
    registry entries quote axis tuples directly — useful when the
    contract grows axes like ``block`` / ``branch``.  For now the
    enum-extension keeps the diff minimal.
    """

    SCALAR = "scalar"
    SCALAR_STR = "scalar[str_from_list]"
    MAP_PERIOD = "1d_map[period]"
    MAP_TIME = "1d_map[time]"
    MAP_PERIOD_TIME = "2d_map[period,time]"
    MAP_TIME_PERIOD = "2d_map[time,period]"
    MAP_TIER_FACET = "2d_map[tier,facet{price,quantity}]"
    MAP_PERIOD_TIER_FACET = "3d_map[period,tier,facet{price,quantity}]"
    MAP_LOAD = "1d_map[load]"
    MAP_PERIOD_LOAD = "2d_map[period,load]"


@dataclass(frozen=True)
class ParamAxes:
    """Decomposed (axes, leaf) view of a :class:`Shape`.

    ``map_levels`` are the outer Map index axes from outer to inner; for
    a ``FACET_PRICE_QUANTITY`` leaf the trailing facet level is NOT
    included in ``map_levels`` — it's carried in ``leaf`` instead, so
    the axis tuple stays a pure list of named axes from
    :class:`AxisName`.

    Example: ``Shape.MAP_PERIOD_TIER_FACET`` decomposes to
    ``ParamAxes(map_levels=(AxisName.D, AxisName.I),
                leaf=LeafKind.FACET_PRICE_QUANTITY)``.

    Phase A does not consume ``ParamAxes`` from the resolver — it's a
    pure documentation/derived view, accessible via
    :func:`shape_to_axes`.  Phase B will use it to route the new
    parameter families through reader-side shape probing.
    """

    map_levels: tuple[AxisName, ...]
    leaf: LeafKind


# ---------------------------------------------------------------------------
# ParamAxes — derived (map_levels, leaf) view per :class:`Shape`
# ---------------------------------------------------------------------------


# Per-shape ``ParamAxes`` view.  Phase A consumers can read this to
# decompose a :class:`Shape` into its outer-axis tuple + leaf kind
# without inspecting the enum tag string.  Kept in sync with the
# :class:`Shape` enum — every member must have an entry here.
_SHAPE_AXES: "dict[Shape, ParamAxes]" = {
    Shape.SCALAR:               ParamAxes((), LeafKind.NUMERIC),
    Shape.SCALAR_STR:           ParamAxes((), LeafKind.STR_FROM_LIST),
    Shape.MAP_PERIOD:           ParamAxes((AxisName.D,), LeafKind.NUMERIC),
    Shape.MAP_TIME:             ParamAxes((AxisName.T,), LeafKind.NUMERIC),
    Shape.MAP_PERIOD_TIME:      ParamAxes((AxisName.D, AxisName.T),
                                          LeafKind.NUMERIC),
    Shape.MAP_TIME_PERIOD:      ParamAxes((AxisName.T, AxisName.D),
                                          LeafKind.NUMERIC),
    Shape.MAP_TIER_FACET:       ParamAxes((AxisName.I,),
                                          LeafKind.FACET_PRICE_QUANTITY),
    Shape.MAP_PERIOD_TIER_FACET: ParamAxes(
        (AxisName.D, AxisName.I), LeafKind.FACET_PRICE_QUANTITY),
    Shape.MAP_LOAD:             ParamAxes((AxisName.L,), LeafKind.NUMERIC),
    Shape.MAP_PERIOD_LOAD:      ParamAxes((AxisName.D, AxisName.L),
                                          LeafKind.NUMERIC),
}


def shape_to_axes(shape: Shape) -> ParamAxes:
    """Return the :class:`ParamAxes` view of *shape*.

    Stable read-only accessor — consumers should prefer this over
    indexing :data:`_SHAPE_AXES` directly so the module stays free to
    refactor the storage representation later (e.g. derive Shape from
    ParamAxes if option (b) in the Phase A design is adopted).
    """
    return _SHAPE_AXES[shape]


def facet_keys(leaf: LeafKind) -> "frozenset[str]":
    """Return the facet-key set for a facet-dict :class:`LeafKind`.

    Raises :class:`KeyError` when *leaf* isn't a facet leaf.  Phase B
    readers use this when projecting facet-keyed leaves into columnar
    form (one column per facet) — exposing the contract here keeps the
    facet vocabulary in a single place.
    """
    if leaf is LeafKind.FACET_PRICE_QUANTITY:
        return _FACET_PRICE_QUANTITY
    raise KeyError(
        f"facet_keys: LeafKind {leaf!r} is not a facet leaf"
    )


# ---------------------------------------------------------------------------
# ResolvedShape — the resolver's output
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedShape:
    """Outcome of :func:`resolve_param_shape`.

    Carries everything a broadcast helper needs:

    * :attr:`shape` — the canonical :class:`Shape`.
    * :attr:`frame` — the parameter frame from
      :meth:`InputSource.parameter_explicit` (or :meth:`parameter`),
      or ``None`` when the parameter has no explicit rows.
    * :attr:`entity_dim_columns` — the entity's dim columns (for 0-dim
      classes this is ``["name"]``).
    * :attr:`period_index_column` — the column holding the period index
      (or ``None`` for scalar / time-only shapes).  Always ``"period"``
      when present (the SpineDbReader normalises ``index_name`` to the
      Map's authored name; the registry validates it's authored as
      "period").
    * :attr:`time_index_column` — the column holding the time index
      (or ``None`` for scalar / period-only shapes).  Always ``"t"``
      when present (per ``SpineDbReader._discover_index_cols`` which
      maps "time" → "t").
    * :attr:`stochastic_entities` — the entities (class-dim value tuples)
      authoring a stochastic-time map; :attr:`frame` and :attr:`shape`
      describe the other entities only.  Their values come from the
      solve's emit (:func:`broadcast_to_period_time`).
    * :attr:`stochastic_key` — the ``(entity_class, parameter_name)`` of
      those entities (a :data:`STOCHASTIC_TIME_PARAMS` key), or ``None``.
    * :attr:`key` — the ``(entity_class, parameter_name)`` it was resolved
      for (set by :func:`resolve_param_shape`); the solve-step aggregation
      of a solve with ``new_stepduration`` reads its kind by it.
    """

    shape: Shape
    frame: "pl.DataFrame | None"
    entity_dim_columns: tuple[str, ...]
    period_index_column: "str | None"
    time_index_column: "str | None"
    stochastic_entities: "frozenset[tuple[str, ...]]" = frozenset()
    stochastic_key: "tuple[str, str] | None" = None
    key: "tuple[str, str] | None" = None
