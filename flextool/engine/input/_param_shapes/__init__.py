"""Centralized parameter-shape resolver.

The design rule:

    There is no guarantee that e.g. 2d_map is (period, time). There is
    multi-level reliance on different factors. The source of truth
    should be three things:
    1. read from database the dimensionality of the parameter.
    2. list of parameter specific allowed dimensionalities e.g.
       p_efficiency[period,time].
    3. If parameter has multiple choices for e.g. 1d-map like
       p_efficiency[period], p_efficiency[time], then you need to read
       the dimension index label from the database. If it says period,
       it is period; if it says time, it is time. If does not match,
       error to the user.

This module implements those three things:

* :data:`PARAM_ALLOWED_SHAPES` — per-(entity_class, parameter_name)
  registry of valid shapes.  Each entry lists the shapes preprocessing
  accepts (mirrors the ``write_pdtX`` / ``write_pdX`` cascade domains;
  see docstring on each entry).
* :func:`resolve_param_shape` — DB-driven shape detection: reads the
  parameter's actual nesting depth and per-level index_name labels
  from the DB via :meth:`InputSource.parameter_shape_info`, validates
  against the allow-list, raises :class:`FlexToolConfigError` on
  mismatch.
* :func:`broadcast_to_period_time` — produces ``[entity, d, t, value]``
  by broadcasting the parameter frame over the active solve's
  ``(d, t)`` axis according to the resolved shape.
* :func:`broadcast_to_period` — produces ``[entity, d, value]`` for
  parameters whose allowed shapes are scalar / 1d_map[period] only
  (e.g. ``co2_max_annual``).

Why a centralized resolver and not per-helper column checks?
Inferring the shape from the column names of the source frame is
flawed when:

* A 2d_map column ordering depends on which dim was outermost in the
  Map — *e.g.* ``2d_map[time, period]`` writes a column ``[t, period]``
  but the helper expected ``[period, t]``.  Column-shape detection
  silently produced the wrong broadcast.
* The DB carries an unexpected (non-period, non-time) index_name —
  e.g. ``branch`` — and the column was renamed to the canonical
  default ``period`` by :class:`SpineDbReader._discover_index_cols`.
  The helper saw a "period" column and broadcast over (d, t) when the
  authoring intent was different.

The data-driven resolver avoids both: it inspects the DB-reported
``index_name`` per level and validates against the per-parameter
allow-list.  Mismatches surface as :class:`FlexToolConfigError`.

Computational efficiency
------------------------

:func:`resolve_param_shape` is called once per (entity_class,
parameter_name) per Direct Param pass — at most ~10
calls per ``load_flextool``, all cached at the source-plugin level.
The resolver itself does no per-row work; it only inspects the
parameter's structural metadata.

Stochastic branch periods
-------------------------

A branch period (``period1_upper``, ``p2035_high``, …) is minted per solve, so no input value is
keyed by it.  Both broadcasters first copy the period-keyed rows of an anchor period to its branch
periods (from ``period__branch``, restricted to the solve's in-use periods), unless the branch period
authors a row of its own for that entity: a period map ``{anchor: v}`` then gives the branch periods
the same rows as the scalar ``v``.  The step is active only inside ``load_flextool`` (which arms the
pairs when it reads the DB); a direct call outside it returns the authored periods only.

Stochastic time
---------------

A stochastic-time value is a three-level map ``branch → analysis_time → time`` (labelled, or with Spine's
silent ``x`` labels).  For the parameters of :data:`STOCHASTIC_TIME_PARAMS` the resolver takes the entities
authoring one out of its view (the period / time classifier never sees them) and :func:`broadcast_to_period_time`
gives them the values the solve's emit folded from ``pbt_*`` onto its ``(d, t)``; every other entity is read as
before.  The emit frames are armed by ``load_flextool`` (:func:`activate_stochastic_time_source`).

Solve-step aggregation
----------------------

In a solve with ``new_stepduration`` a solve step combines several time steps of the timeline.
:func:`broadcast_to_period_time` gives the time-keyed rows one value per solve step, by the parameter's kind in
``_solve_step_aggregation.TIME_AGGREGATION`` (mean, harmonic mean, last) through
``_solve_step_aggregation.aggregate_if_active`` (keyed by :attr:`ResolvedShape.key`), before the zero filter and
the axis cast.  The base steps are armed per load by ``load_flextool``; without ``new_stepduration`` nothing runs.

Modules
-------

* ``_types`` — :class:`Shape`, :class:`AxisName`, :class:`LeafKind`, :class:`ParamAxes`, :class:`ResolvedShape`.
* ``_table`` — :data:`PARAM_ALLOWED_SHAPES` and the parameter sets kept with it (:data:`PERIOD_AXIS_PARAMS`: every
  parameter with a period axis, for the input checks).
* ``_source`` — reading a parameter frame / a view without some entities from the input source.
* ``_labels`` — raw ``index_name`` label paths: normalisation, allow-list checks and their user messages.
* ``_stochastic_time`` — stochastic-time entities and the load's folded emit frames.
* ``_resolve`` — :func:`resolve_param_shape`.
* ``_unnamed`` — the names of map levels stored without one, per value.
* ``_facets`` — price ladders and part-load curves.
* ``_broadcast`` — :func:`broadcast_to_period_time`, :func:`broadcast_to_period` and the other broadcasters.

The package re-exports every public name, and the private names that modules outside it import.
"""
from __future__ import annotations

from flextool.engine.input._param_shapes._types import (
    AxisName,
    LeafKind,
    ParamAxes,
    ResolvedShape,
    Shape,
    facet_keys,
    shape_to_axes,
)
from flextool.engine.input._param_shapes._table import (
    LADDER_PARAMS,
    PARAM_ALLOWED_SHAPES,
    PERIOD_AXIS_PARAMS,
    PERIOD_TIME_PARAMS,
    STOCHASTIC_TIME_PARAMS,
)
from flextool.engine.input._param_shapes._labels import (
    allowed_shapes_in_words,
    check_index_name_path,
    entity_label_path_error,
    has_silent_labels,
    is_ladder_path,
    parameter_index_label_paths,
    shape_rank,
)
from flextool.engine.input._param_shapes._stochastic_time import (
    activate_stochastic_time_source,
    deactivate_stochastic_time_source,
    parameter_has_values,
    stochastic_time_entities,
    stochastic_time_values,
)
from flextool.engine.input._param_shapes._resolve import resolve_param_shape
from flextool.engine.input._param_shapes._facets import (
    facet_long_frame,
    piecewise_curve_frame,
    resolve_facet_groups,
    resolve_ladder_param,
)
from flextool.engine.input._param_shapes._broadcast import (
    broadcast_to_period,
    broadcast_to_period_time,
    fill_default_over_grid,
    promote_param_to_dt,
    solve_years_represented,
)

# Private names that modules outside the package import.
from flextool.engine.input._param_shapes._types import _SHAPE_AXES as _SHAPE_AXES
from flextool.engine.input._param_shapes._table import _FACET_SHAPES as _FACET_SHAPES
from flextool.engine.input._param_shapes._source import (
    _run_memo as _run_memo,
    _run_memo_on as _run_memo_on,
    _view_without as _view_without,
)
from flextool.engine.input._param_shapes._labels import (
    _SHAPE_LABELS as _SHAPE_LABELS,
    _infer_silent_default_labels as _infer_silent_default_labels,
    _label_path_problem as _label_path_problem,
    _normalise_label as _normalise_label,
    axis_of_label as axis_of_label,
    _period_time_vocab as _period_time_vocab,
    _shape_from_indices as _shape_from_indices,
)
from flextool.engine.input._param_shapes._resolve import _recognise_facet_shape as _recognise_facet_shape
from flextool.engine.input._param_shapes._broadcast import _resolve_entity_dim_aliases as _resolve_entity_dim_aliases

__all__ = [
    "AxisName",
    "LADDER_PARAMS",
    "LeafKind",
    "PARAM_ALLOWED_SHAPES",
    "PERIOD_AXIS_PARAMS",
    "PERIOD_TIME_PARAMS",
    "ParamAxes",
    "ResolvedShape",
    "STOCHASTIC_TIME_PARAMS",
    "Shape",
    "activate_stochastic_time_source",
    "allowed_shapes_in_words",
    "broadcast_to_period",
    "broadcast_to_period_time",
    "check_index_name_path",
    "deactivate_stochastic_time_source",
    "entity_label_path_error",
    "facet_keys",
    "facet_long_frame",
    "fill_default_over_grid",
    "has_silent_labels",
    "is_ladder_path",
    "parameter_has_values",
    "parameter_index_label_paths",
    "piecewise_curve_frame",
    "promote_param_to_dt",
    "resolve_facet_groups",
    "resolve_ladder_param",
    "resolve_param_shape",
    "shape_rank",
    "shape_to_axes",
    "solve_years_represented",
    "stochastic_time_entities",
    "stochastic_time_values",
]
