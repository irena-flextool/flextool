"""Γ.2 Projection Param helpers.

Each function in this module takes an :class:`InputSource` and returns
the corresponding polar_high frame (or ``None`` if the projection is empty
on the supplied scenario).  A Projection is defined (per the
``audit/db_direct_param_map.md`` spec §1) as a set-algebra layer over
``source.entities(...)`` and ``source.parameter(...)`` results — a
filter, a distinct projection, or a structural join.  No per-row
algorithms, no per-period state cascades.

Lazy-evaluation pattern
-----------------------
``InputSource.parameter()`` and ``.entities()`` already collect at the
source boundary.  Helpers compose those results via :class:`pl.LazyFrame`
chains and ``.collect()`` once at the boundary — so polars can fuse
projections / filter pushdowns across joins.

The helpers are intentionally tiny (5–25 LOC each).  Common patterns:

1. **Filter on a method discriminator.**  Pull the entity-level method
   parameter, filter to a specific value, project the entity column.
   Example: ``process_online_linear`` is the units and connections with
   ``startup_method = linear``.

2. **Distinct projection.**  Pull a Map / 1d_map parameter, take
   ``.unique()`` over the entity dimension(s).  Example:
   ``commodity__tier_ann`` is the distinct ``(commodity, tier)`` pairs
   where the commodity carries an annual ladder.

3. **Structural join.**  Inner-join two membership sets.  Example:
   ``flow_from_commodity_eff`` is ``pss_eff ⋈ commodity__node`` on
   ``source = node``.

4. **Union.**  Concatenate two membership sets with column alignment.
   Example: ``group_entity`` unions ``group__node``, ``group__unit``,
   ``group__connection`` into one ``(group, entity)`` frame.

``flow_to_n`` / ``flow_from_n`` are Derived (``params._block``): every arc
enters the balance of both its nodes.

Modules
-------
* ``_common``: shared helpers (the entity-union cast, the tolerant ``source`` reads).
* ``_topology``: node types, the process arc table and its partitions, the single-input curve remap, indirect and
  delayed processes.
* ``_process``: ramp limits and ramp cost, profile links, online and min-load units.
* ``_storage``: storage nodes, the built-in storage classes, binding and start / end methods.
* ``_groups``: CO2 period-cap groups, constraint sense partitions, group slack sets, reserves, investment filters.
* ``_commodity``: commodity flows of the process arcs, commodity price ladders.
* ``_apply``: the catalogue ``SIMPLE_PROJECTIONS`` and :func:`apply_projection_params`.

This package re-exports the names read from outside it.  A test that patches a reader patches the module whose code
reads it: ``apply_projection_params`` on this package (``flex_data._db_overrides`` reads it from here).
"""
from __future__ import annotations

from flextool.engine.preprocess.params._projection._common import (
    _try_entities,
    _try_param,
)
from flextool.engine.preprocess.params._projection._topology import (
    nodeBalance,
    nodeBalancePeriod,
    process_source_sink_canonical,
    process_source_sink_collapsed,
    process_source_sink_eff,
    process_source_sink_noEff,
    remap_capacity_coef,
    single_input_curve_arc_remap,
)
from flextool.engine.preprocess.params._projection._process import (
    p_ramp_cost_arc_from_source,
    profile_arcs,
    profile_nodes,
)
from flextool.engine.preprocess.params._projection._storage import (
    nodeState,
)
from flextool.engine.preprocess.params._projection._groups import (
    _CUMULATIVE_METHODS,
    group_entity,
    group_node,
    groupCapacityMargin,
    groupCapacityMarginAbsolute,
    groupCapacityMarginRelative,
    groupInertia,
    groupNonSync,
    process_unit,
    reserve_upDown_group_method,
)
from flextool.engine.preprocess.params._projection._apply import (
    apply_projection_params,
)

__all__ = [
    "apply_projection_params",
    "_CUMULATIVE_METHODS",
    "group_entity",
    "group_node",
    "groupCapacityMargin",
    "groupCapacityMarginAbsolute",
    "groupCapacityMarginRelative",
    "groupInertia",
    "groupNonSync",
    "nodeBalance",
    "nodeBalancePeriod",
    "nodeState",
    "p_ramp_cost_arc_from_source",
    "process_source_sink_canonical",
    "process_source_sink_collapsed",
    "process_source_sink_eff",
    "process_source_sink_noEff",
    "process_unit",
    "profile_arcs",
    "profile_nodes",
    "remap_capacity_coef",
    "reserve_upDown_group_method",
    "single_input_curve_arc_remap",
    "_try_entities",
    "_try_param",
]
