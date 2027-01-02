"""SpineDB → Provider pipeline validators.

Each validator consumes the run's :class:`~flextool.input_data.InputData`, as the loader made it for the names and
values that the user gave and after ``with_storages`` for what the engine makes of the storages; none reads the
database.  A check that needs what the derivations made reads the Provider too.  It either:

* raises :class:`FlexToolConfigError` for hard misconfigurations that
  would silently corrupt the solve (e.g. zero ``step_duration``), or
* logs a warning for soft inconsistencies (e.g. ``output_*: yes`` set
  on a group with no members of the required class).

The validators live as their own package because:

1. They are pure code paths with no derivation outputs — they don't
   ``provider.put`` anything.
2. They are called from :func:`flextool.input_derivation.run` early
   enough that a hard failure surfaces before the cascade builds any
   frames against malformed input.
3. They are unrelated to the EAV → tabular materialiser specs in
   :mod:`flextool.input_derivation._specs`.

Modules, by topic:

- ``_common``: the value readers the checks share: texts, methods or their defaults, the first bad number of a value.
- ``_value_types``: values of a type the parameter does not take (the schema's type list).
- ``_time_facts``: the periods and time steps of the scenario and of the whole database
  (:class:`TimeFacts`), the solves that run, the period-axis parameters.
- ``_time``: timelines without durations, ``inflow`` keyed by period, time-series keys off every timeline.
- ``_period_keys``: map keys of period-axis parameters that are not periods, profile period maps, per-period price
  ladders without a period of the solves that run.
- ``_network``: groups, nodes and connections (capacity margin, group limits and memberships, node connections,
  connection node pairs, units of measure, unit and connection delay, connection start-up, reserves, ladder methods).
- ``_processes``: unit inputs (min-load and piecewise efficiency, whole units, start-up inputs, input shares,
  output minimum coefficients, zero conversion coefficients).
- ``_names``: entity and solve names the model cannot carry (``,``, quotes; file-name rules for solves; a unit and a
  connection of one name).
- ``_constraint_keys``: keys of the user-constraint coefficients that name no constraint.
- ``_limits``: limits that a method or switch needs and the scenario does not give, and the group limits with their
  switches (:data:`GROUP_LIMITS`).
- ``_whole_units``: capacity decided in whole units (``capacity_integrality_method``): the unit size and the limits.
- ``_sanity``: inactive storages with values, profile links, the basic value checks and profiles entered as percent.

The validators keep no module state.  ``input_derivation.run`` calls them in its own order, in stages whose errors
come in one message (``_raise_together``).
"""

from __future__ import annotations

from flextool.input_derivation._validators._time_facts import TimeFacts
from flextool.input_derivation._validators._time import (
    validate_node_inflow_not_period,
    validate_time_series_keys,
    validate_timeline_timestep_duration,
)
from flextool.input_derivation._validators._names import validate_names
from flextool.input_derivation._validators._constraint_keys import validate_constraint_keys
from flextool.input_derivation._validators._value_types import validate_value_types
from flextool.input_derivation._validators._period_keys import (
    validate_period_keys,
)
from flextool.input_derivation._validators._network import (
    node_units_of_measure as node_units_of_measure,
    validate_capacity_margin_groups,
    validate_connection_delay,
    validate_unit_delay,
    validate_connection_node_memberships,
    validate_connection_nodes,
    validate_connection_startup as validate_connection_startup,
    validate_group_increase_reserve_ratio as validate_group_increase_reserve_ratio,
    validate_group_limit_flags,
    validate_group_output_memberships,
    validate_ladder_methods,
    validate_large_failure_methods,
    validate_non_sync_one_variable_connections,
    validate_units_of_measure,
    warn_node_connections,
)
from flextool.input_derivation._validators._processes import (
    startup_only_arcs as startup_only_arcs,
    validate_min_load_efficiency_inputs,
    validate_min_share_of_min_load,
    validate_piecewise_linear_inputs,
    validate_startup_inputs as validate_startup_inputs,
    validate_unit_input_shares,
    validate_zero_conversion_coeff,
    warn_existing_not_whole_units as warn_existing_not_whole_units,
)
from flextool.input_derivation._validators._whole_units import WHOLE_UNIT_CLASSES as WHOLE_UNIT_CLASSES
from flextool.input_derivation._validators._whole_units import validate_whole_units, whole_unit_entities
from flextool.input_derivation._validators._sanity import (
    validate_basic_sanity,
    validate_profile_links,
    warn_inactive_storages as warn_inactive_storages,
    warn_profiles_as_percent,
)

__all__ = [
    "validate_timeline_timestep_duration",
    "validate_capacity_margin_groups",
    "validate_group_limit_flags",
    "validate_non_sync_one_variable_connections",
    "validate_min_load_efficiency_inputs",
    "validate_piecewise_linear_inputs",
    "validate_ladder_methods",
    "validate_large_failure_methods",
    "validate_group_output_memberships",
    "validate_connection_node_memberships",
    "validate_connection_nodes",
    "validate_constraint_keys",
    "warn_node_connections",
    "validate_units_of_measure",
    "validate_connection_delay",
    "validate_unit_delay",
    "validate_unit_input_shares",
    "validate_min_share_of_min_load",
    "validate_node_inflow_not_period",
    "validate_time_series_keys",
    "validate_period_keys",
    "validate_names",
    "validate_value_types",
    "TimeFacts",
    "validate_profile_links",
    "validate_whole_units",
    "whole_unit_entities",
    "validate_zero_conversion_coeff",
    "validate_basic_sanity",
    "warn_profiles_as_percent",
]
