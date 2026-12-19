"""Process-arc-union + period-param leaf writers.

Cheap, leaf-like writers whose inputs are already-native L0-L9
``solve_data/*.csv`` outputs (or plain ``input/*.csv``) and whose
semantics are pure projection / join / filter with no ``PdtLookup``-class
machinery behind them.

Ported writers (legacy LOC budget ~535):

From ``process_arc_unions.py``:

* ``write_process_source_sink_param_t``                              (~38 LOC)
* ``write_node_time_param_in_use``                                   (~44 LOC)
* ``write_process_source_delayed_partition``                         (~18 LOC)
* ``write_process_source_sink_profile_method_connection``            (~35 LOC)
* ``write_process_method_sources_sinks``                             (~56 LOC)
* ``write_process_source_sink_ramp_method``                          (~32 LOC)
* ``write_process_source_sink_coeff_zero``                           (~24 LOC)
* ``write_process_source_sink_delayed_partition``                    (~18 LOC)

From ``entity_period_calc_params.py``:

* ``write_pProcess_source_sink``                                     (~56 LOC)

The four ``write_pdtProcess`` / ``write_pdtNode`` / ``write_pdtProcess_source``
/ ``write_pdtProcess_sink`` writers from ``entity_period_calc_params``
were *also* on the candidate list but lean on the ~200 LOC ``PdtLookup``
class hierarchy from ``preprocessing/pd_lookups.py``.  Porting them
sensibly requires lifting that whole machinery — deferred to the next
dispatch.

Each ``write_*`` is a thin wrapper around a ``derive_*`` (or, where the
legacy emits multiple CSVs from one shared computation, around a small
``_compute_*`` helper).  The ``derive_*`` returns a fresh
``pl.DataFrame`` in the same in-memory contract as
:mod:`._leaf_sets` / :mod:`._mid_sets` /
:mod:`._calc_params`.

Style mirrors :mod:`._calc_params` — eager polars reads of tiny
CSVs with positional column renames, expression chains where natural,
small python loops where the iteration order is precision-load-bearing
(matches the legacy ``dict.fromkeys`` ordered-dedup pattern).

Precision-parity pattern
------------------------

``write_pProcess_source_sink`` writes a value column.  Legacy formats
it via ``f"{repr(v)}"`` with ``v`` already a python float — we mirror
exactly by pre-stringifying with ``repr(float(v))``.  See
:mod:`._calc_params` module docstring for the precision-parity
rationale (round-trip-exactness of ``repr(float)`` and divergence
from polars' default float formatting).

Modules:

* ``_common`` — the CSV readers and frame builders the writers share.
* ``_arcs`` — the process-arc sets and parameters (delayed partitions, profile-method connection, zero-coefficient
  and ramp-limit arcs, small set derivations, ``p_process_delay_weight``, ``peedt``, ``p_flow_max``,
  ``p_storage_state_reference_price``).
* ``_param_in_use`` — the param-in-use sets and their parameter taxonomies.
* ``_node_group_dispatch`` — the ``nodeGroupDispatch`` sets.
"""
from __future__ import annotations

from flextool.engine.preprocess.emit._arc_unions._arcs import (
    derive_p_flow_max,
    derive_p_process_delay_weight,
    derive_p_storage_state_reference_price,
    derive_peedt,
    derive_process_source_delayed_partition,
    derive_process_source_sink_coeff_zero,
    derive_process_source_sink_delayed_partition,
    derive_process_source_sink_profile_method,
    derive_process_source_sink_profile_method_connection,
    emit_p_flow_max,
    emit_p_process_delay_weight,
    emit_p_storage_state_reference_price,
    emit_peedt,
    emit_process_source_delayed_partition,
    emit_process_source_sink_coeff_zero,
    emit_process_source_sink_delayed_partition,
    emit_process_source_sink_profile_method_connection,
    emit_process_source_sink_ramp_family,
    emit_small_set_derivations,
)
from flextool.engine.preprocess.emit._arc_unions._node_group_dispatch import (
    derive_node_group_dispatch_process_fully_inside,
    emit_node_group_dispatch_process_fully_inside,
    emit_node_group_dispatch_sets,
)
from flextool.engine.preprocess.emit._arc_unions._param_in_use import (
    derive_node_time_param_in_use,
    emit_node_time_param_in_use,
    emit_param_in_use_sets,
)

__all__ = [
    "derive_node_group_dispatch_process_fully_inside",
    "derive_node_time_param_in_use",
    "derive_p_flow_max",
    "derive_p_process_delay_weight",
    "derive_p_storage_state_reference_price",
    "derive_peedt",
    "derive_process_source_delayed_partition",
    "derive_process_source_sink_coeff_zero",
    "derive_process_source_sink_delayed_partition",
    "derive_process_source_sink_profile_method",
    "derive_process_source_sink_profile_method_connection",
    "emit_node_group_dispatch_process_fully_inside",
    "emit_node_group_dispatch_sets",
    "emit_node_time_param_in_use",
    "emit_p_flow_max",
    "emit_p_process_delay_weight",
    "emit_p_storage_state_reference_price",
    "emit_param_in_use_sets",
    "emit_peedt",
    "emit_process_source_delayed_partition",
    "emit_process_source_sink_coeff_zero",
    "emit_process_source_sink_delayed_partition",
    "emit_process_source_sink_profile_method_connection",
    "emit_process_source_sink_ramp_family",
    "emit_small_set_derivations",
]
