"""First wave of Direct Param helpers (Γ.1).

Each function in this module takes an :class:`InputSource` and returns
a single :class:`polar_high.Param` (or, for entity-only sets, a
:class:`polars.DataFrame`) — the trivial Direct port of one Param's
loader logic.  The body of each helper is at most:

* ``source.parameter(class, name)`` → polars frame,
* a column rename / dtype cast,
* return.

Lazy-evaluation pattern
-----------------------
``InputSource.parameter()`` already collects internally (the source
plugin is the boundary).  Helpers that compose multiple
``source.parameter()`` calls use ``.lazy()`` to chain operations
before a single ``.collect()`` at the end.  Single-call helpers stay
eager (no compositional benefit from going lazy).

The full sweep into the flex_data loaders is Γ.2/Γ.3; Γ.1 wires only the chosen
representative subset.  Each helper is here so a future helper-by-
helper migration replaces the corresponding CSV branch in the flex_data loaders
with a one-line call to the function below.

Modules
-------
* ``_common``: shared helpers (period gate, method / group name sets, entity and group scalars, period filters).
* ``_constraints``: user constraints (constant, no-limit rows, fees, period total, sense, coefficients).
* ``_entities``: method discriminators, existing, membership sets, conversion coefficients, storage nodes.
* ``_groups``: capacity margin, inertia, non-synchronous limits; flow-group flow limits and their fees.
* ``_invest``: investment and retirement limits of entities and groups, and their period-coverage check.
* ``_process``: per-(process, side) scalars, startup, availability, variable costs.
* ``_reserves``: reserve parameters.
* ``_commodity_co2``: commodity price, ladders and unit size; CO2 content, price and cap.
* ``_apply``: the passes :func:`apply_direct_params_a` / ``_b`` / :func:`apply_direct_params`.

This package re-exports the names read from outside it.  A test that patches a reader patches the module whose code
reads it: ``apply_direct_params_a`` / ``_b`` on this package (``flex_data._db_overrides`` reads them from here).
"""
from __future__ import annotations

from flextool.engine.preprocess.params._direct._common import _names_with_method
from flextool.engine.preprocess.params._direct._constraints import (
    _node_constraint_coef,
    constraint_sense_from_source,
)
from flextool.engine.preprocess.params._direct._entities import (
    p_connection_susceptance_from_source,
    p_state_self_discharge_from_source,
    p_state_start_from_source,
)
from flextool.engine.preprocess.params._direct._groups import (
    check_group_limit_time_coverage,
    pdt_min_instant_flow_from_source,
    reduced_system_parts,
)
from flextool.engine.preprocess.params._direct._invest import (
    _e_period_param_union,
    require_invest_period_coverage,
)
from flextool.engine.preprocess.params._direct._process import (
    apply_varcost_params,
    p_pdt_varCost_process_from_source,
    p_pdt_varCost_sink_from_source,
    p_pdt_varCost_source_from_source,
    p_startup_cost_from_source,
    p_startup_energy_from_source,
)
from flextool.engine.preprocess.params._direct._reserves import (
    PENALTY_RESERVE_DEFAULT,
    p_reserve_upDown_group_reserve_duration_from_source,
    pdtReserve_upDown_group_reservation_from_source,
)
from flextool.engine.preprocess.params._direct._commodity_co2 import (
    p_co2_content_from_source,
    p_commodity_unitsize_from_source,
)
from flextool.engine.preprocess.params._direct._apply import (
    apply_direct_params,
    apply_direct_params_a,
    apply_direct_params_b,
)

__all__ = [
    "PENALTY_RESERVE_DEFAULT",
    "_e_period_param_union",
    "_names_with_method",
    "_node_constraint_coef",
    "apply_direct_params",
    "apply_direct_params_a",
    "apply_direct_params_b",
    "apply_varcost_params",
    "check_group_limit_time_coverage",
    "constraint_sense_from_source",
    "p_co2_content_from_source",
    "p_commodity_unitsize_from_source",
    "p_connection_susceptance_from_source",
    "p_pdt_varCost_process_from_source",
    "p_pdt_varCost_sink_from_source",
    "p_pdt_varCost_source_from_source",
    "p_reserve_upDown_group_reserve_duration_from_source",
    "p_startup_cost_from_source",
    "p_startup_energy_from_source",
    "p_state_self_discharge_from_source",
    "p_state_start_from_source",
    "pdtReserve_upDown_group_reservation_from_source",
    "pdt_min_instant_flow_from_source",
    "reduced_system_parts",
    "require_invest_period_coverage",
]
