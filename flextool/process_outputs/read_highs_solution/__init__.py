"""
Direct HiGHS solution → parquet extractor.

Pipeline: HiGHS (in-memory) → VARIABLE_SPECS harvest →
``output_parquet/*.parquet`` → downstream pandas.

Design
------
HiGHS exposes the MPS column names through
``highspy.Highs.allVariableNames()`` and the solution through
``Highs.getSolution().col_value``.  The two arrays are index-aligned.

MPS variable names look like::

    <var_name>[<idx1>,<idx2>,...,<period>,<time>]   # time-indexed vars
    <var_name>[<idx1>,...,<period>]                 # period-only vars (e.g. v_invest)

Splitting on '[', ',' and ']' recovers the indices.  This assumes entity
names never contain commas or brackets — a requirement for unambiguous
MPS emission.

We retain only the ``dt_realize_dispatch`` timesteps — rolling-window
solves compute a longer horizon but only realize the first chunk.  The
filter runs inside the single pass over HiGHS names (O(1) set lookup)
so non-realized rows are never materialised.

Storage layout: wide.  Row MultiIndex = ``(solve, period, time)`` (or
``(solve, period)`` for non-time vars), column (Multi)Index = the
remaining variable indices.  Matches the shape of
``read_variables.read_variables`` outputs exactly, so downstream
``calc_*.py`` code is unchanged.  Persisted via
``flextool.lean_parquet.write_lean_parquet`` — compact level-name
metadata in the parquet footer.

Public API
----------
* :data:`VARIABLE_SPECS` — list of :class:`VariableSpec` describing every
  variable that has parquet coverage.  Add a new line here to add a new
  variable.
* :func:`extract_variable` — single variable → wide DataFrame.
* :func:`write_variable_parquet` — single variable → parquet file.
* :func:`write_all_variables` — iterate :data:`VARIABLE_SPECS` and write
  one parquet per variable for a given solve.
* Loading: use :func:`flextool.lean_parquet.read_lean_parquet` directly.

Usage from solver_runner (after a successful ``h.run()``)::

    from flextool.process_outputs.read_highs_solution import write_all_variables
    write_all_variables(
        h, solve_name=current_solve,
        output_dir=wf / "output_raw",
        realized_dispatch_csv=wf / "solve_data/realized_dispatch.csv",
    )

Modules
-------
* ``_specs``: :class:`VariableSpec`, :data:`VARIABLE_SPECS` and the objective-scale helpers.
* ``_index``: the provider lookup, the realized ``(period, time)`` / period loaders, the canonical period and step
  orders, the roll-level solve name.
* ``_extract``: :func:`extract_variable`, :func:`write_variable_parquet`, the row-scaler un-scaling.
* ``_writers``: the custom writers (objective, invest duals by class, node and reserve prices, self-discharge,
  representative-period level, storage plan, fan, divest-built, extend).
* ``_write_all``: :func:`write_all_variables`.

This package re-exports the public names and the private ones read from outside it.  The modules log through
``_extract._logger``, a child of the ``flextool.process_outputs.read_highs_solution`` logger, so the CLI's quieting of
that logger covers it.
"""
from __future__ import annotations

from flextool.process_outputs.read_highs_solution._specs import (
    VARIABLE_SPECS as VARIABLE_SPECS,
    VariableSpec as VariableSpec,
    _resolve_inv_scale_the_objective as _resolve_inv_scale_the_objective,
)
from flextool.process_outputs.read_highs_solution._index import (
    _actual_solve_name as _actual_solve_name,
    _load_canonical_d_order as _load_canonical_d_order,
    _load_canonical_dt_order as _load_canonical_dt_order,
    _load_realized_invest_periods_list as _load_realized_invest_periods_list,
    _load_realized_list as _load_realized_list,
    _load_realized_periods as _load_realized_periods,
    _name_regex as _name_regex,
)
from flextool.process_outputs.read_highs_solution._extract import (
    empty_variable_frame as empty_variable_frame,
    extract_variable as extract_variable,
    handle_col_dual as handle_col_dual,
    write_variable_parquet as write_variable_parquet,
)
from flextool.process_outputs.read_highs_solution._writers import (
    DIVEST_BUILT_OUTPUTS as DIVEST_BUILT_OUTPUTS,
    EXTEND_OUTPUTS as EXTEND_OUTPUTS,
    _divide_by_row_scaler as _divide_by_row_scaler,
    _solution_frame as _solution_frame,
    write_v_divest_built as write_v_divest_built,
    write_v_dual_invest_by_class as write_v_dual_invest_by_class,
    write_v_dual_node_balance as write_v_dual_node_balance,
    write_v_dual_reserve_balance as write_v_dual_reserve_balance,
    write_v_extend as write_v_extend,
    write_v_invest_fan as write_v_invest_fan,
    write_v_obj as write_v_obj,
    write_v_self_discharge as write_v_self_discharge,
    write_v_state_rp_level as write_v_state_rp_level,
    write_v_storage_plan as write_v_storage_plan,
)
from flextool.process_outputs.read_highs_solution._write_all import (
    write_all_variables as write_all_variables,
)


