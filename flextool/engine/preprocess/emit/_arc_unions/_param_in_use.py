"""The param-in-use sets: ``node__TimeParam_in_use`` and the seven sets of ``emit_param_in_use_sets``, with the
parameter taxonomies they cross.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
from flextool.engine.preprocess._provider_io import (
    _emit,
    _read_csv,
)
from flextool.engine.preprocess.emit._arc_unions._common import (
    _drop_blank_rows,
    _read_n_col_rows,
    _read_singles_list,
    _rows_to_frame_2,
    _rows_to_frame_3,
)


# ---------------------------------------------------------------------------
# Constants — mirror flextool_base.dat enums.  Pinned here as frozensets
# so the native module has no transitive import from the legacy
# preprocessing tree.  If those enums change, update both sites in
# lockstep; the parity tests will catch drift.
# ---------------------------------------------------------------------------

# NOTE on enum-iteration parity: legacy code stores these as frozensets
# and iterates them directly with ``for param in FOO``.  Python's
# string-hash randomization makes the resulting iteration order
# session-dependent, BUT within a single pytest process both the legacy
# and native writers see the SAME randomized order — and the native
# writer's job is byte-identical parity within the same process, not
# stable order across runs.  We therefore mirror the legacy storage
# (frozenset, with the exact same element tuple) to guarantee identical
# iteration order in any given session.

# flextool_base.dat:153 — PROCESS_TIME_PARAM
_PROCESS_TIME_PARAM: frozenset[str] = frozenset((
    "efficiency", "efficiency_at_min_load", "min_load",
    "other_operational_cost", "availability",
))

# flextool_base.dat:178 — NODE_TIME_PARAM
_NODE_TIME_PARAM: frozenset[str] = frozenset((
    "inflow", "penalty_down", "penalty_up", "self_discharge_loss",
    "availability", "storage_state_reference_value",
))

# flextool_base.dat:179 — NODE_TIME_PARAM_REQUIRED
_NODE_TIME_PARAM_REQUIRED: frozenset[str] = frozenset((
    "inflow", "penalty_down", "penalty_up",
))


# ---- node__TimeParam_in_use (mod L1208-1214) ------------------------------

def derive_node_time_param_in_use(
    input_dir: Path, solve_data_dir: Path,
    *,
    provider: "object | None" = None,
) -> pl.DataFrame:
    """node × nodeTimeParam filtered by per-node membership in
    nodeBalance / nodeBalancePeriod / nodeState
    or by ``(n, 'use_reference_value') in node__storage_solve_horizon_method``.
    """
    nodes = (
        _drop_blank_rows(
            _read_csv(input_dir / "node.csv", ["node"], provider=provider),
            ["node"],
        ).get_column("node").to_list()
    )
    n_balance = frozenset(
        _drop_blank_rows(
            _read_csv(solve_data_dir / "nodeBalance.csv", ["node"],
                      provider=provider),
            ["node"],
        ).get_column("node").to_list()
    )
    n_balance_period = frozenset(
        _drop_blank_rows(
            _read_csv(solve_data_dir / "nodeBalancePeriod.csv", ["node"],
                      provider=provider),
            ["node"],
        ).get_column("node").to_list()
    )
    n_state = frozenset(
        _drop_blank_rows(
            _read_csv(solve_data_dir / "nodeState.csv", ["node"],
                      provider=provider),
            ["node"],
        ).get_column("node").to_list()
    )
    storage_method = _drop_blank_rows(
        _read_csv(
            input_dir / "node__storage_solve_horizon_method.csv",
            ["node", "method"],
            provider=provider,
        ),
        ["node", "method"],
    )
    n_storage_use_ref = frozenset(
        storage_method.filter(pl.col("method") == "use_reference_value")
                      .get_column("node").to_list()
    )

    rows: list[tuple[str, str]] = []
    for n in nodes:
        is_bal = n in n_balance
        is_bal_period = n in n_balance_period
        is_state = n in n_state
        is_use_ref = n in n_storage_use_ref
        for param in _NODE_TIME_PARAM:
            if (is_bal or is_bal_period) and param in _NODE_TIME_PARAM_REQUIRED:
                rows.append((n, param))
            elif is_state and param in ("self_discharge_loss", "availability"):
                rows.append((n, param))
            elif is_use_ref and param == "storage_state_reference_value":
                rows.append((n, param))
    deduped = list(dict.fromkeys(rows))
    return pl.DataFrame(
        {"node": [r[0] for r in deduped], "param": [r[1] for r in deduped]},
        schema={"node": pl.Utf8, "param": pl.Utf8},
    )


def emit_node_time_param_in_use(input_dir: Path, solve_data_dir: Path,
                                  *, provider) -> None:
    """Emit ``node_time_param_in_use`` to the Provider."""
    _emit(provider, "solve_data/node__TimeParam_in_use.csv",
          derive_node_time_param_in_use(
              input_dir, solve_data_dir, provider=provider,
          ))


# ===========================================================================
# Phase 1 follow-up 4 — param_in_use family + dispatch-fully-inside set.
# ===========================================================================


# Per-class param taxonomies — mirror flextool_base.dat.  Pinned here to
# avoid a transitive import from the legacy preprocessing tree (matches
# the pattern used for ramp / method constants above).
#
# Update both sites in lockstep if base.dat changes; the parity tests
# catch drift.
#
# ``payback_time`` is in none of them: these sets only feed ``pdProcess`` /
# ``pdNode``, whose readers (the existing-capacity chain and the node
# inflow scaling) do not use it; the annuity reads it from the input
# database (``params/_period_values.ed_values_online``, by
# ``_lifetime_roles.source_role_sources``).

# flextool_base.dat:144-152 — processPeriodParam family.
_PROCESS_PERIOD_PARAM: frozenset[str] = frozenset((
    "fixed_cost", "other_operational_cost", "lifetime_technical", "existing",
    "discount_rate", "invest_cost", "net_salvage_value",
    "invest_max_period", "invest_min_period",
    "cumulative_max_capacity", "cumulative_min_capacity",
    "retire_forced", "retire_max_period", "retire_min_period", "startup_cost",
))
_PROCESS_PERIOD_PARAM_REQUIRED: frozenset[str] = frozenset((
    "fixed_cost", "other_operational_cost", "lifetime_technical", "existing",
))
_PROCESS_PERIOD_PARAM_INVEST: frozenset[str] = frozenset((
    "discount_rate", "invest_cost", "net_salvage_value",
    "invest_max_period", "invest_min_period",
    "cumulative_max_capacity", "cumulative_min_capacity",
    "retire_forced", "retire_max_period", "retire_min_period",
))

# flextool_base.dat:153-154 — processTimeParam family.
_PROCESS_TIME_PARAM_REQUIRED: frozenset[str] = frozenset((
    "efficiency", "other_operational_cost", "availability",
))

# flextool_base.dat:158-161 — sourceSinkTime/PeriodParam family
# (period == time taxonomy in this version of base.dat).
_SOURCE_SINK_TIME_PARAM: frozenset[str] = frozenset((
    "efficiency", "efficiency_at_min_load", "min_load", "other_operational_cost",
))
_SOURCE_SINK_TIME_PARAM_REQUIRED: frozenset[str] = frozenset((
    "efficiency", "other_operational_cost",
))

# flextool_base.dat:168-177 — nodePeriodParam family.
_NODE_PERIOD_PARAM: frozenset[str] = frozenset((
    "annual_flow", "peak_inflow", "fixed_cost", "discount_rate",
    "invest_cost", "net_salvage_value",
    "invest_max_period", "invest_min_period", "lifetime_technical",
    "cumulative_max_capacity", "cumulative_min_capacity",
    "retire_forced", "retire_max_period", "retire_min_period",
    "virtual_unitsize",
    "storage_state_reference_price", "existing", "penalty_up", "penalty_down",
))
_NODE_PERIOD_PARAM_REQUIRED: frozenset[str] = frozenset((
    "annual_flow", "peak_inflow", "fixed_cost", "lifetime_technical",
    "storage_state_reference_price", "existing",
    "penalty_up", "penalty_down",
))
_NODE_PERIOD_PARAM_INVEST: frozenset[str] = frozenset((
    "discount_rate", "invest_cost", "net_salvage_value",
    "invest_max_period", "invest_min_period",
    "cumulative_max_capacity", "cumulative_min_capacity",
    "retire_forced", "retire_max_period", "retire_min_period",
    "virtual_unitsize",
))


# ---- write_param_in_use_sets (mod L1247 / L1369) --------------------------
#
# Emits seven param-in-use CSVs.  Legacy implementation iterates a small
# python dictionary keyed by (entity, param) and dedupes with
# ``dict.fromkeys``; native polars wouldn't be faster for this shape —
# the inputs are tiny enum cross-products.  We mirror the legacy loops
# directly inside ``derive_*`` for code-shape parity.


def _derive_node_period_param_in_use(
    nodes: list[str], invest_set: frozenset[str], divest_set: frozenset[str],
) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for n in nodes:
        is_invest = n in invest_set or n in divest_set
        for param in _NODE_PERIOD_PARAM:
            if param in _NODE_PERIOD_PARAM_REQUIRED:
                rows.append((n, param))
            elif is_invest and param in _NODE_PERIOD_PARAM_INVEST:
                rows.append((n, param))
    return list(dict.fromkeys(rows))


def _derive_process_period_param_in_use(
    processes: list[str], invest_set: frozenset[str],
    divest_set: frozenset[str], process_online: frozenset[str],
) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for p in processes:
        is_invest = p in invest_set or p in divest_set
        is_online = p in process_online
        for param in _PROCESS_PERIOD_PARAM:
            if param in _PROCESS_PERIOD_PARAM_REQUIRED:
                rows.append((p, param))
            elif is_invest and param in _PROCESS_PERIOD_PARAM_INVEST:
                rows.append((p, param))
            elif is_online and param == "startup_cost":
                rows.append((p, param))
    return list(dict.fromkeys(rows))


def _derive_process_time_param_in_use(
    processes: list[str], p_with_min_load: frozenset[str],
    process_online: frozenset[str] = frozenset(),
) -> list[tuple[str, str]]:
    """The ``(process, param)`` pairs ``pdtProcess`` resolves on every step.

    ``min_load`` is in use for the ``min_load_efficiency`` units (the conversion curve) and for every online
    unit (the ``minFlow_minload`` floor applies to any unit with an online variable, docs/reference/units.md);
    ``efficiency_at_min_load`` for the ``min_load_efficiency`` units only.  The DB-direct readers take the
    values of a stochastic-time ``min_load`` from these rows (``_param_shapes.STOCHASTIC_TIME_PARAMS``).
    """
    rows: list[tuple[str, str]] = []
    for p in processes:
        for param in _PROCESS_TIME_PARAM:
            if param in _PROCESS_TIME_PARAM_REQUIRED:
                rows.append((p, param))
            elif param == "min_load" and (p in p_with_min_load or p in process_online):
                rows.append((p, param))
            elif param == "efficiency_at_min_load" and p in p_with_min_load:
                rows.append((p, param))
    return list(dict.fromkeys(rows))


def _derive_pss_param_in_use(
    pairs: list[tuple[str, str]], p_with_min_load: frozenset[str],
    enum: frozenset[str], required: frozenset[str],
) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for p, side in pairs:
        for param in enum:
            if param in required:
                rows.append((p, side, param))
            elif (p in p_with_min_load
                  and param in ("min_load", "efficiency_at_min_load")):
                rows.append((p, side, param))
    return list(dict.fromkeys(rows))


def emit_param_in_use_sets(input_dir: Path, solve_data_dir: Path,
                            *, provider) -> None:
    """Emit ``param_in_use_sets`` to the Provider."""
    nodes = _read_singles_list(input_dir / "node.csv", provider=provider)
    processes = _read_singles_list(input_dir / "process.csv", provider=provider)
    invest_set = frozenset(
        _read_singles_list(
            solve_data_dir / "entityInvest.csv", provider=provider,
        )
    )
    divest_set = frozenset(
        _read_singles_list(
            solve_data_dir / "entityDivest.csv", provider=provider,
        )
    )
    ctm = _read_n_col_rows(
        solve_data_dir / "process__ct_method.csv", ["process", "method"],
        provider=provider,
    )
    p_with_min_load = frozenset(
        p for p, m in ctm if m == "min_load_efficiency"
    )
    process_online = frozenset(
        _read_singles_list(
            solve_data_dir / "process_online.csv", provider=provider,
        )
    )
    sources = [
        (p, src) for p, src in _read_n_col_rows(
            input_dir / "process__source.csv", ["process", "source"],
            provider=provider,
        )
    ]
    sinks = [
        (p, snk) for p, snk in _read_n_col_rows(
            input_dir / "process__sink.csv", ["process", "sink"],
            provider=provider,
        )
    ]

    _emit(provider, "solve_data/node__PeriodParam_in_use.csv",
          _rows_to_frame_2(
              _derive_node_period_param_in_use(nodes, invest_set, divest_set),
              ("node", "param"),
          ))
    _emit(provider, "solve_data/process__PeriodParam_in_use.csv",
          _rows_to_frame_2(
              _derive_process_period_param_in_use(
                  processes, invest_set, divest_set, process_online,
              ),
              ("process", "param"),
          ))
    _emit(provider, "solve_data/process_TimeParam_in_use.csv",
          _rows_to_frame_2(
              _derive_process_time_param_in_use(processes, p_with_min_load, process_online),
              ("process", "param"),
          ))
    _emit(provider, "solve_data/process_source_sourceSinkTimeParam_in_use.csv",
          _rows_to_frame_3(
              _derive_pss_param_in_use(
                  sources, p_with_min_load,
                  _SOURCE_SINK_TIME_PARAM, _SOURCE_SINK_TIME_PARAM_REQUIRED,
              ),
              ("process", "source", "param"),
          ))
    _emit(provider, "solve_data/process_sink_sourceSinkTimeParam_in_use.csv",
          _rows_to_frame_3(
              _derive_pss_param_in_use(
                  sinks, p_with_min_load,
                  _SOURCE_SINK_TIME_PARAM, _SOURCE_SINK_TIME_PARAM_REQUIRED,
              ),
              ("process", "sink", "param"),
          ))
