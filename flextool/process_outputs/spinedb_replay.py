"""Reconstruct the minimal engine ``s`` (sets) namespace needed by the
``spinedb`` writer from PROCESSED ``output_parquet`` results alone.

This supports the parquet-replay path of the ``spinedb`` output write-method:
build the results SpineDB from a previously processed ``output_parquet``
bundle with NO re-solve (and without ``output_raw`` or the input DB).

``write_spinedb`` takes these attributes of ``s`` (``write_spinedb._Sets``):

* ``s.solve_period_time`` — the rows ``solve, period, time`` (a polars frame here), the solve
  that realized each step; ``s.solve_period`` — ``(solve, period)`` pairs, and ``s.solve_invest_period`` those of
  the realized investments (:class:`~flextool.process_outputs.solve_order.SolveLabels`).
* ``s.process_unit`` / ``s.process_connection`` — the unit and connection process
  names.
* ``s.process_source`` / ``s.process_sink`` — ``(process, node)`` pairs, the first and second node of each
  connection, which form the ``connection__node__node`` bynames.
* ``s.storage_flow`` — the names of the built-in storages.

All structures are rebuilt purely from the ``results`` dict (pure function,
no randomness) and sorted canonically for cross-process determinism.

The two discount-factor params (#33/#34) are NOT recoverable from the
processed bundle; on the replay path ``par`` is ``None`` and the writer
skips them with a debug log.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import polars as pl

from flextool.result_table import ResultTable

logger = logging.getLogger(__name__)


# Tables whose first column level (or, for ``_ed_p`` capacity tables, the
# entity row level) carries the unit / connection process name.
_UNIT_PREFIX = "unit_"
_CONNECTION_PREFIX = "connection_"


#: The table that the results database has as a whole under the last solve of the run (``collapse_solve``).
LAST_SOLVE_TABLE = "costs_discounted_d_p"


def last_solve_with_steps(results: dict[str, ResultTable]) -> str | None:
    """The last solve that realized a time step: that of the last row of ``node_prices_dt_e``, ``None`` without one."""
    steps = _realized_steps(results)
    return steps["solve"][-1] if steps.height else None


def last_solve_note(results: dict[str, ResultTable], solve_name: str) -> dict[str, str]:
    """``{period: solve_name}`` for the file of :data:`LAST_SOLVE_TABLE` of a run whose last solve *solve_name* realized no step (a
    Benders solve without its final solve): its results alone do not name that solve.  ``{}`` when they do."""
    if LAST_SOLVE_TABLE not in results or last_solve_with_steps(results) == solve_name:
        return {}
    return dict.fromkeys(results[LAST_SOLVE_TABLE].rows["period"], solve_name)


def build_replay_s(results: dict[str, ResultTable], invest_labels: "dict[str, str] | None" = None) -> SimpleNamespace:
    """Build the minimal ``s`` shim for ``write_spinedb`` from ``results``.

    Parameters
    ----------
    results : dict[str, ResultTable]
        Processed results keyed by RAW engine table name, exactly as the
        ``read_parquet_dir`` branch of ``write_outputs`` rebuilds them
        (``scenario`` column level already stripped).

    invest_labels : dict[str, str], optional
        ``{period: solve}`` of the realized investments, as the native writer stored it in the investment tables'
        parquet footers; becomes ``solve_invest_period`` so the investment tables get the native labels (#210).

    Returns
    -------
    types.SimpleNamespace
        Object exposing ``solve_period_time``, ``solve_period``, ``solve_invest_period``,
        ``process_unit``, ``process_connection``, ``process_source``, ``process_sink`` and ``storage_flow``
        as ``write_spinedb`` takes them.
    """
    steps = _realized_steps(results)
    process_source, process_sink = _build_connection_ends(results)
    return SimpleNamespace(
        solve_period_time=steps,
        solve_period=steps.select("solve", "period").unique("period", keep="last", maintain_order=True),
        solve_invest_period=_members([(solve, period) for period, solve in (invest_labels or {}).items()], "solve", "period"),
        process_unit=_members([(p,) for p in _collect_process_names(results, _UNIT_PREFIX)], "process"),
        process_connection=_members([(p,) for p in _collect_process_names(results, _CONNECTION_PREFIX)], "process"),
        process_source=_members(process_source, "process", "source"),
        process_sink=_members(process_sink, "process", "sink"),
        # Only the names of the built-in storages are asked for (the class of their reserves).
        storage_flow=_members([(storage, "") for storage in _built_in_storages(results)], "storage", "process"),
    )


def _members(rows: list[tuple], *levels: str) -> pl.DataFrame:
    """The set of *rows* as a frame of labels."""
    return pl.DataFrame(rows, schema=dict.fromkeys(levels, pl.String), orient="row")


# ---------------------------------------------------------------------------
# Solve reconstruction from node_prices_dt_e
# ---------------------------------------------------------------------------

def _realized_steps(results: dict[str, ResultTable]) -> pl.DataFrame:
    """The rows ``solve, period, time`` of ``node_prices_dt_e``, in the order the solves created them, as the native
    ``s.solve_period_time`` before the last solve of a step is chosen (which the reader of these rows does).

    When ``node_prices_dt_e`` is absent or without a solve, no row: every solve key of the database is then empty.
    """
    levels = ["solve", "period", "time"]
    prices = results.get("node_prices_dt_e")
    if prices is None:
        return pl.DataFrame(schema=dict.fromkeys(levels, pl.String))
    if not set(levels) <= set(prices.rows.columns):
        logger.debug("spinedb replay: node_prices_dt_e has the row levels %s, not (solve, period, time)", prices.rows.columns)
        return pl.DataFrame(schema=dict.fromkeys(levels, pl.String))
    return prices.rows.select(levels)


# ---------------------------------------------------------------------------
# Unit / connection process-name sets
# ---------------------------------------------------------------------------

def _collect_process_names(results: dict[str, ResultTable], prefix: str) -> list[str]:
    """Union the process names across all ``results`` tables whose key starts
    with ``prefix`` (``unit_`` or ``connection_``), sorted.

    The process name is the FIRST column level of the table — named ``unit`` / ``connection`` / ``process`` depending on the
    table — or, for ``_ed_p`` capacity tables where the entity sits in the
    rows, the row level named ``unit`` / ``connection``.
    """
    entity_level = "unit" if prefix == _UNIT_PREFIX else "connection"
    names: set[str] = set()
    for key, table in results.items():
        if not key.startswith(prefix):
            continue
        if entity_level in table.rows.columns:
            names.update(table.rows[entity_level].to_list())
        elif not table.is_set and not table.is_total:
            names.update(table.columns.to_series(0).to_list())
    return sorted(names)


def _built_in_storages(results: dict[str, ResultTable]) -> list[str]:
    """The built-in storages, which are those with a flow table."""
    flows = results.get("storage_flow_dt_ep")
    return [] if flows is None else flows.columns["storage"].unique(maintain_order=True).to_list()


# ---------------------------------------------------------------------------
# Connection ends
# ---------------------------------------------------------------------------

def _build_connection_ends(results: dict[str, ResultTable]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """``(process_source, process_sink)``: the first and second node of each connection, from the
    ``connection_leftward_*`` columns ``(process, first node)`` and the ``connection_rightward_*`` columns
    ``(process, second node)`` (``calc_connections``: to the left = to the first node).  The native writer takes
    the same ends from ``s.process_source`` / ``s.process_sink``, so a one-way and a two-way connection get the
    native byname.  A connection missing one side is left out.  Sorted by process."""
    left_map = _process_node_map(results, "leftward")
    right_map = _process_node_map(results, "rightward")
    both = sorted(p for p in left_map if p in right_map)
    for process in sorted(set(left_map) ^ set(right_map)):
        logger.debug("spinedb replay: connection '%s' has only one side in the results — no byname", process)
    return [(p, left_map[p]) for p in both], [(p, right_map[p]) for p in both]


def _process_node_map(results: dict[str, ResultTable], direction: str) -> dict[str, str]:
    """Map ``process -> node`` from every ``connection_<direction>_*`` table
    (``leftward`` / ``rightward``).  Columns are ``(process, node)``.

    Each connection has exactly one left node and one right node, so a single
    mapping per process is correct; the first encountered wins (tables agree).
    """
    out: dict[str, str] = {}
    for key, table in results.items():
        if key.startswith(f"connection_{direction}_") and table.columns.width >= 2:
            for process, node, *_ in table.columns.iter_rows():
                out.setdefault(process, node)
    return out
