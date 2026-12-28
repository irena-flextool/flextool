"""The parameters and sets of the solves of a run: each solve's realized slice, and all of them together.

A run of several solves (rolling, nested, multi-period) keeps the FlexData and the solution of its last solve only.  So
every solve writes, while its data are live, the realized slice of every parameter
(:func:`write_all_params_realized_slice`) and set (:func:`write_all_sets_realized_slice`) that varies by solve to its
:class:`~flextool.process_outputs.roll_store.RollBlock`, beside its variables.  At the end :func:`over_all_solves` puts
the slices of all solves in the place of the last solve's.  A parameter or set without a ``solve`` index level is the
same in every solve and is not written.

Realized filter (applied here, so that the slices of the solves are disjoint):

* ``(period, time)``-keyed attrs → keep rows whose ``(period, time)`` is
  in the roll's realized dispatch set (``flex_data.realized_dispatch``).
* ``(period)``-keyed attrs → keep rows whose ``period``'s dispatch or
  investment the roll realizes.
* Rules for single parameters (:func:`_kept_rows`): the annuity and the cost
  lines of the decisions (``entity_invest_lines`` / ``entity_divest_lines``)
  come from the solve that realizes the decision period; the run-level attrs
  of the reported costs (discount factors, user existing capacity, fixed
  cost) are kept over the solve's own periods; the solve's own operations
  factor over its realized dispatch periods.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import polars as pl

from flextool.process_outputs._solve_tables import STEP, cells_of

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData
    from flextool.process_outputs._solve_tables import SolveTable
    from flextool.process_outputs.roll_store import RollBlock, StoredRolls

# Run-level attrs of the reported costs: equal in every solve that holds the period (the run-level discount
# factors, the user's existing capacity and the fixed cost), kept over the solve's own periods, so that the union
# covers every period of the run, also one no solve realizes (the last solve's look-ahead, which the lumps of
# its investments cover).
_RUN_PERIOD_ATTRS: frozenset[str] = frozenset(
    {"inflation_factor_operations_yearly", "inflation_factor_investment_yearly", "entity_user_existing",
     "entity_fixed_cost", "entity_existing_lines"}
)
# The solve's own operations factor: kept over its realized dispatch periods (the CO2 price of a period is its
# dual ÷ the factor of the solve that realizes it).
_SOLVE_FACTOR_ATTRS: frozenset[str] = frozenset({"inflation_factor_operations_solve"})
# The annuity and the cost lines of a MW of an investment / a retirement of existing capacity (rows (period_decision, line,
# period_report)) and their FlexData carriers.  They come from the solve that realizes the decision period.
_DECISION_PARAMS: dict[str, str] = {
    "entity_annuity": "ed_entity_annual_discounted",
    "entity_invest_lines": "edl_invest_lines_run",
    "entity_divest_lines": "edl_divest_lines",
}


# ---------------------------------------------------------------------------
# Realized-set extraction from the live FlexData
# ---------------------------------------------------------------------------


def _realized_dt_set(flex_data: "FlexData") -> set[tuple[str, str]]:
    """Return ``{(period, time), …}`` realized by this roll.

    Source is the in-memory ``flex_data.realized_dispatch`` ``(period,
    step)`` frame — the same carrier the variable writer prefers
    (``read_highs_solution._index._load_realized_list``).  Empty / absent →
    empty set (this roll realized nothing on the dispatch axis).
    """
    rd = getattr(flex_data, "realized_dispatch", None)
    if rd is None or getattr(rd, "height", 0) == 0:
        return set()
    pdf = rd.select("period", "step").to_pandas()
    return set(
        zip(
            pdf["period"].astype(str).tolist(),
            pdf["step"].astype(str).tolist(),
        )
    )


def _realized_dispatch_periods(flex_data: "FlexData") -> set[str]:
    """Return ``{period, …}`` appearing in the roll's realized dispatch."""
    rd = getattr(flex_data, "realized_dispatch", None)
    if rd is None or getattr(rd, "height", 0) == 0:
        return set()
    return set(
        rd.select("period").unique().to_pandas()["period"].astype(str).tolist()
    )


def _solve_periods(flex_data: "FlexData") -> set[str]:
    """``{period, …}`` the roll holds (its ``dt``, look-ahead included)."""
    dt = getattr(flex_data, "dt", None)
    if dt is None or getattr(dt, "height", 0) == 0:
        return set()
    return set(dt.select(pl.col("d").cast(pl.Utf8)).unique().to_series().to_list())


def _annual_carrier_empty(flex_data: "FlexData", src_attr: str) -> bool:
    """True iff the annual-NPV carrier ``src_attr`` is empty/None — i.e.
    this is a dispatch-only step."""
    src_param = getattr(flex_data, src_attr, None)
    if isinstance(src_param, pl.DataFrame):  # a cost-line frame
        return src_param.height == 0
    return (
        src_param is None
        or getattr(src_param, "frame", None) is None
        or getattr(src_param.frame, "height", 0) == 0
    )


def _kept_rows(table: "SolveTable", flex_data: "FlexData", *, steps: pl.DataFrame, dispatch: set[str],
               invest: set[str]) -> pl.DataFrame:
    """The rows of *table* that the solve realizes (:func:`~._solve_tables.cells_of`): its realized *steps* ``(d, t)``, or
    the periods (of the decision) ``d`` by the rules of the module docstring; *dispatch* / *invest* are the periods whose
    dispatch / investment it realizes."""
    if table.rows == STEP:
        return steps
    carrier = _DECISION_PARAMS.get(table.name)
    if carrier is not None:
        # A solve without a decision has nothing here that could take the place of the deciding solve's values.
        periods = set() if _annual_carrier_empty(flex_data, carrier) else invest
    elif table.name in _RUN_PERIOD_ATTRS:
        periods = _solve_periods(flex_data)
    elif table.name in _SOLVE_FACTOR_ATTRS:
        periods = dispatch
    else:
        # Both: a dispatch-only roll realizes no investment period, and its period needs its row.
        periods = dispatch | invest
    return pl.DataFrame({"d": sorted(periods)}, schema={"d": pl.String})


# ---------------------------------------------------------------------------
# Per-roll params
# ---------------------------------------------------------------------------


def write_all_params_realized_slice(
    flex_data: "FlexData",
    solution: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    realized_invest_periods: "set[str] | None" = None,
) -> None:
    """Add the realized slice of every parameter that varies by solve (:func:`._solve_parameters.solve_parameters`) to
    *block*, the block of *solve_name*.

    Parameters
    ----------
    realized_invest_periods : set[str] | None
        The roll's realized-invest periods (``period``-keyed attrs).
        When ``None``, falls back to the realized-dispatch periods —
        the same fallback the per-solve realized-invest writer uses
        when no explicit invest set exists.
    """
    from flextool.process_outputs._solve_parameters import solve_parameters

    dispatch = _realized_dispatch_periods(flex_data)
    invest = dispatch if realized_invest_periods is None else set(realized_invest_periods)
    realized = getattr(flex_data, "realized_dispatch", None)
    steps = (pl.DataFrame(schema={"d": pl.String, "t": pl.String}) if realized is None else
             realized.select(pl.col("period").cast(pl.String).alias("d"), pl.col("step").cast(pl.String).alias("t")))
    tables = solve_parameters(flex_data, solution)
    cells = cells_of(tables, flex_data.dt, {
        t.name: _kept_rows(t, flex_data, steps=steps, dispatch=dispatch, invest=invest) for t in tables})
    for table in tables:
        block.parameter(table, cells[table.name])


# ---------------------------------------------------------------------------
# Per-roll SET realized-slice persistence
# ---------------------------------------------------------------------------
#
# Only the per-roll-VARYING sets
# (those carrying a ``solve`` index level) are persisted here; the
# solve-invariant topology sets (``node``, ``process``, ``upDown``, …)
# carry no ``solve`` level.
#
# The realized filter REPLICATES ``drop_levels.drop_levels`` (the locus
# where sets are realized-intersected + deduped + solve-dropped today),
# applied per-roll so the disjoint union of slices equals what
# ``drop_levels`` produces over all rolls:
#
# * ``(period, time)``-keyed sets (index carries a ``time`` level) →
#   keep rows whose CURRENT-step ``(period, time)`` is in this roll's
#   realized dispatch (``flex_data.realized_dispatch``).  For ``dtt`` /
#   ``dtttdt`` the adjacency columns (``t_previous``,
#   ``t_previous_within_timeset``, ``d_previous``,
#   ``t_previous_within_solve``) are kept VERBATIM — the ``t_previous``
#   chain is intentionally broken at each roll's realized start; cross-
#   roll storage continuity is carried by the separate
#   ``p_roll_continue_state`` handoff, NOT by the adjacency set
#   (``calc_storage_vre`` special-cases period-first rows).  This is the
#   resolved current-step rule (matches ``drop_levels`` :156-161, which
#   intersects the ``(period, time)`` projection against
#   ``dt_realize_dispatch`` and never touches the ``t_previous*`` /
#   ``d_previous`` levels).
# * ``ed_invest`` / ``ed_divest`` ((entity, period)) → keep rows whose ``period`` is in this roll's
#   realized-INVEST periods (mirrors ``drop_levels`` :162-166, the inner
#   join against ``d_realize_invest``).
# * Every other ``(period)``-keyed set → keep rows whose ``period`` is
#   in this roll's realized DISPATCH ∪ INVEST periods.  Sets that
#   ``read_sets`` already builds realized (``d_realized_period``,
#   ``d_realize_invest``, ``d_realize_dispatch_or_invest``,
#   ``dt_realize_dispatch``) are unchanged by this intersection (it is
#   identity for them); ``period`` / ``period_in_use`` — which
#   ``read_sets`` builds from the FULL per-roll ``dt`` incl. foresight —
#   are trimmed to the realized window so the union is disjoint.

# Invest-keyed sets — realized filter is on realized-INVEST periods
# (mirrors the ``d_realize_invest`` inner join in ``drop_levels``).
_INVEST_SETS: frozenset[str] = frozenset(
    {"ed_invest", "ed_divest"}
)

# Lead-time sets ((entity, period_invest, period)) — realized filter is on
# the realized-invest DECISION period (mirrors ``drop_levels``); the
# period the capacity comes online or is in construction may be a
# look-ahead period of the deciding solve.
_DECISION_SETS: dict[str, str] = {
    "edd_invest_commission": "period_invest",
    "edd_invest_in_construction": "period_invest",
}

# dtt / dtttdt — the storage-adjacency sets whose current ``(period,
# time)`` is the only thing filtered; adjacency columns stay verbatim.
_ADJACENCY_SETS: frozenset[str] = frozenset({"dtt", "dtttdt"})


def _multiindex_has_level(idx: pd.MultiIndex, name: str) -> bool:
    return isinstance(idx, pd.MultiIndex) and name in (idx.names or ())


def _filter_index_by_dt(
    idx: pd.MultiIndex,
    realized_dt: set[tuple[str, str]],
) -> pd.MultiIndex:
    """Keep entries whose current ``(period, time)`` is realized.

    Filters ONLY on the ``period`` / ``time`` levels — any further
    adjacency levels (``t_previous`` …) are kept verbatim.
    """
    periods = idx.get_level_values("period").astype(str)
    times = idx.get_level_values("time").astype(str)
    mask = np.fromiter(
        (pt in realized_dt for pt in zip(periods, times)),
        dtype=bool,
        count=len(idx),
    )
    return idx[mask]


def _filter_index_by_period(
    idx: pd.MultiIndex,
    realized_periods: set[str],
) -> pd.MultiIndex:
    """Keep entries whose ``period`` level is realized."""
    periods = idx.get_level_values("period").astype(str)
    mask = periods.isin(realized_periods)
    return idx[mask]


def _apply_set_realized_filter(
    attr: str,
    idx: pd.MultiIndex,
    *,
    realized_dt: set[tuple[str, str]],
    realized_invest_periods: set[str],
    realized_dispatch_periods: set[str],
) -> pd.MultiIndex:
    """Return the roll's realized slice of varying set ``idx``.

    Replicates ``drop_levels``' per-set realized intersection (see the
    module-level note above).  The ``solve`` level is left intact —
    ``drop_levels`` drops it, as for the params.
    """
    # The solve's forecast-branch periods are the very rows ``drop_levels``
    # removes from the outputs, and its fan labels are where the fan's
    # investment costs are reported, so both are persisted whole (only by a
    # solve that has forecasts: ``write_all_sets_realized_slice``).
    if attr in ("forecast_period", "fan_label_period"):
        return idx

    # (period, time)-keyed sets (incl. dtt / dtttdt) — filter on the
    # current (period, time); adjacency columns ride along verbatim.
    if _multiindex_has_level(idx, "time"):
        return _filter_index_by_dt(idx, realized_dt)

    # Lead-time sets — filter on the realized-invest decision period.
    if attr in _DECISION_SETS:
        decided = idx.get_level_values(_DECISION_SETS[attr]).astype(str)
        return idx[decided.isin(realized_invest_periods)]

    # Invest-keyed sets — filter on realized-invest periods.
    if attr in _INVEST_SETS:
        return _filter_index_by_period(idx, realized_invest_periods)

    # Every other (period)-keyed set — filter on realized dispatch ∪
    # invest periods.
    if _multiindex_has_level(idx, "period"):
        return _filter_index_by_period(
            idx, realized_dispatch_periods | realized_invest_periods,
        )

    # No period/time level to filter on — leave verbatim (shouldn't
    # happen for a solve-keyed set, but be conservative).
    return idx


def write_all_sets_realized_slice(
    flex_data: "FlexData",
    solution: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    realized_invest_periods: "set[str] | None" = None,
) -> None:
    """Persist this roll's realized slice of every per-roll-VARYING set.

    Calls :func:`...read_sets.read_sets` once per roll, selects the
    varying sets via the structural ``solve``-level tests
    (``_multi_index_has_solve`` for pandas ``MultiIndex`` sets,
    ``_series_or_df_has_solve`` for DataFrame / polars sets with a
    ``solve`` column), applies the per-set realized filter (replicating
    ``drop_levels``; ``dtt`` / ``dtttdt`` by the resolved current-step
    rule), and writes each realized slice to
    *block*.

    Solve-invariant topology sets carry no ``solve`` level and are
    skipped here.

    Parameters
    ----------
    realized_invest_periods : set[str] | None
        The roll's realized-invest periods (``ed_*`` invest sets).  When
        ``None``, falls back to the realized-dispatch periods — the same
        fallback the per-roll param writer uses.
    """
    from flextool.process_outputs.read_sets import (
        _multi_index_has_solve,
        read_sets,
    )

    s = read_sets(flex_data, solution, solve_name=solve_name)

    realized_dt = _realized_dt_set(flex_data)
    realized_dispatch_periods = _realized_dispatch_periods(flex_data)
    if realized_invest_periods is None:
        realized_invest_periods = set(realized_dispatch_periods)

    for attr, obj in vars(s).items():
        if attr in ("forecast_period", "fan_label_period") and len(obj) == 0:
            continue
        if isinstance(obj, pd.MultiIndex):
            if not _multi_index_has_solve(obj):
                # Invariant topology — the last solve's is used.
                continue
            sliced = _apply_set_realized_filter(
                attr, obj,
                realized_dt=realized_dt,
                realized_invest_periods=set(realized_invest_periods),
                realized_dispatch_periods=realized_dispatch_periods,
            )
        else:
            # No ``solve`` level — invariant; the last solve's is used.
            continue
        block.slice(attr, sliced)


# ---------------------------------------------------------------------------
# The parameters / sets of all solves
# ---------------------------------------------------------------------------


def over_all_solves(last: SimpleNamespace, rolls: "StoredRolls") -> SimpleNamespace:
    """The parameters or sets of a run of several solves: *last*, those of its last solve, with every solve-keyed one
    replaced by its slices of all solves in *rolls*, one solve after the other.

    The slices are realized already, and each solve has its own ``solve`` label: there is nothing to fill or to
    deduplicate here (``drop_levels`` cuts, deduplicates and drops the label).  One without a ``solve`` level is the
    same in every solve and stays; one without a row in any solve stays too (it has the right shape)."""
    from flextool.process_outputs.read_parameters import _has_solve_level
    from flextool.process_outputs.read_sets import _multi_index_has_solve

    out = SimpleNamespace(**vars(last))
    for attr, value in vars(last).items():
        if _multi_index_has_solve(value) if isinstance(value, pd.Index) else _has_solve_level(value):
            table = rolls.table(attr)
            if table is None or len(table) == 0:
                continue
            if isinstance(value, pd.Series):
                table.name = value.name
            setattr(out, attr, table)
    return out


__all__ = [
    "over_all_solves",
    "write_all_params_realized_slice",
    "write_all_sets_realized_slice",
]
