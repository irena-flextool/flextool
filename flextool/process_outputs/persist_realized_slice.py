"""The parameters and sets of the solves of a run: each solve's realized slice, and all of them together.

A run of several solves (rolling, nested, multi-period) keeps the FlexData and the solution of its last solve only.  So
every solve writes, while its data are live, the realized slice of every parameter
(:func:`write_all_params_realized_slice`) and set (:func:`write_all_sets_realized_slice`) that varies by solve to its
:class:`~flextool.process_outputs.roll_store.RollBlock`, beside its variables.  At the end :func:`over_all_solves` puts
the slices of all solves in the place of the last solve's.  :func:`read_parameters` and :func:`read_sets` run once per
solve for this; an attribute without a ``solve`` index level is the same in every solve and is not written.

Realized filter (applied here, so that the slices of the solves are disjoint):

* ``(period, time)``-keyed attrs → keep rows whose ``(period, time)`` is
  in the roll's realized dispatch set (``flex_data.realized_dispatch``).
* ``(period)``-keyed attrs → keep rows whose ``period`` is in the roll's
  realized-invest set.
* Attr-specific rules (see :func:`_apply_realized_filter`): the invest
  lump (``entity_annual_discounted``) and the cost lines of the decisions
  (``entity_invest_lines`` / ``entity_divest_lines``) come from the solve
  that realizes the decision period; ``entity_all_existing`` keeps its
  realized ∪ invest-period filter; the run-level attrs of the reported
  costs (discount factors, user existing capacity, fixed cost) are kept
  over the solve's own periods; the solve's own operations factor over
  its realized dispatch periods.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import polars as pl

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData
    from flextool.process_outputs.roll_store import RollBlock, StoredRolls

# Attr-specific realized-filter hack families.
_EXISTING_ATTRS: frozenset[str] = frozenset({"entity_all_existing"})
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
# Emptiness-gate attrs and the FlexData carrier that decides each.
_ANNUAL_SRC_FIELD: dict[str, str] = {
    "entity_annual_discounted": "ed_entity_annual_discounted",
    "entity_annuity": "ed_entity_annual_discounted",
}
# The cost lines of a MW of an investment / a retirement of existing capacity (rows (period_decision, line,
# period_report)) and their FlexData carriers.  Like the lumps, they come from the solve that realizes the decision
# period.
_DECISION_PARAMS: dict[str, str] = {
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


def _existing_filter_periods(flex_data: "FlexData") -> set[str]:
    """``entity_all_existing`` hack periods: realized-dispatch periods ∪
    the ``"d"`` values of ``ed_invest_set`` / ``ed_divest_set``.
    """
    periods = _realized_dispatch_periods(flex_data)
    for src_attr in ("ed_invest_set", "ed_divest_set"):
        src = getattr(flex_data, src_attr, None)
        if src is not None and getattr(src, "height", 0) > 0 and "d" in src.columns:
            periods.update(
                src.select("d").unique().to_pandas()["d"].astype(str).tolist()
            )
    return periods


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


# ---------------------------------------------------------------------------
# Per-attribute realized filter
# ---------------------------------------------------------------------------


def _index_has_time(obj: "pd.DataFrame | pd.Series") -> bool:
    idx = obj.index
    return isinstance(idx, pd.MultiIndex) and "time" in (idx.names or ())


def _filter_by_dt(
    obj: "pd.DataFrame | pd.Series",
    realized_dt: set[tuple[str, str]],
) -> "pd.DataFrame | pd.Series":
    """Keep rows whose ``(period, time)`` is realized."""
    periods = obj.index.get_level_values("period").astype(str)
    times = obj.index.get_level_values("time").astype(str)
    mask = pd.Series(
        [pt in realized_dt for pt in zip(periods, times)],
        index=obj.index,
    )
    return obj[mask.to_numpy()]


def _filter_by_period(
    obj: "pd.DataFrame | pd.Series",
    realized_periods: set[str],
) -> "pd.DataFrame | pd.Series":
    """Keep rows whose ``period`` is realized."""
    periods = obj.index.get_level_values("period").astype(str)
    mask = periods.isin(realized_periods)
    return obj[mask]


def _apply_realized_filter(
    attr: str,
    obj: "pd.DataFrame | pd.Series",
    flex_data: "FlexData",
    *,
    realized_dt: set[tuple[str, str]],
    realized_invest_periods: set[str],
    realized_dispatch_periods: "set[str] | None" = None,
) -> "pd.DataFrame | pd.Series":
    """Return the roll's realized slice of ``obj`` for attribute ``attr``.

    Dispatches the three preserved attr-specific hacks first, then the
    general realized intersection for every other solve-keyed attr.
    The frame's ``solve`` index level is left intact (``drop_levels`` drops it).
    """
    # Hack 3 — emptiness gate: a dispatch-only step's densified-zero
    # annual frame is cleared so it can't compete with the parent invest
    # step's real values at union time.  The lumps of the invest / divest
    # decisions come from the solve that realizes the decision period.
    if attr in _ANNUAL_SRC_FIELD:
        if _annual_carrier_empty(flex_data, _ANNUAL_SRC_FIELD[attr]):
            return obj.iloc[0:0]
        return _filter_by_period(obj, realized_invest_periods)
    if attr in _DECISION_PARAMS:
        if _annual_carrier_empty(flex_data, _DECISION_PARAMS[attr]):
            return obj.iloc[0:0]
        decided = obj.index.get_level_values("period_decision").astype(str)
        return obj[decided.isin(realized_invest_periods)]

    if attr in _RUN_PERIOD_ATTRS:
        return _filter_by_period(obj, _solve_periods(flex_data))

    if attr in _SOLVE_FACTOR_ATTRS:
        if realized_dispatch_periods is None:
            realized_dispatch_periods = _realized_dispatch_periods(flex_data)
        return _filter_by_period(obj, realized_dispatch_periods)

    # Hack 2 — entity_all_existing: realized-dispatch periods ∪ the "d"s
    # of ed_invest_set / ed_divest_set.
    if attr in _EXISTING_ATTRS:
        step_periods = _existing_filter_periods(flex_data)
        if not step_periods:
            # Step realizes nothing — legacy behaviour: leave as-is.
            return obj
        return _filter_by_period(obj, step_periods)

    # General realized intersection for every other solve-keyed attr.
    if _index_has_time(obj):
        return _filter_by_dt(obj, realized_dt)
    # (period)-keyed general params (entity_fixed_cost, entity_pre_existing,
    # process_startup_cost, …): keep rows whose ``period`` is in the roll's
    # realized DISPATCH ∪ INVEST set.  A dispatch-only roll has NO
    # realized-invest period, so filtering on invest-only would drop its
    # single realized-dispatch row and the whole would then have no
    # row for that (solve, period).  ``drop_levels`` dedups by period (no
    # realized intersect), so every realized-dispatch period is kept here.
    if realized_dispatch_periods is None:
        realized_dispatch_periods = _realized_dispatch_periods(flex_data)
    return _filter_by_period(
        obj, realized_dispatch_periods | realized_invest_periods
    )


# ---------------------------------------------------------------------------
# Top-level per-roll param persistence
# ---------------------------------------------------------------------------


def write_all_params_realized_slice(
    flex_data: "FlexData",
    solution: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    realized_invest_periods: "set[str] | None" = None,
) -> None:
    """Persist this roll's realized slice of every per-roll-VARYING param.

    Calls :func:`...read_parameters.read_parameters` once, selects
    the solve-keyed (varying) attributes via the structural
    ``_has_solve_level`` test — minus the 6 output-dead params — applies
    the realized filter + the three preserved hacks (incl. the
    live-solution ``entity_all_capacity``, already built inside
    ``read_parameters``), and adds each realized slice to *block*.

    Static (solve-invariant) attrs carry no ``solve`` index level and
    are skipped here.

    Parameters
    ----------
    realized_invest_periods : set[str] | None
        The roll's realized-invest periods (``period``-keyed attrs).
        When ``None``, falls back to the realized-dispatch periods —
        the same fallback the per-solve realized-invest writer uses
        when no explicit invest set exists.
    """
    from flextool.process_outputs.read_parameters import (
        _has_solve_level,
        read_parameters,
    )

    par = read_parameters(flex_data, solution, solve_name=solve_name)

    realized_dt = _realized_dt_set(flex_data)
    realized_dispatch_periods = _realized_dispatch_periods(flex_data)
    if realized_invest_periods is None:
        realized_invest_periods = set(realized_dispatch_periods)

    for attr, obj in vars(par).items():
        if not _has_solve_level(obj):
            # Static / invariant — the last solve's is used.
            continue
        sliced = _apply_realized_filter(
            attr, obj, flex_data,
            realized_dt=realized_dt,
            realized_invest_periods=set(realized_invest_periods),
            realized_dispatch_periods=realized_dispatch_periods,
        )
        block.slice(attr, sliced)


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
        _series_or_df_has_solve,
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
        elif _series_or_df_has_solve(obj):
            # Defensive: no varying set is a DataFrame/Series with a
            # ``solve`` MultiIndex level today, but the structural test
            # admits one (schema drift).  Reuse the param-side
            # (period, time)/(period) filter so such a set is realized-
            # sliced rather than persisted whole.  ``dtt`` / ``dtttdt``
            # are MultiIndex (handled above), so this branch never
            # touches the adjacency-column verbatim contract.
            sliced = _apply_realized_filter(
                attr, obj, flex_data,
                realized_dt=realized_dt,
                realized_invest_periods=set(realized_invest_periods),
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
