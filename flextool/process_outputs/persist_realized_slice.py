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

import polars as pl

from flextool.process_outputs._solve_tables import STEP, cells_of
from flextool.result_table import ResultTable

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


def _realized(flex_data: "FlexData", invest: "set[str] | None") -> tuple[set[str], set[str], pl.DataFrame]:
    """The periods whose dispatch and whose investment this roll realizes (*invest*; None: the same periods), and its
    realized steps ``(d, t)``: ``flex_data.realized_dispatch``, the frame that the variable writers use too."""
    frame = getattr(flex_data, "realized_dispatch", None)
    steps = (pl.DataFrame(schema={"d": pl.String, "t": pl.String}) if frame is None else
             frame.select(pl.col("period").cast(pl.String).alias("d"), pl.col("step").cast(pl.String).alias("t")))
    dispatch = set(steps["d"].to_list())
    return dispatch, dispatch if invest is None else set(invest), steps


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

    dispatch, invest, steps = _realized(flex_data, realized_invest_periods)
    tables = solve_parameters(flex_data, solution)
    cells = cells_of(tables, flex_data.dt, {
        t.name: _kept_rows(t, flex_data, steps=steps, dispatch=dispatch, invest=invest) for t in tables})
    for table in tables:
        block.parameter(table, cells[table.name])


# ---------------------------------------------------------------------------
# Per-roll sets
# ---------------------------------------------------------------------------


def write_all_sets_realized_slice(
    flex_data: "FlexData",
    solution: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    realized_invest_periods: "set[str] | None" = None,
) -> None:
    """Add the realized members of every set that varies by solve (:func:`._solve_sets.solve_sets`) to *block*, the block of
    *solve_name*.  *realized_invest_periods* as for the parameters."""
    from flextool.process_outputs._solve_sets import solve_sets

    dispatch, invest, steps = _realized(flex_data, realized_invest_periods)
    steps = steps.rename({"d": "period", "t": "time"})
    for solve_set in solve_sets(flex_data):
        if solve_set.realized_by == "all" and solve_set.members.height == 0:
            continue
        block.set(solve_set.name, solve_set.realized(steps=steps, dispatch=dispatch, invest=invest))


# ---------------------------------------------------------------------------
# The parameters / sets of all solves
# ---------------------------------------------------------------------------


def over_all_solves(last: SimpleNamespace, rolls: "StoredRolls") -> SimpleNamespace:
    """The parameters or sets of a run of several solves: *last*, those of its last solve, with every solve-keyed one
    replaced by its slices of all solves in *rolls*, one solve after the other.

    The slices are realized already, and each solve has its own ``solve`` label: there is nothing to fill or to
    deduplicate here (``drop_levels`` cuts, deduplicates and drops the label).  One without a ``solve`` level is the
    same in every solve and stays; one without a row in any solve stays too (it has the right shape)."""
    out = SimpleNamespace(**vars(last))
    for attr, value in vars(last).items():
        table = rolls.table(attr) if varies_by_solve(value) else None
        if table is not None and table.rows.height:
            setattr(out, attr, table.rows if table.is_set else table)
    return out


def varies_by_solve(value) -> bool:
    """Whether the parameter (a result table) or set (a frame of labels) *value* has a row level ``solve``."""
    labels = value.rows if isinstance(value, ResultTable) else value
    return isinstance(labels, pl.DataFrame) and "solve" in labels.columns


def with_static_attrs(ns: SimpleNamespace, static_ns: SimpleNamespace) -> SimpleNamespace:
    """The parameters or sets *ns*, those that do not vary by solve taken from *static_ns*.

    The static sets / parameters of a sub-solve whose ``reduce_*_detail_method`` reduced its data come from its
    pre-transform data (``preprocess._reduce_detail.output_static_view``), the solve-keyed ones from the reduced
    data, so a reduced last solve does not erase the tables of earlier full solves."""
    return SimpleNamespace(**{attr: value if varies_by_solve(value) else getattr(static_ns, attr, value) for attr, value in vars(ns).items()})


__all__ = [
    "over_all_solves",
    "varies_by_solve",
    "with_static_attrs",
    "write_all_params_realized_slice",
    "write_all_sets_realized_slice",
]
