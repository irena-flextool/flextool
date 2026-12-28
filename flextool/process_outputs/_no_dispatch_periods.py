"""Result tables for the periods of a Benders solve without its final solve result.

A Benders solve whose final solve is off or failed reports its investments, capacities and their costs, but has no
dispatch (:func:`flextool.engine.output._benders_slice.without_dispatch`); it records its realized investment
periods in a marker (:func:`write_benders_marker`).  A period of it that no other solve realizes the dispatch of has
no dispatch to report: the dispatch tables have no row for it (absent, not zero), and in the cost tables its
operation and penalty categories are empty.  A run in which no period has a dispatch and the Benders solve is the
only source of results leaves those categories out, and every table per time step (input ones too) and the dispatch
plot groups and indicators.

Only Benders periods are treated so.  Another solve that realizes investment periods without dispatch (a
stochastic fan without a realization solve) keeps every value its LP computed (investment marginal values,
capacity-margin penalties, the operation and penalty cost lines as computed) and writes every table, also a
dispatch table without a row.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from flextool.process_outputs.roll_store import RollBlock, StoredRolls
    from flextool.result_table import ResultTable

#: Input-set tables that only group or describe the dispatch (``out_ancillary.input_sets``).
DISPATCH_SET_PREFIXES: tuple[str, ...] = ("nodeGroupDispatch", "nodeGroupIndicators", "flowGroupIndicators")

#: The report that marks the periods of a Benders solve without its final solve result.
BENDERS_MARKER = "benders_no_dispatch"


def write_benders_marker(block: "RollBlock", periods) -> None:
    """Record that the Benders solve of *block* has no final solve result: its realized investment *periods* have no
    dispatch from it."""
    block.report(BENDERS_MARKER, pl.DataFrame({"period": sorted(str(p) for p in (periods or ()))},
                                              schema={"period": pl.Utf8}))


def read_benders_periods(rolls: "StoredRolls") -> set[str]:
    """The periods of the Benders solves without a final solve result in *rolls* (empty without a marker)."""
    return {period for frame in rolls.reports(BENDERS_MARKER) for period in frame["period"].to_list()}


def _dispatch_only(name: str, table: ResultTable) -> bool:
    return name.startswith(DISPATCH_SET_PREFIXES) or "time" in (*table.rows.columns, *table.columns.columns)


def apply_no_dispatch_periods(results: dict[str, ResultTable], s, benders_periods: set[str], *, investment_tables: set[str],
                              operational: set[str]) -> dict[str, ResultTable]:
    """*results* without dispatch rows for the Benders periods without dispatch.

    *benders_periods*: the realized investment periods of Benders solves without a final solve result
    (:func:`read_benders_periods`); those that no solve realizes the dispatch of (``s.dt_realize_dispatch``) lose
    their rows in every table outside *investment_tables* (the tables of the investment, capacity and cost output
    functions), and their *operational* (operation and penalty cost) cells are emptied.  When no period has a
    dispatch and every realized period is such a Benders period, the operational categories and every dispatch-only
    table (:data:`DISPATCH_SET_PREFIXES`, a ``time`` level: input tables per step too) are left out; with other
    realized periods but no dispatch period, a dispatch-only table without a row is not written.  A run without
    such Benders periods keeps every table, empty ones too."""
    dispatch = set(s.dt_realize_dispatch.get_level_values("period")) if len(s.dt_realize_dispatch) else set()
    no_dispatch = set(benders_periods) - dispatch
    realized = {str(d) for d in s.d_realize_invest} | {str(d) for d in s.d_realized_period}
    if not no_dispatch:
        return results
    benders_only = not dispatch and realized <= no_dispatch
    out = {}
    for name, table in results.items():
        if not dispatch and _dispatch_only(name, table) and (benders_only or table.rows.height == 0):
            continue
        if table.is_set or "period" not in table.rows.columns:
            if benders_only and table.is_total and table.rows.columns == ["category"]:
                table = table.where(rows=~pl.col("category").is_in(list(operational)))
        elif name not in investment_tables:
            table = table.where(rows=~pl.col("period").is_in(list(no_dispatch)))
        elif table.columns.width == 1 and not table.is_total:
            category = table.columns.columns[0]
            columns = table.columns[category].is_in(list(operational))
            if benders_only:
                table = table.where(columns=~pl.col(category).is_in(list(operational)))
            else:
                table = table.emptied(table.rows["period"].is_in(list(no_dispatch)), columns.arg_true())
        out[name] = table
    return out


__all__ = ["BENDERS_MARKER", "DISPATCH_SET_PREFIXES", "apply_no_dispatch_periods", "read_benders_periods",
           "write_benders_marker"]
