"""Result tables for periods without a dispatch.

A period can be realized for its investments only: a Benders solve without its final solve result (final solve off
or failed) reports its investments, capacities and their costs, but has no dispatch, and no later solve may realize
the period's dispatch (:func:`flextool.engine.output._benders_slice.without_dispatch`).  Such a period has no
dispatch to report: the dispatch tables have no row for it (absent, not zero), and in the cost tables its
operation and penalty categories are empty.  A run in which no period has a dispatch (its only solve is such a
Benders solve) leaves those categories out, and the tables that only describe the dispatch (the dispatch plot
groups and indicators, every table per time step).
"""
from __future__ import annotations

import pandas as pd

#: Input-set tables that only group or describe the dispatch (``out_ancillary.input_sets``).
DISPATCH_SET_PREFIXES: tuple[str, ...] = ("nodeGroupDispatch", "nodeGroupIndicators", "flowGroupIndicators")


def axis_names(table) -> tuple:
    """The level names of a result table: an index (a dimension table), or a frame's / series' index and columns."""
    if isinstance(table, pd.Index):
        return tuple(table.names)
    columns = table.columns.names if isinstance(table, pd.DataFrame) else ()
    return (*table.index.names, *columns)


def apply_no_dispatch_periods(results: dict, s, *, investment_tables: set[str], operational: set[str]) -> dict:
    """*results* (``{table: frame}``) without dispatch rows for the periods realized for investment only.

    *investment_tables*: the tables of the investment, capacity and cost output functions (they keep their rows);
    *operational*: the operation and penalty cost categories (columns of the cost tables, entries of the total).
    The dispatch periods are those of ``s.dt_realize_dispatch``; the investment-only periods are
    ``s.d_realize_invest`` without them.  Without any dispatch period, the operational categories and the
    dispatch-only tables (:data:`DISPATCH_SET_PREFIXES`, every table with a ``time`` level) are left out."""
    dispatch = set(s.dt_realize_dispatch.get_level_values("period")) if len(s.dt_realize_dispatch) else set()
    invest_only = {str(d) for d in s.d_realize_invest} - dispatch
    if not invest_only:
        return results
    out = {}
    for name, table in results.items():
        if not dispatch and (name.startswith(DISPATCH_SET_PREFIXES) or "time" in axis_names(table)):
            continue
        if isinstance(table, pd.Index) or "period" not in table.index.names:
            if not dispatch and isinstance(table, pd.Series) and table.index.name == "category":
                table = table.drop([c for c in table.index if c in operational])
            out[name] = table
            continue
        no_dispatch_rows = table.index.get_level_values("period").isin(invest_only)
        if name not in investment_tables:
            table = table[~no_dispatch_rows]
        elif isinstance(table, pd.DataFrame):
            columns = [c for c in table.columns if c in operational]
            if columns:
                table = table.copy()
                table.loc[no_dispatch_rows, columns] = float("nan")
                if not dispatch:
                    table = table.drop(columns=columns)
        out[name] = table
    return out


__all__ = ["DISPATCH_SET_PREFIXES", "apply_no_dispatch_periods", "axis_names"]
