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
capacity-margin penalties, the operation and penalty cost lines as computed).  In any run without a dispatch
period, a dispatch table without a row (every table per time step, the dispatch plot groups and indicators) is
not written.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl

#: Input-set tables that only group or describe the dispatch (``out_ancillary.input_sets``).
DISPATCH_SET_PREFIXES: tuple[str, ...] = ("nodeGroupDispatch", "nodeGroupIndicators", "flowGroupIndicators")

#: The file name stem of the marker of a Benders solve without its final solve result.
BENDERS_MARKER = "benders_no_dispatch"


def write_benders_marker(output_raw: Path, solve: str, periods) -> None:
    """Record that Benders solve *solve* has no final solve result: its realized investment *periods* have no
    dispatch from it."""
    output_raw.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"period": sorted(str(p) for p in (periods or ()))}, schema={"period": pl.Utf8}).write_parquet(
        output_raw / f"{BENDERS_MARKER}__{solve}.parquet")


def read_benders_periods(output_raw: Path | str) -> set[str]:
    """The periods of the Benders solves without a final solve result in *output_raw* (empty without a marker)."""
    out: set[str] = set()
    for path in Path(output_raw).glob(f"{BENDERS_MARKER}__*.parquet"):
        out |= set(pl.read_parquet(path)["period"].to_list())
    return out


def axis_names(table) -> tuple:
    """The level names of a result table: an index (a dimension table), or a frame's / series' index and columns."""
    if isinstance(table, pd.Index):
        return tuple(table.names)
    columns = table.columns.names if isinstance(table, pd.DataFrame) else ()
    return (*table.index.names, *columns)


def _dispatch_only(name: str, table) -> bool:
    return name.startswith(DISPATCH_SET_PREFIXES) or "time" in axis_names(table)


def apply_no_dispatch_periods(results: dict, s, benders_periods: set[str], *, investment_tables: set[str],
                              operational: set[str]) -> dict:
    """*results* (``{table: frame}``) without dispatch rows for the Benders periods without dispatch.

    *benders_periods*: the realized investment periods of Benders solves without a final solve result
    (:func:`read_benders_periods`); those that no solve realizes the dispatch of (``s.dt_realize_dispatch``) lose
    their rows in every table outside *investment_tables* (the tables of the investment, capacity and cost output
    functions), and their *operational* (operation and penalty cost) cells are emptied.  When no period has a
    dispatch and every realized period is such a Benders period, the operational categories and every dispatch-only
    table (:data:`DISPATCH_SET_PREFIXES`, a ``time`` level: input tables per step too) are left out.  In any other
    run without a dispatch period, a dispatch-only table without a row is not written."""
    dispatch = set(s.dt_realize_dispatch.get_level_values("period")) if len(s.dt_realize_dispatch) else set()
    no_dispatch = set(benders_periods) - dispatch
    realized = {str(d) for d in s.d_realize_invest} | {str(d) for d in s.d_realized_period}
    benders_only = bool(no_dispatch) and not dispatch and realized <= no_dispatch
    out = {}
    for name, table in results.items():
        if not dispatch and _dispatch_only(name, table) and (benders_only or len(table) == 0):
            continue
        if not no_dispatch:
            out[name] = table
            continue
        if isinstance(table, pd.Index) or "period" not in table.index.names:
            if benders_only and isinstance(table, pd.Series) and table.index.name == "category":
                table = table.drop([c for c in table.index if c in operational])
            out[name] = table
            continue
        rows = table.index.get_level_values("period").isin(no_dispatch)
        if name not in investment_tables:
            table = table[~rows]
        elif isinstance(table, pd.DataFrame):
            columns = [c for c in table.columns if c in operational]
            if columns:
                table = table.copy()
                table.loc[rows, columns] = float("nan")
                if benders_only:
                    table = table.drop(columns=columns)
        out[name] = table
    return out


__all__ = ["BENDERS_MARKER", "DISPATCH_SET_PREFIXES", "apply_no_dispatch_periods", "axis_names",
           "read_benders_periods", "write_benders_marker"]
