"""The result tables of the stages of a market design (``engine.output._market_report``; ``v.market``).

Rows ``(solve, period, time)``: ``solve`` is the stage; ``period``, ``time`` the steps of the design solve (the
clock) for the schedules and prices, the realized steps of the realization for the imbalance.  Each table only in a
run with such rows.

* ``market_online_dt_e`` — the units online each stage fixed (count), columns ``process``;
* ``market_flow_dt_eee`` — the flows each stage fixed (MW), columns ``process, source, sink``;
* ``market_reserve_dt_eppe`` — the reserve awards each stage fixed (MW), columns ``process, reserve, updown, node``;
* ``market_prices_dt_e`` — each stage's node prices over its delivery windows (CUR/MWh), columns ``node``;
* ``market_imbalance_online_dt_e``, ``market_imbalance_flow_dt_eee``, ``market_imbalance_reserve_dt_eppe`` — the
  realization minus the last fixed schedule, at the realization's realized steps.
"""
from __future__ import annotations

import pandas as pd
import polars as pl

#: ``decision type -> (column levels, the long frame's columns, schedule table, imbalance table)``.
_KINDS = {
    "online": (["process"], ["process"], "market_online_dt_e", "market_imbalance_online_dt_e"),
    "flow": (["process", "source", "sink"], ["process", "source", "sink"], "market_flow_dt_eee",
             "market_imbalance_flow_dt_eee"),
    "reserve": (["process", "reserve", "updown", "node"], ["process", "reserve", "upDown", "node"],
                "market_reserve_dt_eppe", "market_imbalance_reserve_dt_eppe"),
}
_ROWS = ["solve", "period", "time"]


def _wide(frame: pl.DataFrame, columns: list[str], levels: list[str]) -> pd.DataFrame:
    """The long *frame* (``stage, period, time``, the entity *columns*, ``value``; rows in table order) as rows
    ``(solve, period, time)`` × columns *levels*, rows and columns in first-appearance order."""
    long = frame.select(pl.col("stage").alias("solve"), "period", "time", *columns, "value").to_pandas()
    long.columns = [*_ROWS, *levels, "value"]
    wide = long.pivot_table(index=_ROWS, columns=levels, values="value", aggfunc="last", sort=False)
    rows = pd.MultiIndex.from_frame(long[_ROWS].drop_duplicates())
    cols = long[levels].drop_duplicates()
    cols = pd.MultiIndex.from_frame(cols) if len(levels) > 1 else pd.Index(cols[levels[0]], name=levels[0])
    return wide.reindex(index=rows, columns=cols).astype(float)


def market_results(par, s, v, r, debug):
    """The schedules, stage prices and imbalance of the market designs of the run (module docstring); none
    without a market design."""
    market = getattr(v, "market", None) or {}
    results = []
    schedule, imbalance = market.get("schedule"), market.get("imbalance")
    for kind, (levels, columns, schedule_table, imbalance_table) in _KINDS.items():
        for frame, table in ((schedule, schedule_table), (imbalance, imbalance_table)):
            rows = frame.filter(pl.col("kind") == kind) if frame is not None else None
            if rows is not None and rows.height > 0:
                results.append((_wide(rows, columns, levels), table))
    prices = market.get("prices")
    if prices is not None and prices.height > 0:
        results.append((_wide(prices, ["node"], ["node"]), "market_prices_dt_e"))
    return results


def fix_slack_process_costs(v, dt_index: pd.MultiIndex) -> dict[str, pd.DataFrame]:
    """``{line: frame}`` of the cost lines of the fixes' last-resort slacks (``engine.output._market_report.
    SLACK_LINES``: ``flow fix slack penalty``, ``reserve fix slack penalty``) by the process whose fix the slack broke:
    CUR in each step (MW · penalty · Δt · timestep_weight), rows ``dt_index`` (period, time), columns ``process``;
    only the lines of a run whose realized rolls used such a slack, so the cost tables of the other runs keep their
    columns."""
    from flextool.engine.output._market_report import SLACK_LINES

    rows = getattr(v, "market_fix_slack", None)
    if rows is None or rows.height == 0:
        return {}
    out: dict[str, pd.DataFrame] = {}
    for kind, line in SLACK_LINES.items():
        part = rows.filter(pl.col("kind") == kind)
        if part.height == 0:
            continue
        cost = (part.group_by("period", "time", "process").agg(pl.col("cost").sum()).to_pandas()
                .pivot_table(index=["period", "time"], columns="process", values="cost", aggfunc="sum"))
        cost.columns.name = "process"
        out[line] = cost.reindex(dt_index).fillna(0.0)
    return out


def fix_slack_cost_lines(v, dt_index: pd.MultiIndex) -> dict[str, pd.Series]:
    """``{line: Series}``: :func:`fix_slack_process_costs` summed over the processes."""
    return {line: frame.sum(axis=1) for line, frame in fix_slack_process_costs(v, dt_index).items()}
