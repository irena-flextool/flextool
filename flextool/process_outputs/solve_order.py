"""The solve that gave each row of an output table (#210)."""
from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass

import polars as pl

from flextool.process_outputs._pandas_bridge import index_labels
from flextool.result_table import ResultTable


#: A rolling solve's rolls are named ``<solve>_roll_<k>`` (``solve._recursive_solve``).
_ROLL_SUFFIX = re.compile(r"_roll_\d+$")

#: The per-period output tables (raw result keys) whose values come from the investment solves: the capacities,
#: the investment marginal values and the capacity-margin shortfall (a constraint of the investment periods).  Their ``solve`` column names the solve that realized the period's investments
#: (``d_realize_invest``); a period without realized investments falls back to the dispatch label.
INVESTMENT_PERIOD_TABLES: frozenset[str] = frozenset({
    "unit_capacity_ed_p",
    "connection_capacity_ed_p",
    "storage_capacity_ed_p",
    "storage_flow_capacity_ed_p",
    "unit_cohort_capacity_ed_p",
    "connection_cohort_capacity_ed_p",
    "storage_cohort_capacity_ed_p",
    "unit_retirement_ed_p",
    "connection_retirement_ed_p",
    "storage_retirement_ed_p",
    "dual_invest_effective_unit_d_e",
    "dual_invest_effective_connection_d_e",
    "dual_invest_effective_storage_d_e",
    "nodeGroup_slack_capacity_margin_d_g",
})


def complete_solve_name(name: str) -> str:
    """``name`` without a rolling ``_roll_<k>`` suffix: the name of the complete solve."""
    return _ROLL_SUFFIX.sub("", str(name))


def period_solve_labels(
    solve_period: "Collection[tuple[str, str]] | None",
    invest_solve_period: "Collection[tuple[str, str]] | None" = None,
    *,
    table: str | None = None,
) -> dict[str, str]:
    """``{period: solve label}`` for the ``solve`` column of a per-period output table.

    ``solve_period`` holds one ``(solve, period)`` row for every solve (or roll) that realized a part of the
    period's dispatch, in cascade order.  A period's label is the complete solve (roll suffix removed) of its last
    row: the last complete solve that realized the period's dispatch.  For a table of
    :data:`INVESTMENT_PERIOD_TABLES`, the periods of ``invest_solve_period`` (``(solve, period)`` rows of the
    realized investments) are labelled by the last complete solve that realized the period's investments instead.
    A period no solve realized the dispatch of (only its investments: a Benders solve without its final solve
    result) is labelled by the solve of its investments in every table.
    """
    labels: dict[str, str] = {}
    for source in (solve_period,
                   invest_solve_period if table in INVESTMENT_PERIOD_TABLES else None):
        if source is None or len(source) == 0:
            continue
        for solve, period in source:
            labels[period] = complete_solve_name(solve)
    if invest_solve_period is not None and len(invest_solve_period) > 0:
        for solve, period in invest_solve_period:
            labels.setdefault(period, complete_solve_name(solve))
    return labels


def with_solves(table: ResultTable, steps: pl.DataFrame, periods: Mapping[str, str]) -> ResultTable:
    """*table* with the row level ``solve`` in front of ``period``: for a table per step the solve that *steps* (``period, time,
    solve``) has, else that of *periods*; "" for a row without one.  Unchanged with a solve level, without a period level, and
    for a set."""
    levels = table.rows.columns
    if table.is_set or "solve" in levels or "period" not in levels:
        return table
    if "time" in levels:
        solves = table.rows.join(steps, on=["period", "time"], how="left", maintain_order="left")["solve"].fill_null("")
    else:
        solves = table.rows["period"].replace_strict(dict(periods), default="", return_dtype=pl.String)
    place = levels.index("period")
    return ResultTable(table.rows.select(*levels[:place], solves.alias("solve"), *levels[place:]), table.columns, table.values, table.name)


@dataclass(frozen=True)
class SolveLabels:
    """What the ``solve`` level of a run's output tables is made of: *steps* (``period, time, solve``) names the solve or roll that
    realized each step; *periods* and *investments* are the ``(solve, period)`` pairs of the realized dispatch and
    investments (:func:`period_solve_labels`)."""

    steps: pl.DataFrame
    periods: "Collection[tuple[str, str]] | None"
    investments: "Collection[tuple[str, str]] | None"

    @classmethod
    def of(cls, s) -> SolveLabels:
        """Those of the sets *s*; of a step that several solves realized, the last one."""
        steps = index_labels(s.solve_period_time).select("period", "time", "solve").unique(subset=["period", "time"], keep="last")
        periods, investments = (None if pairs is None else list(pairs) for pairs in (s.solve_period, getattr(s, "solve_invest_period", None)))
        return cls(steps, periods, investments)

    def added_to(self, table: ResultTable, name: str) -> ResultTable:
        """The table *table* of the output *name* with its ``solve`` level (:func:`with_solves`)."""
        return with_solves(table, self.steps, period_solve_labels(self.periods, self.investments, table=name))
