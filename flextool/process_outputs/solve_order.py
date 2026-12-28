"""The solve labels of the per-period output tables (#210)."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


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
    solve_period: "pd.MultiIndex | None",
    invest_solve_period: "pd.MultiIndex | None" = None,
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
        for solve, period in zip(source.get_level_values("solve"),
                                 source.get_level_values("period")):
            labels[period] = complete_solve_name(solve)
    if invest_solve_period is not None and len(invest_solve_period) > 0:
        for solve, period in zip(invest_solve_period.get_level_values("solve"),
                                 invest_solve_period.get_level_values("period")):
            labels.setdefault(period, complete_solve_name(solve))
    return labels
