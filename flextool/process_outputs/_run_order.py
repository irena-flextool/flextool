"""The order of the periods and steps of a run in its result tables.  Their names are free labels: ``p5`` comes before ``p10`` and
``t9`` before ``t10`` when the run has them so."""
from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace

import polars as pl

from flextool.result_table import ResultTable


def run_periods(s: SimpleNamespace) -> list[str]:
    """The periods of the capacity, retirement and cost tables (``s.d_realize_dispatch_or_invest``) in the run's order: each
    solve's periods in solve order (``_solve_sets._solve_period_order``), solves in run order, first appearance."""
    periods = s.d_realize_dispatch_or_invest
    return list(dict.fromkeys(map(str, periods.get_level_values("period"))))


class RunOrder:
    """The order of the run whose sets are *s* (after ``drop_levels``)."""

    def __init__(self, s: SimpleNamespace) -> None:
        self._periods = run_periods(s)
        steps = s.dt_realize_dispatch
        self._steps = pl.DataFrame({level: [str(v) for v in steps.get_level_values(level)] for level in ("period", "time")},
                                   schema={"period": pl.String, "time": pl.String}).with_row_index("__step")

    def periods(self, periods: Iterable[str]) -> list[str]:
        """*periods* in the run's order; one that the run does not have after them, by name."""
        distinct = set(map(str, periods))
        return [d for d in self._periods if d in distinct] + sorted(distinct - set(self._periods))

    def sorted(self, table: ResultTable) -> ResultTable:
        """*table* with the periods of its row level ``period`` in the run's order and, when every (period, time) of it is a
        realized step, the steps of a period in the order the run realized them.  Only these levels move: the rows of each run of
        equal levels before ``period`` are put in order among themselves, so a table already in order is unchanged."""
        rows = table.rows
        if "period" not in rows.columns or rows.height < 2:
            return table
        places = {d: i for i, d in enumerate(self.periods(rows["period"].unique().to_list()))}
        before = rows.columns[:rows.columns.index("period")]
        keys = rows.select(
            pl.struct(before).rle_id().alias("__block") if before else pl.lit(0).alias("__block"),
            pl.col("period").replace_strict(places, return_dtype=pl.UInt32).alias("__period"))
        if "time" in rows.columns:
            step = rows.select("period", "time").join(self._steps, on=["period", "time"], how="left", maintain_order="left")["__step"]
            if not step.null_count():
                keys = keys.with_columns(step)
        if keys.select(pl.struct(pl.all())).to_series().is_sorted():     # of a Series: polars 1.41 has no expression for it
            return table
        return table.at_rows(keys.select(pl.arg_sort_by(keys.columns, maintain_order=True)).to_series())
