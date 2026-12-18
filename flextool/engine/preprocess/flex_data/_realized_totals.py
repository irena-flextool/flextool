"""The running totals a solved sub-solve adds to the run's realized timeline (``solve/_realized_timeline.py``).

After each sub-solve the cascade writes, per running total, the sum over the sub-solve's realized cells
(``flex_data.realized_dispatch``) of each period: the CO2 tonnes of the capped groups, the commodity bought per finite
ladder tier, the simulated hours, the net flow of the flow groups with a cumulative limit, the energy drawn from
the storages an upper solve caps by fix_usage and the terms of the period_total user constraints.  The next sub-solves read the totals the sub-solves before them
realized (``RealizedTimeline.total``) through the ``handoff/cumulative_*`` keys.

``realized_dispatch`` holds no cell of a stochastic fan: only the jump is realized (a split realization roll's jump
under the period label).  The parent of an engine-added realization sibling (``separate_dispatch``) writes nothing:
its dispatch is a weight-0 placeholder, and its sibling realizes the same window right after it.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl


def _realized_cells(timeline, flex_data) -> dict:
    """period → the clock cells of the sub-solve's realized steps of the period (None for a step the clock cannot
    place)."""
    realized = getattr(flex_data, "realized_dispatch", None)
    duration = getattr(flex_data, "p_step_duration", None)
    if realized is None or realized.height == 0 or duration is None:
        return {}
    steps = realized.select(pl.col(realized.columns[0]).cast(pl.Utf8).alias("d"),
                            pl.col(realized.columns[1]).cast(pl.Utf8).alias("t")).unique(maintain_order=True)
    frame = duration.frame.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8),
                                  pl.col("value").cast(pl.Float64))
    cells: dict[str, list] = {}
    for d, t, dur in steps.join(frame, on=["d", "t"], how="inner").iter_rows():
        cells.setdefault(d, []).append(timeline.cell(d, t, dur))
    return cells


def realized_increments(flex_data, sol, *, provider, work_folder: Path) -> dict[str, "pl.DataFrame | None"]:
    """The sub-solve's own realized part of each running total (``_realized_timeline.TOTALS`` columns), None where it
    has none."""
    from flextool.engine.preprocess.emit._co2_accumulators import co2_realized_increment
    from flextool.engine.preprocess.emit._flowgroup_accumulators import flowgroup_realized_increment
    from flextool.engine.preprocess.emit._user_constraint_accumulators import user_constraint_realized_increment
    from flextool.engine.preprocess.flex_data._handoff_commodity import (
        commodity_realized_increment,
        sim_hours_realized_increment,
    )
    from flextool.engine.preprocess.flex_data._handoff_storage import storage_usage_realized_increment

    sd = work_folder / "solve_data"
    return {
        "co2": co2_realized_increment(flex_data, sol, work_folder=work_folder, provider=provider),
        "commodity": commodity_realized_increment(sol, sd, flex_data=flex_data, provider=provider),
        "sim_hours": sim_hours_realized_increment(sd, flex_data=flex_data, provider=provider),
        "flowgroup": flowgroup_realized_increment(flex_data, sol),
        "storage_usage": storage_usage_realized_increment(sol, flex_data),
        "user_constraint": user_constraint_realized_increment(flex_data, sol),
    }


def write_realized_totals(timeline, *, sol, flex_data, provider, work_folder: Path, sibling_parent: bool) -> None:
    """Write the running totals the current sub-solve of ``timeline`` realized (module docstring)."""
    if sibling_parent or flex_data is None or sol is None:
        return
    cells = _realized_cells(timeline, flex_data)
    if not cells:
        return
    increments = realized_increments(flex_data, sol, provider=provider, work_folder=work_folder)
    for quantity, frame in increments.items():
        if quantity == "storage_usage" and frame is not None:
            # counted per base period (a stochastic branch period's: the period it branches from), as its cap is
            base = {d: next((c.base for c in placed if c is not None), d) for d, placed in cells.items()}
            frame = frame.with_columns(pl.col("period").replace_strict(base, default=pl.col("period")))
            timeline.write_total(quantity, frame, {b: [c for d, placed in cells.items() if base[d] == b
                                                       for c in placed] for b in set(base.values())})
        else:
            timeline.write_total(quantity, frame, cells)


__all__ = ["realized_increments", "write_realized_totals"]
