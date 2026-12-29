"""Timeline breaks: the realized steps at which a time-series plot starts a new line.

A realized step is joined to the line before it when its ramp predecessor (``ramp_link`` = the model's step
adjacency: ``dt_ramp_link`` within a solve, ``dt_ramp_carry`` from the previous roll) is itself a realized step.
Every other step — the step after a gap in the timeline, the start of a representative block (also when two
blocks are adjacent on the timeline: they represent different base periods), the first step of a period that does
not continue the previous one (also a period that reuses the previous period's timeset), and the first step of a
roll that starts after a gap — is a break.  Roll seams that continue the timeline and periods that continue the
previous one are links, so they are drawn as one line.  The first output step is never a break.
"""
from __future__ import annotations

import logging

import polars as pl

#: The levels of a step.
STEP = ["period", "time"]

logger = logging.getLogger(__name__)


def timeline_breaks(dt: pl.DataFrame, ramp_link: pl.DataFrame, *, block_first: "pl.DataFrame | None" = None,
                    scenario: str | None = None) -> list[tuple[str, str]]:
    """The ``(period, time)`` steps of ``dt`` at which a plot line starts again.

    ``dt``: the realized output steps ``(period, time)`` in output order.  ``ramp_link``: ``(period, time,
    period_previous, time_previous)``, the predecessor each linked step is adjacent to.  A step other than the first
    of ``dt`` is a break when it has no link or its link predecessor is not in ``dt``; the rule does not depend on
    the row order of ``dt``.

    An empty ``ramp_link`` gives no breaks: then the step adjacency is not known (or no step has an adjacent
    predecessor), and drawing every step on its own would make every plot unreadable.  That is logged at INFO,
    unless every step is a representative-block start (``block_first``), where no links are expected.
    """
    steps = dt.select(STEP)
    if ramp_link.is_empty():
        if steps.height > 1 and (block_first is None or not steps.join(block_first, on=STEP, how="anti").is_empty()):
            logger.info("Scenario %s: step adjacency unavailable; time-series plots are drawn without timeline "
                        "gaps.", scenario or "?")
        return []
    linked = ramp_link.unique(subset=STEP, keep="last").join(
        steps, left_on=["period_previous", "time_previous"], right_on=STEP, how="semi")
    return steps.with_row_index("__row").filter(pl.col("__row") > 0).join(linked, on=STEP, how="anti", maintain_order="left").select(STEP).rows()
