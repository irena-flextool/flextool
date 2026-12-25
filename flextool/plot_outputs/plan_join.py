"""Joining the plans of the file members of one plot (the 'f' rule) into one plan for the result viewer.

A plot written to disk gets one PNG file (and one saved plan) per file member, titled ``plot — member``.  The
viewer shows one plan at a time, so :func:`join_member_plans` puts the members' files one after another into a
single plan: the File buttons step through every member's pages, each page titled with its member.
"""

from __future__ import annotations

import logging
from dataclasses import replace

import polars as pl

from flextool.plot_outputs.fit_area import _file_xlabel, _file_ylabel
from flextool.plot_outputs.plan import PlotPlan

logger = logging.getLogger(__name__)

#: Layout lengths that are the configured sizes (equal in every member); the others are text-sized margins and the
#: joined plan takes the widest, so every page reserves the same margins.
_CONFIGURED_LENGTHS = {'base_width', 'subplot_height', 'base_bar_length'}


def _joined_data(plans: list[PlotPlan]) -> dict:
    """The data fields of a joined plan: the series of each member after those of the members before it, and so the bar
    labels of bar charts; time charts have the same rows."""
    bars = plans[0].chart_type == 'bar'
    series: list[list[str]] = []
    subplots, frames = [], []
    n_rows = 0
    for plan in plans:
        offset = len(series)
        series.extend(plan.series)
        frame = plan.frame.rename({f's{i}': f's{offset + i}' for i in range(len(plan.series))})
        frames.append(frame if bars or not frames else frame.drop(plan.row_labels().columns))
        subplots.extend(replace(sub, series=[offset + i for i in sub.series],
                                rows=sub.rows and [n_rows + r for r in sub.rows]) for sub in plan.subplots)
        n_rows += len(frame)
    return {'frame': pl.concat(frames, how='diagonal' if bars else 'horizontal'), 'series': series, 'subplots': subplots}


def join_member_plans(plans: list[PlotPlan]) -> PlotPlan:
    """One plan whose files are the files of *plans* (the file members of one plot, in member order).

    Each file keeps its member's title (``batch_titles``) and axis labels; the subplots and their y ranges keep
    their order; the text-sized margins are the widest of the members.  Time-series members must share their
    rows: members that are periods have their own timeline breaks, so they cannot share one frame, and the first
    member's plan is returned (with a log line).
    """
    first = plans[0]
    if first.chart_type != 'bar' and any(not p.row_labels().equals(first.row_labels()) for p in plans[1:]):
        logger.info("Plot %s: file members with their own rows are not joined; the viewer shows the first",
                    first.plot_name)
        return first

    n_subplots = 0
    batches: list[list[int]] = []
    titles: list[str] = []
    xlabels: list = []
    ylabels: list = []
    ranges: list = []
    colors: dict = {}
    layout = dict(first.layout_params)
    for plan in plans:
        for f, batch in enumerate(plan.file_batches):
            batches.append([n_subplots + i for i in batch])
            titles.append(plan.plot_name)
            xlabels.append(_file_xlabel(plan, f))
            ylabels.append(_file_ylabel(plan, f))
        n_subplots += len(plan.subplots)
        ranges.extend(plan.subplot_y_ranges)
        for label, color in (plan.shared_color_map or {}).items():
            colors.setdefault(label, color)
        for key, value in plan.layout_params.items():
            if key not in _CONFIGURED_LENGTHS and isinstance(value, (int, float)):
                layout[key] = max(layout.get(key, value), value)

    return replace(
        first,
        total_file_count=len(batches),
        **_joined_data(plans),
        file_batches=batches,
        shared_color_map=colors or None,
        layout_params=layout,
        batch_xlabels=xlabels,
        batch_ylabels=ylabels,
        subplot_y_ranges=ranges if len(ranges) == n_subplots else [],
        joined_members=True,
        batch_titles=titles,
        bar_extents=None,
        legend_entries=None,
    )
