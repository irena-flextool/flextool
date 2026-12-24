"""Joining the plans of the file members of one plot (the 'f' rule) into one plan for the result viewer.

A plot written to disk gets one PNG file (and one saved plan) per file member, titled ``plot — member``.  The
viewer shows one plan at a time, so :func:`join_member_plans` puts the members' files one after another into a
single plan: the File buttons step through every member's pages, each page titled with its member.
"""

from __future__ import annotations

import logging
from dataclasses import replace

import pandas as pd
import polars as pl

from flextool.plot_outputs.fit_area import _file_xlabel, _file_ylabel
from flextool.plot_outputs.plan import PlotPlan
from flextool.plot_outputs.plan._selectors import _encode_row_selector

logger = logging.getLogger(__name__)

#: The outer column level of the ``processed_df`` of a joined bar plan: the member's position in the join.
MEMBER_LEVEL = '__file_member__'

#: Layout lengths that are the configured sizes (equal in every member); the others are text-sized margins and the
#: joined plan takes the widest, so every page reserves the same margins.
_CONFIGURED_LENGTHS = {'base_width', 'subplot_height', 'base_bar_length'}


def _member_label(member: int, label) -> list:
    """A column label of a member's frame as a column label of the joined frame."""
    if isinstance(label, (list, tuple)):
        return [member, *label]
    return [member, label]


def _member_selector(member: int, plan: PlotPlan, selector: dict) -> dict:
    """*selector* (of one subplot of the bar chart *plan*) as a selector of the joined frame: every column named with the
    member in front, and an empty (all-columns / all-rows) selector spelled out, since the joined frame holds the other
    members too."""
    return {'rows': selector.get('rows') or _encode_row_selector(plan.processed_df),
            'cols': [_member_label(member, c) for c in (selector.get('cols') or list(plan.processed_df.columns))]}


def _joined_bars(plans: list[PlotPlan]) -> dict:
    """The data fields of a joined plan of bar charts."""
    first = plans[0]
    frame = pd.concat([p.processed_df for p in plans], axis=1, keys=range(len(plans)), names=[MEMBER_LEVEL])
    # The bars of every member in the order they come in the members (concat may sort a union of rows).
    rows = list(dict.fromkeys(label for p in plans for label in p.processed_df.index))
    frame = frame.reindex(pd.MultiIndex.from_tuples(rows, names=first.processed_df.index.names)
                          if isinstance(first.processed_df.index, pd.MultiIndex)
                          else pd.Index(rows, name=first.processed_df.index.name))
    return {'processed_df': frame, 'effective_plot_specs': [
        (title, _member_selector(member, plan, selector))
        for member, plan in enumerate(plans) for title, selector in plan.effective_plot_specs]}


def _joined_time(plans: list[PlotPlan]) -> dict:
    """The data fields of a joined plan of time charts with the same rows: the series of each member after those of the
    members before it."""
    columns = plans[0].row_labels().get_columns()
    series: list[list[str]] = []
    subplots = []
    for plan in plans:
        offset = len(series)
        series.extend(plan.series)
        columns.extend(plan.frame.get_column(f's{i}').alias(f's{offset + i}') for i in range(len(plan.series)))
        subplots.extend(replace(sub, series=[offset + i for i in sub.series]) for sub in plan.subplots)
    return {'frame': pl.DataFrame(columns), 'series': series, 'subplots': subplots}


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
        n_subplots += len(plan.subplots) + len(plan.effective_plot_specs)
        ranges.extend(plan.subplot_y_ranges)
        for label, color in (plan.shared_color_map or {}).items():
            colors.setdefault(label, color)
        for key, value in plan.layout_params.items():
            if key not in _CONFIGURED_LENGTHS and isinstance(value, (int, float)):
                layout[key] = max(layout.get(key, value), value)

    return replace(
        first,
        total_file_count=len(batches),
        **(_joined_bars(plans) if first.chart_type == 'bar' else _joined_time(plans)),
        file_batches=batches,
        shared_color_map=colors or None,
        layout_params=layout,
        batch_xlabels=xlabels,
        batch_ylabels=ylabels,
        subplot_y_ranges=ranges if len(ranges) == n_subplots else [],
        joined_members=True,
        batch_titles=titles,
        bar_extents=None,
    )
