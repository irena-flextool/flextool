"""``build_figure_from_plan``: the fast path from a :class:`PlotPlan` to a matplotlib Figure."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import polars as pl

from flextool.plot_outputs.axis_helpers import _subplot_axis_bounds
from flextool.plot_outputs.fit_area import _file_xlabel, _file_ylabel, fit_to_area, plan_legend_room
from flextool.plot_outputs.format_helpers import DrawnTable
from flextool.plot_outputs.ordering import ordered_keys
from flextool.plot_outputs.plan._model import PlotPlan
from flextool.plot_outputs.plot_bars import BarSubplot, _build_bar_figure
from flextool.plot_outputs.plot_lines import SubplotData, _build_lines_figure, _build_stack_figure, item_label

from flextool.plot_outputs.subplot_helpers import add_left_out_note

if TYPE_CHECKING:
    from matplotlib.figure import Figure



# ---------------------------------------------------------------------------
#  build_figure_from_plan  (the fast path)
# ---------------------------------------------------------------------------

def subplot_data(plan: PlotPlan, spec_indices: list[int], window: slice = slice(None)) -> list[SubplotData]:
    """The subplots at the positions *spec_indices* of the time chart *plan*, at the rows in *window*."""
    out = []
    for idx in spec_indices:
        sub = plan.subplots[idx]
        values = plan.frame[window].select([f's{i}' for i in sub.series]).to_numpy()
        out.append(SubplotData(sub.title, [tuple(plan.series[i]) for i in sub.series], values))
    return out


def positive_items(plan: PlotPlan) -> set[str]:
    """The labels of the items (stack parts) of *plan* that have a positive value at some row of some subplot."""
    largest = plan.frame.select(pl.col(pl.Float64).max()).row(0)
    n_outer = len(plan.expand_axis_level_names)
    label = item_label if plan.chart_type != 'bar' else ' | '.join
    return {label(item[n_outer:]) for item, value in zip(plan.series, largest, strict=True) if value is not None and value > 0}


def bar_items_in_order(plan: PlotPlan) -> list[tuple[str, ...]]:
    """The items (stack parts or bars side by side) of all subplots of the bar chart *plan* in the order of the ordering
    rule."""
    n_outer = len(plan.expand_axis_level_names)
    return ordered_keys((tuple(labels[n_outer:]) for labels in plan.series), plan.item_level_names[n_outer:],
                        {level: order.labels for level, order in plan.level_orders.items()})


def bar_subplots(plan: PlotPlan, spec_indices: list[int]) -> list[BarSubplot]:
    """The subplots at the positions *spec_indices* of the bar chart *plan*."""
    n_outer = len(plan.expand_axis_level_names)
    items = bar_items_in_order(plan)
    labels = plan.row_labels()
    out = []
    for idx in spec_indices:
        sub = plan.subplots[idx]
        out.append(BarSubplot.of(
            sub.title, labels[sub.rows].rows(),
            [(tuple(plan.series[i][:n_outer]), tuple(plan.series[i][n_outer:])) for i in sub.series], items,
            plan.frame[sub.rows].select([f's{i}' for i in sub.series]).to_numpy(), sub.color_label))
    return out


def subplot_tables(plan: PlotPlan, spec_indices: list[int], window: slice = slice(None)) -> list[DrawnTable]:
    """The data drawn in the subplots at the positions *spec_indices* of *plan*, for its CSV.  A series is named by the
    labels it is drawn by; the one series of a subplot without such a level by the subplot, or ``value``.  *window*: the rows of a time
    chart."""
    out = []
    for idx in spec_indices:
        sub = plan.subplots[idx]
        rows = plan.frame[window if sub.rows is None else sub.rows]
        out.append(DrawnTable(
            sub.title, plan.row_levels, rows.select(plan.row_labels().columns).rows(),
            [' | '.join(plan.series[i] or sub.values) or 'value' for i in sub.series],
            [rows.get_column(f's{i}').to_list() for i in sub.series]))
    return out


def file_title(plan: PlotPlan, file_index: int) -> str:
    """The figure title of file *file_index* of *plan*: the plot's name (that of the file member in a joined plan) and,
    when it has several files, which of them it is: ``Costs (1/2)``."""
    titles = plan.batch_titles or [plan.plot_name] * plan.total_file_count
    files = [i for i, title in enumerate(titles) if title == titles[file_index]]
    return titles[file_index] + (f" ({files.index(file_index) + 1}/{len(files)})" if len(files) > 1 else "")


def bar_value_format(plan: PlotPlan) -> str | None:
    """The value-label format of a bar plan (``None``: no value labels)."""
    if plan.value_label is True or plan.value_label == 'true':
        return 'dynamic'
    return str(plan.value_label) if plan.value_label else None


def build_figure_from_plan(
    plan: PlotPlan,
    file_index: int = 0,
    plot_rows: tuple[int, int] | None = None,
    area: tuple[float | None, float | None] | None = None,
) -> 'Figure | None':
    """Build a single Figure from a pre-computed PlotPlan.

    This is the fast path -- no dimension rules, no layout computation,
    just direct figure building from pre-computed data.

    For a time chart, whose plan covers the full timeline,
    pass *plot_rows* ``(start, start + duration)`` to display a sub-range.
    *area* (the ``(width, height)`` available on screen, in inches) lets the
    figure use fewer subplot columns, a narrower drawing area and a shorter
    free vertical length than configured (:func:`fit_to_area`; page the plan
    with :func:`page_to_area` first).
    """
    fig = _figure(plan, file_index, plot_rows, area)
    if fig is not None and plan.left_out:
        add_left_out_note(fig, plan.left_out)
    return fig


def _figure(plan: PlotPlan, file_index: int, plot_rows: tuple[int, int] | None,
            area: tuple[float | None, float | None] | None) -> Figure | None:
    """:func:`build_figure_from_plan` without the note on scenarios left out."""
    from flextool.plot_outputs.subplot_helpers import LineLayoutParams, BarLayoutParams

    if file_index >= plan.total_file_count or file_index < 0:
        return None
    subplots_per_row, drawing_width, free_height = fit_to_area(plan, file_index, *(area or (None, None)))

    batch_indices = plan.file_batches[file_index]
    if not batch_indices:
        return None

    # Settings with a value per subplot count the subplots of the planned file that a page came from.
    offset = plan.page_offsets[file_index] if plan.page_offsets else 0

    def of_page(setting):
        return setting[offset:] if isinstance(setting, list) and len(setting) > 1 else setting

    # The axis labels of this file (per-file labels when the units differ by file).
    xlabel = of_page(_file_xlabel(plan, file_index))
    ylabel = of_page(_file_ylabel(plan, file_index))
    axis_tick_format = of_page(plan.axis_tick_format)
    title = file_title(plan, file_index)

    # Reconstruct layout
    if plan.layout_type == 'line':
        layout = LineLayoutParams(**plan.layout_params)
        if drawing_width is not None:
            layout = replace(layout, base_width=drawing_width)
        if free_height is not None:
            layout = replace(layout, subplot_height=free_height)
    elif plan.layout_type == 'bar':
        # The category-label margin is computed once at plan-build time
        # (_compute_bar_layout → _bar_label_width_inches: the longest label
        # ACTUALLY drawn across all pages, not a longest-group + longest-bar
        # sum) and stored, so every page reserves the same margin — the plot
        # area stays at the same horizontal position when paging, and render
        # stays fast (no recompute).
        layout = BarLayoutParams(**plan.layout_params)
        # Horizontal bars fit their length to the width, vertical bars to the height (at most one is set).
        if drawing_width is not None or free_height is not None:
            layout = replace(layout, base_bar_length=drawing_width if drawing_width is not None else free_height)
    else:
        return None

    # The configured value axis of each subplot (None: not configured)
    bounds = plan.axis_bounds
    if offset and bounds and len(bounds) > 1:
        bounds = [*bounds[offset:], *[None] * offset]
    axis_bounds = [_subplot_axis_bounds(bounds, i) for i in range(len(batch_indices))]

    # The columns that the files of the plot make room for a legend beside
    room = plan_legend_room(plan, max(min(subplots_per_row, len(batch_indices)), 1))

    # Build the figure
    if plan.chart_type != 'bar':
        # The time axis spans the rows of the window that hold data (a window reaching past the data's end does not
        # widen it).  A value axis that is not configured is that of the full timeline, so it stays when the window moves.
        window = slice(None) if plot_rows is None else slice(*plot_rows)
        if plot_rows is not None and plan.subplot_y_ranges:
            axis_bounds = [configured if configured and configured[0] != configured[1] else plan.subplot_y_ranges[i]
                           for configured, i in zip(axis_bounds, batch_indices, strict=True)]
        build, more = ((_build_stack_figure, {'bars': plan.time_bars, 'category': plan.color_category,
                                                'positive_items': positive_items(plan)})
                       if plan.chart_type == 'stack' else (_build_lines_figure, {}))
        periods = plan.period_labels
        return build(
            subplot_data(plan, batch_indices, window), title, plan.time_index_values[window],
            subplots_per_row, plan.legend_position,
            xlabel, ylabel,
            axis_bounds, axis_tick_format,
            plan.always_include_zero_in_axis,
            layout, plan.shared_color_map,
            period_labels=periods and periods[window],
            room=room,
            **more,
        )

    n_outer = len(plan.expand_axis_level_names)
    return _build_bar_figure(
        bar_subplots(plan, batch_indices), title,
        subplots_per_row, plan.legend_position,
        xlabel, ylabel,
        axis_bounds, axis_tick_format,
        plan.always_include_zero_in_axis,
        layout, plan.shared_color_map,
        bar_levels=plan.row_levels,
        group_levels=plan.expand_axis_level_names,
        item_levels=plan.item_level_names[n_outer:],
        stacked=not plan.grouped_bar_level_names,
        bar_orientation=plan.bar_orientation,
        value_fmt=bar_value_format(plan),
        skip_data_with_only_zeroes=plan.skip_data_with_only_zeroes,
        color_bar_level=plan.color_bar_level,
        category=plan.color_category,
        positive_items=positive_items(plan),
        room=room,
    )
