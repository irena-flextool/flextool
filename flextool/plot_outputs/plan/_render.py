"""``build_figure_from_plan``: the fast path from a :class:`PlotPlan` to a matplotlib Figure."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from flextool.plot_outputs.fit_area import _file_xlabel, _file_ylabel, fit_to_area
from flextool.plot_outputs.plan._model import PlotPlan
from flextool.plot_outputs.plan._selectors import _select_bar_rows, _select_time_columns
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.figure import Figure



# ---------------------------------------------------------------------------
#  build_figure_from_plan  (the fast path)
# ---------------------------------------------------------------------------

def subplot_frames(plan: PlotPlan, spec_indices: list[int], processed_df: pd.DataFrame | None = None,
                   ) -> list[tuple[str | None, pd.DataFrame]]:
    """``(title, frame)`` of the subplots *spec_indices* of *plan* (positions in ``effective_plot_specs``), cut from
    *processed_df* (default: the plan's)."""
    if processed_df is None:
        processed_df = plan.processed_df
    frames: list[tuple[str | None, pd.DataFrame]] = []
    for idx in spec_indices:
        title, selector = plan.effective_plot_specs[idx]
        if plan.chart_type == 'bar':
            # selector may be a dict with 'rows'/'cols' keys (new format)
            # or a plain list of row labels (old format, backward compat)
            if isinstance(selector, dict):
                df_sub = _select_bar_rows(processed_df, selector.get('rows', []))
                col_sel = selector.get('cols')
                if col_sel:
                    df_sub = _select_time_columns(df_sub, col_sel)
            else:
                df_sub = _select_bar_rows(processed_df, selector)
        else:
            df_sub = _select_time_columns(processed_df, selector)
        if plan.joined_members:
            df_sub = df_sub.droplevel(0, axis=1)
        frames.append((title, df_sub))
    return frames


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

    For time-series plans whose *processed_df* covers the full timeline,
    pass *plot_rows* ``(start, start + duration)`` to display a sub-range.
    *area* (the ``(width, height)`` available on screen, in inches) lets the
    figure use fewer subplot columns, a narrower drawing area and a shorter
    free vertical length than configured (:func:`fit_to_area`; page the plan
    with :func:`page_to_area` first).
    """
    from flextool.plot_outputs.subplot_helpers import LineLayoutParams, BarLayoutParams

    if file_index >= plan.total_file_count or file_index < 0:
        return None
    subplots_per_row, drawing_width, free_height = fit_to_area(plan, file_index, *(area or (None, None)))

    # For time-series plans, slice to the requested window.
    # When slicing, use pre-computed global y-ranges so the axis stays stable.
    # Skip slicing when the range covers the full data (nothing to slice).
    processed_df = plan.processed_df
    time_vals = plan.time_index_values
    period_labels = plan.period_labels
    use_global_y_ranges = False
    # The time axis spans the rows of the window that hold data (a window reaching past the data's end does not
    # widen it).
    if plot_rows is not None and plan.chart_type != 'bar':
        start, end = plot_rows
        actually_slicing = start > 0 or end < len(processed_df)
        if actually_slicing:
            processed_df = processed_df.iloc[start:end]
            if time_vals is not None:
                time_vals = time_vals[start:end]
            if period_labels is not None:
                period_labels = period_labels[start:end]
        if plan.subplot_y_ranges:
            use_global_y_ranges = True

    batch_indices = plan.file_batches[file_index]
    effective_plots = subplot_frames(plan, batch_indices, processed_df)
    if not effective_plots:
        return None

    # The axis labels of this file (per-file labels when the units differ by file).
    xlabel = _file_xlabel(plan, file_index)
    ylabel = _file_ylabel(plan, file_index)
    # The figure title: per file when the files are the members of a joined plan.
    plot_title = plan.batch_titles[file_index] if plan.batch_titles else plan.plot_name

    # Reconstruct time_index
    time_index = None
    if time_vals is not None:
        time_index = pd.Index(time_vals)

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

    # Determine axis bounds — use global y-ranges when time-slicing.  Per-subplot bounds of a page keep the
    # subplots of the planned file the page came from.
    axis_bounds = plan.axis_bounds
    offset = plan.page_offsets[file_index] if plan.page_offsets else 0
    if offset and axis_bounds and len(axis_bounds) > 1:
        axis_bounds = list(axis_bounds[offset:]) + [None] * offset
    if use_global_y_ranges and plan.subplot_y_ranges:
        # Slice to match the current batch (batch_indices are global positions)
        axis_bounds = [
            plan.subplot_y_ranges[i]
            for i in batch_indices
            if i < len(plan.subplot_y_ranges)
        ]

    # Build the figure
    if plan.chart_type == 'lines':
        from flextool.plot_outputs.plot_lines import _build_lines_figure
        return _build_lines_figure(
            effective_plots, plot_title, plan.sub_levels,
            plan.item_level_names, time_index,
            subplots_per_row, plan.legend_position,
            xlabel, ylabel,
            axis_bounds, plan.axis_tick_format,
            plan.always_include_zero_in_axis,
            layout, plan.shared_color_map,
            period_labels=period_labels,
        )
    elif plan.chart_type == 'stack':
        from flextool.plot_outputs.plot_lines import _build_stack_figure
        return _build_stack_figure(
            effective_plots, plot_title, plan.sub_levels,
            plan.item_level_names, time_index,
            subplots_per_row, plan.legend_position,
            xlabel, ylabel,
            axis_bounds, plan.axis_tick_format,
            plan.always_include_zero_in_axis,
            layout, plan.shared_color_map,
            period_labels=period_labels,
            bars=plan.time_bars,
            category=plan.color_category,
        )
    elif plan.chart_type == 'bar':
        from flextool.plot_outputs.plot_bars import _build_bar_figure

        value_fmt = bar_value_format(plan)
        batch_title = (
            f"{plot_title} ({file_index + 1}/{plan.total_file_count})"
            if plan.total_file_count > 1 else plot_title
        )
        return _build_bar_figure(
            effective_plots, plan.processed_df.droplevel(0, axis=1) if plan.joined_members else plan.processed_df,
            batch_title, '',
            plan.stack_levels, plan.stack_level_names,
            plan.expand_axis_levels, plan.expand_axis_level_names,
            plan.sub_levels,
            plan.grouped_bar_levels, plan.grouped_bar_level_names,
            plan.legend_position, subplots_per_row,
            xlabel, ylabel,
            plan.bar_orientation, plan.base_bar_length,
            value_fmt,
            axis_bounds, plan.axis_tick_format,
            plan.always_include_zero_in_axis,
            layout, plan.shared_color_map,
            plan.skip_data_with_only_zeroes,
            color_bar_level=plan.color_bar_level,
            category=plan.color_category,
        )

    return None
