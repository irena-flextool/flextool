"""``_compute_time_plan``: the :class:`PlotPlan` of a time-series (lines or stack) chart."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from flextool.plot_outputs.plan._model import PlotPlan, _add_y_buffer, _extract_time_labels, _plan_axis_labels
from flextool.plot_outputs.plan._selectors import _encode_column_selector
import pandas as pd

if TYPE_CHECKING:
    from flextool.plot_outputs.config import PlotConfig


# ---------------------------------------------------------------------------
#  _compute_time_plan / _compute_bar_plan
# ---------------------------------------------------------------------------

def _compute_time_plan(
    df_fm: pd.DataFrame,
    effective_plot_name: str,
    cfg: 'PlotConfig',
    fm_stack_levels: list[int],
    fm_subplot_levels: list[int],
    fm_line_levels: list[int],
    axis_bounds,
    plot_rows: tuple[int, int],
    color_path: Path | None = None,
    axis_units=None,
) -> PlotPlan | None:
    """Compute a PlotPlan for a time-series (lines or stack) chart.

    *axis_units* (an :class:`~flextool.plot_outputs.unit_labels.AxisLabeler`) fills the unit tokens of the
    labels per subplot; without it the labels are filled for MWh nodes.

    Replicates the planning steps of build_line_figures() and
    build_stack_figures() without actually creating matplotlib Figures.
    """
    from flextool.plot_outputs.orchestrator import time_chunked
    from flextool.plot_outputs.plot_lines import (
        _build_effective_plots, _compute_line_layout, _make_file_batches,
        _get_column_items,
    )
    from flextool.plot_outputs.legend_helpers import build_shared_color_map
    from flextool.plot_outputs.color_template import (
        load_color_template,
        order_labels_by_template,
    )
    from flextool.plot_outputs.subplot_helpers import _extract_subplot_data

    # Determine chart sub-type
    is_stack = bool(fm_stack_levels)
    chart_type = 'stack' if is_stack else 'lines'
    item_levels = fm_stack_levels if is_stack else fm_line_levels

    # Convert level indices to level names
    if isinstance(df_fm.columns, pd.MultiIndex):
        item_level_names = [df_fm.columns.names[i] for i in item_levels]
    else:
        item_level_names = item_levels

    # Get x-axis index, and the period label per x-position when the
    # DataFrame has a ``period`` / ``solve_period`` MultiIndex level.
    # The secondary period tick row on the x-axis depends on this being
    # populated here and carried through the plan. Shared helper keeps
    # this in sync with the loader's reconstruction path.
    time_values, period_labels, max_period_label_len = _extract_time_labels(df_fm)

    # Determine max items
    default_max_items = 10
    max_items = (
        cfg.max_items_per_plot
        if cfg.max_items_per_plot is not None
        else default_max_items
    )

    # Build effective_plots with item splitting, tracking which sub-value
    # each chunk came from so we can reconstruct full df_fm column tuples
    # later (see _encode_column_selector).
    from flextool.plot_outputs.subplot_helpers import _get_unique_levels, _sort_subs
    if fm_subplot_levels:
        subs_for_iter = _sort_subs(_get_unique_levels(df_fm.columns, fm_subplot_levels), cfg.subplot_order)
    else:
        subs_for_iter = [None]
    effective_plots = []
    chunk_subs: list = []
    for sub in subs_for_iter:
        if sub is None:
            df_for_sub = df_fm
            per_sub_levels: list[int] = []
        else:
            df_for_sub = _extract_subplot_data(df_fm, sub, fm_subplot_levels)
            per_sub_levels = []  # already extracted; no further sub_levels inside
        per_sub_plots = _build_effective_plots(
            df_for_sub, per_sub_levels, item_level_names, max_items,
            subplots_by_magnitudes=cfg.subplots_by_magnitudes if not is_stack else False,
        )
        if sub is not None:
            base_title = (
                ' | '.join(str(v) for v in sub) if isinstance(sub, tuple)
                else str(sub)
            )
            retitled = []
            for t, d in per_sub_plots:
                if t is None:
                    retitled.append((base_title, d))
                elif str(t).startswith('None'):
                    # chunk indicator appended after a base title of None
                    retitled.append((base_title + str(t)[len('None'):], d))
                else:
                    retitled.append((t, d))
            per_sub_plots = retitled
        effective_plots.extend(per_sub_plots)
        chunk_subs.extend([sub] * len(per_sub_plots))
    if not effective_plots:
        return None

    # Build shared color map. When the colored (legend) series IS the
    # scenario dim — comparison plots with scenario_rule 'l'/'s' — color it
    # from the project's scenarios section instead of the entity/category
    # hint (which describes a different, non-legend dim here).
    shared_color_map = None
    use_scenario = (
        len(item_level_names) == 1 and str(item_level_names[0]) == 'scenario'
    )
    if (cfg.legend == 'shared' or cfg.color_category or cfg.color_entity_class
            or use_scenario) and item_level_names:
        cat = None if use_scenario else cfg.color_category
        ent = None if use_scenario else cfg.color_entity_class
        all_labels: list[str] = []
        for _, df_sub in effective_plots:
            for item in _get_column_items(df_sub, item_level_names):
                label = str(item)
                if label not in all_labels:
                    all_labels.append(label)
        template = load_color_template(color_path)
        # Listed labels first in file order; unlisted appended alphabetically.
        all_labels = order_labels_by_template(
            all_labels, template,
            category=cat, entity_class=ent, scenario=use_scenario,
        )
        shared_color_map = build_shared_color_map(
            all_labels, color_template=template,
            category=cat, entity_class=ent, scenario=use_scenario,
        )

    # Compute layout
    layout = _compute_line_layout(
        effective_plots, item_level_names,
        cfg.legend, cfg.subplots_per_row,
        6,  # base_width_per_col default
        cfg.base_length,
        cfg.axis_tick_format,
    )

    # Split into file batches
    file_batches_raw = _make_file_batches(
        effective_plots, cfg.max_subplots_per_file, None, '', effective_plot_name,
    )
    total_file_count = len(file_batches_raw)

    # Encode effective_plot_specs and build batch index lists. Pass the
    # per-chunk sub-value so the encoder can reinsert dropped sub-levels
    # and produce full df_fm column tuples.
    effective_plot_specs: list[tuple[str | None, list]] = []
    for (title, df_sub), chunk_sub in zip(effective_plots, chunk_subs):
        selector = _encode_column_selector(
            df_sub, df_fm, fm_subplot_levels, chunk_sub,
        )
        effective_plot_specs.append((title, selector))

    file_batches: list[list[int]] = []
    # _make_file_batches returns [(batch_list, filepath), ...]
    # We need to map each batch's items back to effective_plot indices.
    offset = 0
    for batch, _filepath in file_batches_raw:
        batch_size = len(batch)
        file_batches.append(list(range(offset, offset + batch_size)))
        offset += batch_size

    labels = _plan_axis_labels(cfg, axis_units, effective_plots, chunk_subs, file_batches,
                               [df_fm.columns.names[i] for i in fm_subplot_levels]
                               if isinstance(df_fm.columns, pd.MultiIndex) else [])

    # Compute per-subplot global y-axis ranges from full time series.
    # For stacked charts the visual ceiling is the column-wise stacked
    # sum (positives stack up, negatives stack down), not the per-series
    # max — using the per-series max here clips peaks when multiple
    # series are non-zero at the same timestep.
    include_zero = cfg.always_include_zero_in_axis
    subplot_y_ranges: list[tuple[float, float]] = []
    for _title, df_sub in effective_plots:
        lo, hi = 0.0, 0.0
        if isinstance(df_sub, pd.Series):
            vals = df_sub.dropna()
            if len(vals):
                lo, hi = float(vals.min()), float(vals.max())
        elif isinstance(df_sub, pd.DataFrame):
            num = df_sub.select_dtypes(include='number')
            if not num.empty:
                if is_stack:
                    pos_stack = num.clip(lower=0).sum(axis=1)
                    neg_stack = num.clip(upper=0).sum(axis=1)
                    lo, hi = float(neg_stack.min()), float(pos_stack.max())
                else:
                    lo, hi = float(num.min().min()), float(num.max().max())
        if include_zero:
            lo = min(lo, 0.0)
            hi = max(hi, 0.0)
        subplot_y_ranges.append(_add_y_buffer(lo, hi))

    # Serialize layout
    layout_params = {
        'value_label_width': layout.value_label_width,
        'legend_width': layout.legend_width,
        'base_width': layout.base_width,
        'subplot_height': layout.subplot_height,
    }

    return PlotPlan(
        chart_type=chart_type,
        plot_name=effective_plot_name,
        total_file_count=total_file_count,
        processed_df=df_fm,
        effective_plot_specs=effective_plot_specs,
        file_batches=file_batches,
        shared_color_map=shared_color_map,
        color_category=cfg.color_category,
        color_entity_class=cfg.color_entity_class,
        axis_bounds=axis_bounds,
        layout_type='line',
        layout_params=layout_params,
        sub_levels=fm_subplot_levels,
        item_level_names=item_level_names,
        time_index_values=time_values,
        period_labels=period_labels,
        max_period_label_len=max_period_label_len,
        subplots_per_row=cfg.subplots_per_row,
        legend_position=cfg.legend,
        **labels,
        axis_tick_format=cfg.axis_tick_format,
        always_include_zero_in_axis=cfg.always_include_zero_in_axis,
        subplot_y_ranges=subplot_y_ranges,
        time_bars=is_stack and time_chunked(cfg),
        fixed_layout=cfg.fixed_layout,
    )
