"""
Plot Outputs Orchestrator
=========================

Entry point for the plot_outputs module.

plot_dict_of_dataframes() — public entry point
  - Parses settings into PlotConfig
  - Applies dimension rules (sum, average, chunk-average, stack, unstack)
  - Splits data into per-file chunks via _plan_file_splits()
  - Dispatches to plot_lines or plot_bars

prepare_plot_data() — public, returns Figures without saving
  - Processes one DataFrame + PlotConfig through dimension rules
  - Dispatches to build_*_figures() functions
  - Returns list of (filename_stem, Figure) pairs
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import logging
from flextool import project_paths
from flextool.common_utils.viewer_failures import ViewerFailures
from flextool.plot_outputs.format_helpers import (
    generate_split_filename, split_into_chunks, _chunk_average_df, _break_positions,
    file_member_period,
    has_timeline_breaks,
    insert_timeline_breaks,
    write_plot_data_csv,
)
from flextool.plot_outputs.config import (
    PLOT_FIELD_NAMES, REMOVED_RESULT_TABLES, PlotConfig, _is_single_config, default_axis_label_for, flatten_new_format,
)
from flextool.plot_outputs.unit_labels import AxisLabeler, fill_default
from flextool.plot_outputs.axis_helpers import _normalize_axis_bounds
from flextool.plot_outputs.plot_bars import build_bar_figures
from flextool.plot_outputs.plot_lines import build_line_figures, build_stack_figures
from flextool.plot_outputs.color_template import load_color_template, plot_settings_write_plot_data

logger = logging.getLogger(__name__)
logging.getLogger('matplotlib.category').disabled = True
matplotlib.rcParams['axes.spines.top'] = False
matplotlib.rcParams['axes.spines.right'] = False


def _plan_file_splits(
    all_subs: list,
    all_items: list,
    subplot_levels: list[int],
    max_items_per_plot: int,
    max_subplots_per_file: int,
) -> list:
    """Plan how to split data into files.

    With subplot_levels: returns a list of file_chunks, each a list of
    (sub, item_chunk) pairs (one pair per effective subplot in that file).

    Without subplot_levels: returns a list of item_chunks, one per file.
    """
    needs_item_split = len(all_items) > max_items_per_plot
    item_chunks = (
        list(split_into_chunks(all_items, max_items_per_plot))
        if needs_item_split else [all_items]
    )

    if subplot_levels:
        # Combine all (sub, item_chunk) pairs, then split into files
        effective = [(sub, ic) for sub in all_subs for ic in item_chunks]
        if len(effective) > max_subplots_per_file:
            return list(split_into_chunks(effective, max_subplots_per_file))
        return [effective]
    else:
        # Each item_chunk becomes its own file
        return item_chunks


def _extract_period_weights(results_dict: dict):
    """Pull years_represented weights out of results_dict if present.

    Returns a Series (period → weight) when the frame has a single column,
    or a DataFrame (period × scenario) when the frame carries scenario in
    its column MultiIndex.  Returns None when the key is absent or empty.
    """
    df = results_dict.get('years_represented__d')
    if df is None or df.empty:
        return None
    # Drop the 'scenario' level on the row index if present (per-scenario parquets).
    if isinstance(df.index, pd.MultiIndex) and 'scenario' in df.index.names:
        df = df.droplevel('scenario')
    if isinstance(df.columns, pd.MultiIndex) and 'scenario' in df.columns.names:
        # Collapse the inner 'years_represented' level; keep scenario as cols.
        other_levels = [n for n in df.columns.names if n != 'scenario']
        wide = df.droplevel(other_levels, axis=1) if other_levels else df
        # Deduplicate identical scenario columns from any extra row-level leftovers.
        wide = wide.loc[:, ~wide.columns.duplicated()]
        return wide
    if df.shape[1] == 1:
        return df.iloc[:, 0]
    return df


def _weight_rows_by_period(df: pd.DataFrame, period_weights, period_level: int) -> pd.DataFrame:
    """Multiply each row of df by its period weight.

    ``period_weights`` is either a Series (period → weight) or a DataFrame
    (index=period, columns=scenario).  When ``df`` has a 'scenario' column
    MultiIndex level, a DataFrame of weights is applied per-scenario column;
    otherwise a single Series (or first column of a DataFrame) is broadcast
    across all columns.
    """
    if period_weights is None:
        return df
    period_vals = df.index.get_level_values(period_level)
    col_is_multi = isinstance(df.columns, pd.MultiIndex)
    if isinstance(period_weights, pd.DataFrame):
        if col_is_multi and 'scenario' in df.columns.names:
            scens = df.columns.get_level_values('scenario')
            # Aligned weight matrix: rows match df.index via period lookup, columns match df.columns.
            weight_rows = period_weights.reindex(period_vals)
            weight_rows = weight_rows.reindex(columns=scens)
            weight_rows.index = df.index
            weight_rows.columns = df.columns
            return df * weight_rows
        # No scenario column level — take the first (or only) weight column.
        w_series = period_weights.iloc[:, 0]
    else:
        w_series = period_weights
    w_aligned = w_series.reindex(period_vals)
    w_aligned.index = df.index
    return df.mul(w_aligned, axis=0)


def _divide_by_period_weights(df: pd.DataFrame, period_weights, periods) -> pd.DataFrame:
    """The 'z' average: the weighted sum *df* divided by the summed weights of *periods*.

    With weights per scenario (a DataFrame) and a 'scenario' column level in *df*, each scenario is divided by
    the sum of its own weights; otherwise by one sum (the first weight column, or the number of periods without
    weights).  A zero sum leaves the values as they are.
    """
    if isinstance(period_weights, pd.DataFrame) and 'scenario' in df.columns.names:
        sums = period_weights.reindex(periods).sum()
        denom = sums.reindex(df.columns.get_level_values('scenario')).to_numpy(dtype=float)
        return df / np.where(denom == 0, 1.0, denom)
    if period_weights is None:
        denom = float(len(periods))
    else:
        w = period_weights.iloc[:, 0] if isinstance(period_weights, pd.DataFrame) else period_weights
        denom = float(w.reindex(periods).sum())
    return df / denom if denom != 0 else df


def time_chunked(cfg: PlotConfig) -> bool:
    """True when the plot averages its time rows ('i') over chunks of ``time_average_duration`` steps (the
    weekly 'w' variants).  Their stacks are drawn as bars, one per chunk (an area over a block of one chunk would
    have no width)."""
    dims = cfg.map_dimensions_for_plots
    return bool(cfg.time_average_duration) and len(dims) >= 2 and 'i' in (dims[1] or '')


def timeline_gap_rows(cfg: PlotConfig) -> int:
    """The number of empty rows put before each timeline break of the plot (:func:`insert_timeline_breaks`).

    A chunk-averaged plot (:func:`time_chunked`) gets one: its chunks restart at every break, so one empty row
    keeps a line from joining two time blocks and leaves one bar's width between their bars.  Other time plots
    get three.
    """
    return 1 if time_chunked(cfg) else 3


def rows_window(cfg: PlotConfig, plot_rows: tuple[int, int] | None) -> tuple[int, int] | None:
    """*plot_rows* when the plot's time rows are cut to that window, else ``None``.

    Only a time chart without 'i' rows and without ``full_timeline`` is cut; the others draw all their rows
    (chunk averages, the full timeline).
    """
    dims = cfg.map_dimensions_for_plots
    rules = (dims[1] or '') if len(dims) >= 2 else ''
    if 't' in rules and 'i' not in rules and not cfg.full_timeline:
        return plot_rows
    return None


def _block_starts(df: pd.DataFrame, break_times: pd.MultiIndex | None):
    """Row positions of *df* where a time block starts (see :func:`format_helpers._break_positions`)."""
    if not has_timeline_breaks(break_times):
        return ()
    return _break_positions(df, break_times)


def _apply_dimension_rules(
    df_orig: pd.DataFrame,
    cfg: PlotConfig,
    plot_rows: tuple[int, int],
    period_weights=None,
    break_times: pd.MultiIndex | None = None,
) -> tuple[pd.DataFrame, str, str, list[str], list[str]] | None:
    """Apply dimension rules from PlotConfig to a DataFrame.

    ``period_weights`` provides the per-period years_represented values used
    by the 'y' (weighted sum) and 'z' (weighted average) rules.  May be None
    when the run carries no years_represented — every period then represents
    one year (the model default), i.e. unit weights: 'y' is a plain sum and
    'z' a plain mean.  This is a valid configuration, not a degradation, so
    no warning is emitted.

    ``break_times``: the ``(period, time)`` steps where a time block starts; the chunk averages of
    ``time_average_duration`` restart there (:func:`format_helpers._chunk_average_df`).

    Returns (df, rules, chart_type, summed_dimensions, averaged_dimensions)
    or None if config is invalid / should be skipped.
    """
    map_dims = cfg.map_dimensions_for_plots
    if not map_dims or len(map_dims) < 2:
        return None
    index_types, rules = map_dims[0], map_dims[1]
    if not rules:
        return None
    rules = rules.replace('_', '')

    if index_types is None:
        return None
    parts = index_types.split('_')
    if len(parts) == 2:
        df_index_levels, df_columns_levels = parts
    else:
        raise ValueError(
            'map_dimensions_for_plots first element should '
            'contain one underscore to separate row and column index indicators'
        )

    chart_type = 'time' if 't' in rules or 'i' in rules else 'bar'
    window = rows_window(cfg, plot_rows)
    df = df_orig.iloc[window[0]:window[1]].copy() if window is not None else df_orig.copy()

    # Normalise to always-MultiIndex at entry to simplify downstream handling
    if not isinstance(df.index, pd.MultiIndex):
        df.index = pd.MultiIndex.from_arrays([df.index], names=[df.index.name])
    if not isinstance(df.columns, pd.MultiIndex):
        df.columns = pd.MultiIndex.from_arrays([df.columns], names=[df.columns.name])

    nr_row_levels = df.index.nlevels
    nr_col_levels = df.columns.nlevels
    if len(rules) != nr_row_levels + nr_col_levels:
        raise ValueError(
            f"Number of plot_type rules different from the number of index + "
            f"column levels in the dataframe. {cfg.plot_name}"
        )
    if len(df_columns_levels) != nr_col_levels:
        logging.warning(
            "Plot config '%s': map_dimensions_for_plots column part has %d "
            "levels but DataFrame has %d column levels — skipping",
            cfg.plot_name, len(df_columns_levels), nr_col_levels,
        )
        return None

    levels_to_sort = [i for i, c in enumerate(df_columns_levels) if c in ('e', 'g')]
    if levels_to_sort:
        df = df.sort_index(axis=1, level=levels_to_sort, sort_remaining=False)

    # Track which dimensions were summed/averaged for plot title
    summed_dimensions: list[str] = []
    averaged_dimensions: list[str] = []

    # 'y' = period-weighted sum, 'z' = period-weighted average.  Both
    # pre-multiply rows by years_represented[period] before the collapse;
    # 'z' additionally divides by the sum of weights after the collapse.
    # Only supported when the row level being collapsed is named 'period'.
    weight_row_levels = [i for i, c in enumerate(rules[:nr_row_levels]) if c in ('y', 'z')]
    mean_weight_level = None  # for post-collapse division (z only)
    periods_for_denom = None
    if weight_row_levels:
        valid_levels = [i for i in weight_row_levels if df.index.names[i] == 'period']
        invalid = [i for i in weight_row_levels if i not in valid_levels]
        for i in invalid:
            # Benign: 'y'/'z' weight by years_represented[period] — when
            # the row level being collapsed isn't actually 'period' (e.g.
            # the data has already been aggregated to a single row named
            # 'sum', or the producer emitted a different row label), the
            # function falls back to an unweighted sum, which is the
            # right behaviour for non-period dimensions anyway.  Logged
            # at DEBUG to keep the user-facing output quiet — the
            # fallback is correct, not an error.
            logger.debug(
                "Plot config '%s': rule '%s' only applies to the 'period' "
                "row level, got '%s' — falling back to unweighted.",
                cfg.plot_name, rules[i], df.index.names[i],
            )
        if valid_levels:
            # Missing years_represented means every period represents one
            # year (the model default) — all weights are 1.0, a valid choice
            # rather than a degradation.  The weight helpers already treat
            # period_weights=None as unit weights, so 'y' collapses to a
            # plain sum and 'z' to a plain mean (sum / number of periods);
            # no special-case and no warning are needed.
            period_level = valid_levels[0]
            periods_for_denom = df.index.get_level_values(period_level).unique()
            df = _weight_rows_by_period(df, period_weights, period_level)
            if rules[period_level] == 'z':
                mean_weight_level = period_level
        # Rewrite 'y'/'z' to 'm' so the existing sum branch collapses them.
        for i in weight_row_levels:
            rules = rules[:i] + 'm' + rules[i + 1:]

    # In a time chart an all-empty sum stays empty (NaN, drawn as a gap); a bar chart draws an empty value as
    # no bar either way (its frames are zero-filled later), so its sums keep pandas' 0.
    min_count = 1 if chart_type == 'time' else 0

    # Sum row levels marked 'm' (includes 'y'/'z' rewritten above)
    sum_row_levels = [i for i, char in enumerate(rules[:nr_row_levels]) if char == 'm']
    if sum_row_levels:
        # A plain 'm' over a one-member level (e.g. the single 'horizon' row) changes nothing, so the title does not
        # call it summed; a 'y'/'z' level is named even with one period, since it is weighted by the years.
        summed_dimensions.extend(df.index.names[i] for i in sum_row_levels
                                 if i in weight_row_levels or df.index.get_level_values(i).nunique() > 1)
        keep_levels = [i for i in range(nr_row_levels) if i not in sum_row_levels]
        if len(keep_levels) > 0:
            df = df.groupby(level=keep_levels).sum(min_count=min_count)
            for i in sum_row_levels:
                rules = rules[:i] + rules[i + 1:]
        else:
            df = df.sum(axis=0, min_count=min_count).to_frame().T
            df.index = ['']
            df.index.name = 'sum'

    # For 'z': divide the (weighted) sum by the total weight → weighted average.
    if mean_weight_level is not None:
        df = _divide_by_period_weights(df, period_weights, periods_for_denom)

    # Sum column levels marked 'm'
    nr_column_levels = df.columns.nlevels
    sum_column_levels = [i for i, char in enumerate(rules[df.index.nlevels:]) if char == 'm']
    if sum_column_levels:
        summed_dimensions.extend(df.columns.names[i] for i in sum_column_levels)
        keep_levels = [i for i in range(nr_column_levels) if i not in sum_column_levels]
        if len(keep_levels) > 0:
            df = df.T.groupby(level=keep_levels).sum(min_count=min_count).T
            for i in sum_column_levels:
                rules = rules[:i + df.index.nlevels] + rules[i + 1 + df.index.nlevels:]
        else:
            df = df.sum(axis=1, min_count=min_count).to_frame()
            df.columns = ['']
            df.columns.name = 'sum'

    nr_row_levels = df.index.nlevels
    nr_column_levels = df.columns.nlevels

    # Average row levels marked 'a'
    mean_row_levels = [i for i, char in enumerate(rules[:nr_row_levels]) if char == 'a']
    if mean_row_levels:
        averaged_dimensions.extend(df.index.names[i] for i in mean_row_levels)
        keep_levels = [i for i in range(nr_row_levels) if i not in mean_row_levels]
        if len(keep_levels) > 0:
            df = df.groupby(level=keep_levels).mean()
            for i in mean_row_levels:
                rules = rules[:i] + rules[i + 1:]
        else:
            df = df.mean(axis=0).to_frame().T
            df.index = ['']
            df.index.name = 'mean'

    # Average column levels marked 'a'
    mean_column_levels = [i for i, char in enumerate(rules[nr_row_levels:]) if char == 'a']
    if mean_column_levels:
        averaged_dimensions.extend(df.columns.names[i] for i in mean_column_levels)
        keep_levels = [i for i in range(nr_column_levels) if i not in mean_column_levels]
        if len(keep_levels) > 1:
            df = df.T.groupby(level=keep_levels).mean().T
            for i in mean_column_levels:
                rules = rules[:i + df.index.nlevels] + rules[i + 1 + df.index.nlevels:]
        else:
            df = df.mean(axis=1).to_frame()
            df.columns = ['']
            df.columns.name = 'mean'

    nr_row_levels = df.index.nlevels
    nr_column_levels = df.columns.nlevels

    # Chunk-average 'i' row levels if time_average_duration is set
    i_positions = [pos for pos, char in enumerate(rules[:nr_row_levels]) if char == 'i']
    if i_positions and cfg.time_average_duration:
        i_pos = i_positions[0]
        chunk_size = int(cfg.time_average_duration)
        other_levels = [lv for lv in range(nr_row_levels) if lv != i_pos]
        if other_levels and nr_row_levels > 1:
            chunk_parts = []
            group_level = other_levels[0] if len(other_levels) == 1 else other_levels
            for group_key, group_df in df.groupby(level=group_level):
                flat = group_df.droplevel(other_levels)
                averaged = _chunk_average_df(flat, chunk_size, _block_starts(group_df, break_times))
                if not isinstance(group_key, tuple):
                    group_key = (group_key,)
                new_tuples = []
                for idx_val in averaged.index:
                    row = [None] * nr_row_levels
                    row[i_pos] = idx_val
                    for j, lv in enumerate(other_levels):
                        row[lv] = group_key[j]
                    new_tuples.append(tuple(row))
                averaged.index = pd.MultiIndex.from_tuples(
                    new_tuples, names=df.index.names
                )
                chunk_parts.append(averaged)
            df = pd.concat(chunk_parts)
        else:
            df = _chunk_average_df(df, chunk_size, _block_starts(df, break_times))

    if df.empty or len(df) == 0:
        return None

    # Track level names before rearrangement to rebuild rules after stack/unstack
    level_names_before = list(df.index.names) + list(df.columns.names)
    name_to_rule = dict(zip(level_names_before, rules))

    # Sentinel marker for the spurious column level introduced by
    # ``to_frame()`` when ``stack`` / ``unstack`` collapses to a Series.
    # We tag the level name and drop the level once a real col level
    # appears alongside (i.e. once an unstack adds one).  See the
    # block after the unstack below.
    _SPURIOUS_COL = '__flextool_spurious_col__'

    # Move bar/line levels from columns to index (batch to avoid Cartesian product)
    nr_row = df.index.nlevels
    col_levels_to_stack = [i - nr_row for i, c in enumerate(rules)
                           if c in ('b', 't', 'i') and i >= nr_row]
    if col_levels_to_stack:
        df = df.stack(col_levels_to_stack, future_stack=True)
        if isinstance(df, pd.Series):
            # Stacking the only column level collapses to a Series.
            # ``to_frame()`` brings it back to a DataFrame but with a
            # default-named placeholder column level — tag it so we can
            # drop it later if a real col level is added by the unstack
            # below.  Without this, the placeholder lingers and breaks
            # the rules-string-vs-level-count invariant downstream
            # (configs like ``[d_s, s_b]`` end up with a "phantom"
            # extra col level that prevents stacks from rendering).
            df = df.to_frame().rename_axis(columns=_SPURIOUS_COL)

    # Rebuild rules to match level order after stacking
    level_names_mid = list(df.index.names) + list(df.columns.names)
    if (len(set(level_names_before)) == len(level_names_before)
            and all(n is not None for n in level_names_before)):
        try:
            rules = ''.join(name_to_rule[n] for n in level_names_mid)
        except KeyError:
            pass

    # Move column-type levels from row index to columns (batch to avoid Cartesian product)
    row_levels_to_unstack = [i for i, c in enumerate(rules[:df.index.nlevels])
                             if c in ('u', 'g', 's', 'l', 'e', 'f')]
    if row_levels_to_unstack:
        df = df.unstack(row_levels_to_unstack)
        if isinstance(df, pd.Series):
            df = df.to_frame().rename_axis(columns=_SPURIOUS_COL)

    # Drop the spurious col level introduced by the stack step's ``to_frame()``
    # — but only if a real col level was added alongside (otherwise the
    # data has no col index at all and we'd leave it as 0-level, which
    # ``rebuild rules`` and the figure builder don't expect).
    spurious_cols = [
        i for i, name in enumerate(df.columns.names) if name == _SPURIOUS_COL
    ]
    if spurious_cols and df.columns.nlevels > len(spurious_cols):
        for i in reversed(spurious_cols):
            df = df.droplevel(i, axis=1)

    # The stack/unstack pair above fabricates rows/columns for every
    # combination of the stacked levels' unique values, including
    # (unit, source) — or analogous entity-pair — combos that did not
    # exist in the input parquet. Those phantom cells arrive as all-NaN
    # rows / columns. Drop them so pagination, drawing, and the
    # skip_data_with_only_zeroes flag see only the real combinations.
    # This is a no-op for already-dense data.  Only a stack makes phantom
    # rows: in a time chart whose rows are the input's own rows, an all-empty
    # row is a time step without results and is kept, so it is drawn as a gap
    # (dropping it would join the line across it).
    if chart_type == 'time' and not col_levels_to_stack:
        df = df.dropna(how='all', axis=1)
    else:
        df = df.dropna(how='all', axis=0).dropna(how='all', axis=1)

    # Rebuild rules to match actual level order after stack/unstack
    level_names_after = list(df.index.names) + list(df.columns.names)
    if (len(set(level_names_before)) == len(level_names_before)
            and all(n is not None for n in level_names_before)):
        try:
            rules = ''.join(name_to_rule[n] for n in level_names_after)
        except KeyError:
            pass  # names changed unexpectedly, keep original rules

    # Drop any remaining 'm'/'a' row levels
    sum_mean_row_levels = [i for i, char in enumerate(rules[:df.index.nlevels])
                           if char in ('m', 'a')]
    if df.index.nlevels - len(sum_mean_row_levels) > 0:
        for i in reversed(sum_mean_row_levels):
            df = df.droplevel(i)
            rules = rules[:i] + rules[i + 1:]

    # Drop any remaining 'm'/'a' column levels
    sum_mean_column_levels = [i for i, char in enumerate(rules[df.index.nlevels:])
                              if char in ('m', 'a')]
    if df.columns.nlevels - len(sum_mean_column_levels) > 0:
        for i in reversed(sum_mean_column_levels):
            df = df.droplevel(i, axis=1)
            rules = rules[:i + df.index.nlevels] + rules[i + 1 + df.index.nlevels:]

    return df, rules, chart_type, summed_dimensions, averaged_dimensions


def _resolve_shared_axis_bounds(
    df: pd.DataFrame,
    axis_bounds,
    stack_levels: list[int],
    subplot_levels: list[int],
    always_include_zero: bool,
):
    """Resolve 'shared' axis_bounds to actual min/max tuple list.

    For stacked charts the visible bar/area height at each x is the
    sum over stack_levels only. Other remaining column levels
    (expand_axis, grouped_bars, file_levels, scenario in comparison
    mode) correspond to distinct bars/series, not stack components, so
    they must be grouped by — not summed across — when computing the
    stacked max. Collapsing them with sum(axis=1) would inflate the
    bound by their cardinality.
    """
    if axis_bounds != 'shared':
        return axis_bounds
    numeric_df = df.select_dtypes(include='number')
    if numeric_df.empty:
        return None

    def _stack_extremes(frame: pd.DataFrame) -> tuple[float, float]:
        """Max of stacked positives and min of stacked negatives."""
        if isinstance(frame.columns, pd.MultiIndex):
            stack_names = [frame.columns.names[i] for i in stack_in_frame]
            non_stack = [n for n in frame.columns.names if n not in stack_names]
            if non_stack:
                pos = frame.clip(lower=0).T.groupby(level=non_stack).sum().T
                neg = frame.clip(upper=0).T.groupby(level=non_stack).sum().T
            else:
                pos = frame.clip(lower=0).sum(axis=1).to_frame()
                neg = frame.clip(upper=0).sum(axis=1).to_frame()
        else:
            # One column level left (the subplot level taken out): every column is a part of the stack.
            pos = frame.clip(lower=0).sum(axis=1).to_frame()
            neg = frame.clip(upper=0).sum(axis=1).to_frame()
        return float(pos.max().max()), float(neg.min().min())

    if stack_levels and subplot_levels:
        global_max = float('-inf')
        global_min = float('inf')
        # Translate stack_levels (positions in numeric_df.columns) to the
        # corresponding positions in sub_df.columns after xs removed the
        # subplot level. Positions above the subplot shift down by one.
        sub_pos = subplot_levels[0]
        stack_in_frame = [
            (i - 1) if i > sub_pos else i
            for i in stack_levels
            if i != sub_pos
        ]
        for sub_val in (
            numeric_df.columns.get_level_values(subplot_levels[0]).unique()
            if len(subplot_levels) == 1
            else [None]
        ):
            if sub_val is not None:
                try:
                    sub_df = numeric_df.xs(sub_val, level=subplot_levels[0], axis=1)
                except KeyError:
                    continue
            else:
                sub_df = numeric_df
            if isinstance(sub_df, pd.Series):
                sub_df = sub_df.to_frame()
            pos_max, neg_min = _stack_extremes(sub_df)
            global_max = max(global_max, pos_max)
            global_min = min(global_min, neg_min)
    elif stack_levels:
        stack_in_frame = list(stack_levels)
        global_max, global_min = _stack_extremes(numeric_df)
    else:
        global_min = float(numeric_df.min().min())
        global_max = float(numeric_df.max().max())
    if always_include_zero:
        global_min = min(global_min, 0.0)
        global_max = max(global_max, 0.0)
    return [(global_min, global_max)]


def _process_file_member(
    df: pd.DataFrame,
    file_member,
    file_levels: list[int],
    plot_title: str,
    grouped_bar_levels: list[int],
    stack_levels: list[int],
    expand_axis_levels: list[int],
    subplot_levels: list[int],
    line_levels: list[int],
) -> tuple[pd.DataFrame, str, str | None, list[int], list[int], list[int], list[int], list[int]] | None:
    """Filter df to a file member and shift level indices.

    Returns (df_fm, effective_plot_name, member_str,
             fm_grouped_bar_levels, fm_stack_levels, fm_expand_axis_levels,
             fm_subplot_levels, fm_line_levels)
    or None if the filtered df is empty.
    """
    if file_member is not None:
        df_fm = df.copy()
        if len(file_levels) == 1:
            level_name = df.columns.names[file_levels[0]]
            mask = df_fm.columns.get_level_values(level_name) == file_member
            df_fm = df_fm.loc[:, mask]
            df_fm = df_fm.droplevel(file_levels[0], axis=1)
        else:
            col_frame = df_fm.columns.to_frame().iloc[:, file_levels]
            mask = col_frame.apply(tuple, axis=1) == file_member
            df_fm = df_fm.loc[:, mask.values]
            for lvl in sorted(file_levels, reverse=True):
                df_fm = df_fm.droplevel(lvl, axis=1)

        if not isinstance(df_fm.columns, pd.MultiIndex):
            df_fm.columns = pd.MultiIndex.from_arrays(
                [df_fm.columns], names=[df_fm.columns.name]
            )

        if df_fm.empty:
            return None

        member_str = (
            str(file_member) if not isinstance(file_member, tuple)
            else '_'.join(str(v) for v in file_member)
        )
        effective_plot_name = f'{plot_title} \u2014 {member_str}'

        def _shift(lvls):
            return [
                lvl - sum(1 for fl in file_levels if fl < lvl)
                for lvl in lvls
            ]
        fm_grouped_bar_levels = _shift(grouped_bar_levels)
        fm_stack_levels = _shift(stack_levels)
        fm_expand_axis_levels = _shift(expand_axis_levels)
        fm_subplot_levels = _shift(subplot_levels)
        fm_line_levels = _shift(line_levels)
    else:
        df_fm = df
        effective_plot_name = plot_title
        member_str = None
        fm_grouped_bar_levels = grouped_bar_levels
        fm_stack_levels = stack_levels
        fm_expand_axis_levels = expand_axis_levels
        fm_subplot_levels = subplot_levels
        fm_line_levels = line_levels

    return (df_fm, effective_plot_name, member_str,
            fm_grouped_bar_levels, fm_stack_levels, fm_expand_axis_levels,
            fm_subplot_levels, fm_line_levels)


def reattach_file_level_for_color(
    df_fm, file_member, file_level_names, entity_class,
):
    """Re-add the file-split level when a simple bar is colored by it.

    A ``f``-role entity (e.g. NodeGroup indicators — one file per node group)
    is dropped by ``_process_file_member`` before the bar renderer sees it,
    so all bars in a file would render in the default color. When
    ``entity_class`` resolves to a file level, re-attach the file member's
    value as a constant (innermost) column level so the simple-bar color
    machinery treats it like any surviving level: the whole file gets that
    group's color — same as a subplot. No-op otherwise.
    """
    if file_member is None or not entity_class or not file_level_names:
        return df_fm
    from flextool.plot_outputs.plan import resolve_color_bar_level
    if not resolve_color_bar_level(file_level_names, entity_class):
        return df_fm
    vals = list(file_member) if isinstance(file_member, tuple) else [file_member]
    if len(vals) != len(file_level_names):
        return df_fm
    cols = df_fm.columns
    if not isinstance(cols, pd.MultiIndex):
        cols = pd.MultiIndex.from_arrays([cols], names=[cols.name])
    arrays = [cols.get_level_values(i) for i in range(cols.nlevels)]
    names = list(cols.names)
    for nm, v in zip(file_level_names, vals):
        arrays.append([v] * len(df_fm.columns))
        names.append(nm)
    df_fm = df_fm.copy()
    df_fm.columns = pd.MultiIndex.from_arrays(arrays, names=names)
    return df_fm


def prepare_plot_data(
    df: pd.DataFrame,
    plot_config: PlotConfig,
    plot_name: str = '',
    plot_rows: tuple[int, int] = (0, 167),
    break_times: pd.MultiIndex | None = None,
    only_file_index: int | None = None,
    period_weights=None,
    color_path: Path | None = None,
    keep_plot_data: bool = False,
    result_key: str | None = None,
    unit_ctx=None,
) -> tuple[list[tuple[str, plt.Figure]], int]:
    """Process one result DataFrame through dimension rules and build Figures.

    Returns (figures, total_file_count) where figures is a list of
    (filename_stem, Figure) pairs -- one per file split.
    When only_file_index is None, figures has all file splits.
    When only_file_index is set, figures has at most 1 element.
    Figures are NOT saved or closed; the caller is responsible for that.
    With *keep_plot_data*, each Figure carries the data drawn into it as
    ``flextool_plot_batch`` (see :func:`format_helpers.write_plot_data_csv`).
    The unit tokens of the axis labels are filled for MWh, or per subplot from
    the nodes of *result_key*'s data when *unit_ctx* (a
    :class:`~flextool.process_outputs._output_meta.UnitContext`, or one per
    compared scenario) has a node in another unit
    (:mod:`flextool.plot_outputs.unit_labels`).
    """
    if df.empty:
        return [], 0

    cfg = plot_config
    labeler = AxisLabeler.build(result_key, unit_ctx, df, cfg)
    xlabel_cfg = cfg.xlabel if labeler is not None else fill_default(cfg.xlabel)
    ylabel_cfg = cfg.ylabel if labeler is not None else fill_default(cfg.ylabel)
    result_name = plot_name or cfg.plot_name or 'plot'
    axis_bounds = _normalize_axis_bounds(cfg.axis_bounds)

    # Load color template once so build_*_figures can apply template colors
    # consistently (matching what the plan package's _compute_*_plan path does).
    color_tmpl = load_color_template(color_path)
    color_category = cfg.color_category if cfg is not None else None
    color_entity_class = cfg.color_entity_class if cfg is not None else None

    dim_result = _apply_dimension_rules(df, cfg, plot_rows, period_weights=period_weights,
                                        break_times=break_times)
    if dim_result is None:
        return [], 0
    df_processed, rules, chart_type, summed_dimensions, averaged_dimensions = dim_result

    # Level indices for each plot role (in the column MultiIndex)
    col_rules = rules[df_processed.index.nlevels:]
    grouped_bar_levels = [i for i, c in enumerate(col_rules) if c == 'g']
    stack_levels = [i for i, c in enumerate(col_rules) if c == 's']
    expand_axis_levels = [i for i, c in enumerate(col_rules) if c == 'e']
    subplot_levels = [i for i, c in enumerate(col_rules) if c == 'u']
    line_levels = [i for i, c in enumerate(col_rules) if c == 'l']
    file_levels = [i for i, c in enumerate(col_rules) if c == 'f']

    # Build plot title with summed/averaged info
    plot_title = result_name
    if summed_dimensions:
        dim_str = "', '".join(str(d) for d in summed_dimensions)
        plot_title = f"{plot_title} ('{dim_str}' summed)"
    if averaged_dimensions:
        dim_str = "', '".join(str(d) for d in averaged_dimensions)
        plot_title = f"{plot_title} ('{dim_str}' averaged)"

    # Determine file-dimension members (outer split)
    if file_levels:
        if len(file_levels) == 1:
            all_file_members: list = (
                df_processed.columns.get_level_values(file_levels[0]).unique().tolist()
            )
        else:
            fm_df = (
                df_processed.columns.to_frame().iloc[:, file_levels].drop_duplicates()
            )
            all_file_members = [tuple(row) for row in fm_df.values]
    else:
        all_file_members = [None]

    # Resolve shared axis bounds
    axis_bounds = _resolve_shared_axis_bounds(
        df_processed, axis_bounds, stack_levels, subplot_levels,
        cfg.always_include_zero_in_axis,
    )

    figures: list[tuple[str, plt.Figure]] = []
    total_file_count = 0

    for file_member in all_file_members:
        fm_result = _process_file_member(
            df_processed, file_member, file_levels, plot_title,
            grouped_bar_levels, stack_levels, expand_axis_levels,
            subplot_levels, line_levels,
        )
        if fm_result is None:
            continue
        (df_fm, effective_plot_name, member_str,
         fm_grouped_bar_levels, fm_stack_levels, fm_expand_axis_levels,
         fm_subplot_levels, fm_line_levels) = fm_result
        fm_labeler = (labeler.for_file_member(
            file_member, [df_processed.columns.names[i] for i in file_levels])
            if labeler is not None else None)

        # Simple bar colored by the file-split entity: restore the file
        # member's value so the whole file gets that group's color.
        if chart_type == 'bar' and color_entity_class:
            file_level_names = [df_processed.columns.names[i] for i in file_levels]
            df_fm = reattach_file_level_for_color(
                df_fm, file_member, file_level_names, color_entity_class)

        # Drop all-zero columns and rows when skip_data_with_only_zeroes is enabled (solver noise is exactly 0)
        if cfg.skip_data_with_only_zeroes:
            df_fm = df_fm.loc[:, (df_fm.abs() > 0).any()]
            if chart_type == 'bar':
                df_fm = df_fm.loc[(df_fm.abs() > 0).any(axis=1)]
            if df_fm.empty:
                continue

        # Apply unit conversion multiplier
        if cfg.multiply_by is not None:
            df_fm = df_fm * cfg.multiply_by

        # Insert NaN rows at timeline breaks for visual gaps
        if chart_type == 'time' and has_timeline_breaks(break_times):
            file_level_names = [df_processed.columns.names[i] for i in file_levels]
            df_fm = insert_timeline_breaks(
                df_fm, break_times, gap_rows=timeline_gap_rows(cfg),
                period=file_member_period(file_member, file_level_names))

        # Determine max items
        default_max_items = 10
        max_items = cfg.max_items_per_plot if cfg.max_items_per_plot is not None else default_max_items

        if chart_type == 'bar':
            figs, count = build_bar_figures(
                df_fm, effective_plot_name, '',
                fm_stack_levels, fm_expand_axis_levels,
                fm_subplot_levels, fm_grouped_bar_levels,
                legend_position=cfg.legend,
                subplots_per_row=cfg.subplots_per_row,
                xlabel=xlabel_cfg, ylabel=ylabel_cfg,
                bar_orientation=cfg.bar_orientation,
                base_bar_length=cfg.base_length,
                value_label=cfg.value_label,
                axis_bounds=axis_bounds,
                axis_tick_format=cfg.axis_tick_format,
                always_include_zero_in_axis=cfg.always_include_zero_in_axis,
                max_items_per_plot=max_items,
                max_subplots_per_file=cfg.max_subplots_per_file,
                max_items_per_subplot_column=cfg.max_items_per_subplot_column,
                skip_data_with_only_zeroes=cfg.skip_data_with_only_zeroes,
                only_file_index=only_file_index,
                color_template=color_tmpl,
                category=color_category,
                entity_class=color_entity_class,
                keep_plot_data=keep_plot_data,
                axis_units=fm_labeler,
                subplot_order=cfg.subplot_order,
            )
            total_file_count += count
            figures.extend(figs)

        elif fm_subplot_levels or (cfg.subplots_by_magnitudes and not fm_stack_levels):
            if fm_stack_levels:
                figs, count = build_stack_figures(
                    df_fm, effective_plot_name, '',
                    fm_stack_levels, fm_subplot_levels,
                    subplots_per_row=cfg.subplots_per_row,
                    legend_position=cfg.legend,
                    xlabel=xlabel_cfg, ylabel=ylabel_cfg,
                    base_width_per_col=6, subplot_height=cfg.base_length,
                    axis_bounds=axis_bounds,
                    axis_tick_format=cfg.axis_tick_format,
                    always_include_zero_in_axis=cfg.always_include_zero_in_axis,
                    max_items_per_plot=max_items,
                    max_subplots_per_file=cfg.max_subplots_per_file,
                    only_file_index=only_file_index,
                    color_template=color_tmpl,
                    category=color_category,
                    entity_class=color_entity_class,
                    keep_plot_data=keep_plot_data,
                    axis_units=fm_labeler,
                    bars=time_chunked(cfg),
                    subplot_order=cfg.subplot_order,
                )
            else:
                figs, count = build_line_figures(
                    df_fm, effective_plot_name, '',
                    fm_subplot_levels, fm_line_levels,
                    subplots_per_row=cfg.subplots_per_row,
                    legend_position=cfg.legend,
                    xlabel=xlabel_cfg, ylabel=ylabel_cfg,
                    base_width_per_col=6, subplot_height=cfg.base_length,
                    axis_bounds=axis_bounds,
                    axis_tick_format=cfg.axis_tick_format,
                    always_include_zero_in_axis=cfg.always_include_zero_in_axis,
                    max_items_per_plot=max_items,
                    max_subplots_per_file=cfg.max_subplots_per_file,
                    subplots_by_magnitudes=cfg.subplots_by_magnitudes,
                    only_file_index=only_file_index,
                    color_template=color_tmpl,
                    category=color_category,
                    entity_class=color_entity_class,
                    keep_plot_data=keep_plot_data,
                    axis_units=fm_labeler,
                    subplot_order=cfg.subplot_order,
                )
            total_file_count += count
            figures.extend(figs)

        else:
            # TIME without subplots -- split items into files
            item_levels = fm_line_levels if fm_line_levels else fm_stack_levels
            if not item_levels:
                all_items = [None]
            elif len(item_levels) == 1:
                all_items = df_fm.columns.get_level_values(item_levels[0]).unique().tolist()
            else:
                item_level_names = [df_fm.columns.names[i] for i in item_levels]
                item_df = df_fm.columns.to_frame()[item_level_names].drop_duplicates()
                all_items = [tuple(row) for row in item_df.values]

            if not fm_subplot_levels:
                all_subs = [None]
            elif len(fm_subplot_levels) == 1:
                all_subs = df_fm.columns.get_level_values(fm_subplot_levels[0]).unique().tolist()
            else:
                sub_df = df_fm.columns.to_frame().iloc[:, fm_subplot_levels].drop_duplicates()
                all_subs = [tuple(row) for row in sub_df.values]

            needs_item_split = len(all_items) > max_items
            file_chunks = _plan_file_splits(
                all_subs, all_items, fm_subplot_levels,
                max_items, cfg.max_subplots_per_file,
            )
            total_file_count += len(file_chunks)
            for file_idx, item_chunk in enumerate(file_chunks, start=1):
                if only_file_index is not None and (file_idx - 1) != only_file_index:
                    continue
                df_chunk = df_fm.copy()

                if needs_item_split:
                    if item_levels and item_chunk[0] is not None:
                        if len(item_levels) == 1:
                            level_name = df_fm.columns.names[item_levels[0]]
                            mask = df_chunk.columns.get_level_values(level_name).isin(item_chunk)
                            df_chunk = df_chunk.loc[:, mask]
                        else:
                            item_level_names = [df_fm.columns.names[i] for i in item_levels]
                            col_tuples = df_chunk.columns.to_frame()[item_level_names]
                            mask = col_tuples.apply(tuple, axis=1).isin(item_chunk)
                            df_chunk = df_chunk.loc[:, mask.values]

                if df_chunk.empty:
                    continue

                if fm_stack_levels:
                    chunk_figs, _count = build_stack_figures(
                        df_chunk, effective_plot_name, '',
                        fm_stack_levels, fm_subplot_levels,
                        legend_position=cfg.legend,
                        xlabel=xlabel_cfg, ylabel=ylabel_cfg,
                        base_width_per_col=6, subplot_height=cfg.base_length,
                        axis_bounds=axis_bounds,
                        axis_tick_format=cfg.axis_tick_format,
                        always_include_zero_in_axis=cfg.always_include_zero_in_axis,
                        color_template=color_tmpl,
                        category=color_category,
                        entity_class=color_entity_class,
                        keep_plot_data=keep_plot_data,
                        axis_units=fm_labeler,
                        bars=time_chunked(cfg),
                        subplot_order=cfg.subplot_order,
                    )
                else:
                    chunk_figs, _count = build_line_figures(
                        df_chunk, effective_plot_name, '',
                        fm_subplot_levels, fm_line_levels,
                        legend_position=cfg.legend,
                        xlabel=xlabel_cfg, ylabel=ylabel_cfg,
                        base_width_per_col=6, subplot_height=cfg.base_length,
                        axis_bounds=axis_bounds,
                        axis_tick_format=cfg.axis_tick_format,
                        always_include_zero_in_axis=cfg.always_include_zero_in_axis,
                        color_template=color_tmpl,
                        category=color_category,
                        entity_class=color_entity_class,
                        keep_plot_data=keep_plot_data,
                        axis_units=fm_labeler,
                        subplot_order=cfg.subplot_order,
                    )
                figures.extend(chunk_figs)

    return figures, total_file_count


def plot_data_wanted(write_plot_data: bool, color_path: Path | None) -> bool:
    """Whether to write the plotted data as CSV: the flag, or ``write_plot_data: true`` in the plot settings file."""
    if write_plot_data:
        return True
    return plot_settings_write_plot_data(color_path)


def plot_dict_of_dataframes(results_dict, plot_dir, plot_settings,
        active_settings=('default',), plot_rows=(0, 167), delete_existing_plots=True,
        plot_file_format='png', only_first_file=False,
        break_times: pd.MultiIndex | None = None,
        color_path: Path | None = None,
        write_plot_data: bool = False,
        unit_ctx=None):
    """
    Plot dataframes from a dictionary according to key suffixes.

    Args:
        results_dict: Dictionary of pandas DataFrames
        plot_dir: Directory to save PNG files
        plot_settings: Dict mapping result keys to plot configuration
        active_settings: List of named configs to activate (default ['default'])
        plot_rows: Row slice to apply for time-series plots
        delete_existing_plots: If True, delete all existing plots in plot_dir (default True)
        write_plot_data: Also write the data drawn in each plot file as a CSV with the same stem.  Also on when
            the plot settings file at *color_path* has a top-level ``write_plot_data: true``.
        unit_ctx: The run's UnitContext (or one per compared scenario): the axis labels' unit tokens follow the
            nodes' unit_of_measure (see plot_outputs.unit_labels); None fills them for MWh.
    """
    write_plot_data = plot_data_wanted(write_plot_data, color_path)

    # Flatten new-format entries (entry-name grouping) to flat result_key mapping
    plot_settings = flatten_new_format(plot_settings)

    # Extract period weights once (for 'y'/'z' rules).  Accept either a Series
    # (period → years) for single-scenario data, or a DataFrame with 'scenario'
    # as the column level for combined/comparison data.
    period_weights = _extract_period_weights(results_dict)

    # Empty plot dir if requested
    if delete_existing_plots:
        for filename in os.listdir(plot_dir):
            file_path = os.path.join(plot_dir, filename)
            if filename == 'config.yaml':
                continue
            if os.path.isfile(file_path):
                os.remove(file_path)

    skipped_files = 0  # track files not plotted due to only_first_file

    # Plot keys without results: one Note line for all (W-0406), the full list in the debug log.  A removed table
    # had its own W-0407 (flatten_new_format).
    missing = [key for key in plot_settings if key not in results_dict and key not in REMOVED_RESULT_TABLES]
    if missing:
        from flextool import run_warnings
        run_warnings.note("W-0406", missing)

    for key in plot_settings:
        if key not in results_dict:
            continue
        df_orig = results_dict[key]
        if df_orig.empty:
            continue

        # Collect active configs for this key
        chosen_settings = []
        entry = plot_settings[key]
        if _is_single_config(entry):
            if 'default' in active_settings:
                chosen_settings.append(('default', entry))
        else:
            for setting_name, setting in entry.items():
                if setting_name in active_settings:
                    chosen_settings.append((setting_name, setting))

        for setting_name, setting in chosen_settings:
            # Parse raw dict into typed PlotConfig; warn about unknown keys
            # Backward compat: map old 'axis_scale_min_max' key to 'axis_bounds'
            # _entry_name is injected by flatten_new_format, not a PlotConfig field
            entry_name = setting.pop('_entry_name', None)
            unknown_keys = [k for k in setting if k not in PLOT_FIELD_NAMES]
            if unknown_keys:
                logging.warning(
                    f"Plot config '{key}': ignoring unknown setting(s): "
                    f"{', '.join(repr(k) for k in unknown_keys)}"
                )
            filtered = {k: v for k, v in setting.items() if k in PLOT_FIELD_NAMES}
            if 'axis_scale_min_max' in filtered and 'axis_bounds' not in filtered:
                filtered['axis_bounds'] = filtered.pop('axis_scale_min_max')
            elif 'axis_scale_min_max' in filtered:
                del filtered['axis_scale_min_max']
            variant = filtered.pop('variant', None)
            cfg = PlotConfig(**filtered)

            # Variant letter for the value-axis unit: an explicit ``variant``
            # override wins, else derive from the sub-config name so the ``a``
            # (sum_periods → total, ``/a`` stripped) and ``w`` (chunks →
            # weekly) variants get the adjusted unit rather than the base.
            variant_letter = variant
            if variant_letter is None:
                variant_letter = {
                    'chunks': 'w', 'sum_periods': 'a',
                }.get(setting_name)

            # Default the y-axis label to the output's unit (single source:
            # the metadata catalog) when the user has not set one explicitly.
            if cfg.ylabel is None:
                cfg.ylabel = default_axis_label_for(key, variant_letter)

            # Plot title: explicit plot_name > entry name > result key
            plot_name = cfg.plot_name or entry_name or key

            # Filename: use plot_name, append variant to avoid collisions
            # between e.g. period bars (_p) and totals (_a)
            if variant and not cfg.plot_name:
                file_name = f"{plot_name}_{variant}"
            else:
                file_name = plot_name

            # Use prepare_plot_data for the core logic
            figures, _total_count = prepare_plot_data(
                df_orig, cfg,
                plot_name=plot_name,
                plot_rows=plot_rows,
                break_times=break_times,
                period_weights=period_weights,
                color_path=color_path,
                keep_plot_data=write_plot_data,
                result_key=key,
                unit_ctx=unit_ctx,
            )

            if only_first_file and len(figures) > 1:
                skipped_files += len(figures) - 1
                figures = figures[:1]

            # Save each figure to disk
            for fig_idx, (fig_title, fig) in enumerate(figures, start=1):
                filepath = generate_split_filename(
                    file_name, plot_dir, plot_file_format,
                    file_idx=fig_idx if len(figures) > 1 else None,
                    needs_split=(len(figures) > 1),
                )
                fig.savefig(filepath)
                if write_plot_data:
                    write_plot_data_csv(fig, filepath)
                plt.close(fig)

    if only_first_file and skipped_files > 0:
        logger.warning(
            "'Just one file per plot' active \u2014 %d file(s) not plotted.", skipped_files
        )


def compute_all_plot_plans(
    results_dict: dict,
    plot_settings: dict,
    output_dir,
    active_settings=None,
    plot_rows: tuple = (0, 167),
    break_times=None,
    strip_scenario_level: bool = True,
    color_path: Path | None = None,
    unit_ctx=None,
    failures: ViewerFailures | None = None,
) -> None:
    """Compute and save PlotPlans for all results.

    A result whose plans fail, or the availability list failing, is collected in *failures* and the other results
    go on; without *failures* (a caller with nothing else to write) the collected failures are raised at the end
    (:class:`~flextool.common_utils.viewer_failures.ViewerFilesFailed`).

    *unit_ctx* (the run's UnitContext, or one per compared scenario) fills
    the axis labels' unit tokens from the nodes' unit_of_measure.

    Called after scenario runs / comparison builds so that the viewer
    can load pre-computed plans instead of re-running dimension rules.
    Also writes an ``_availability.json`` manifest listing all
    (result_key, sub_config) pairs that produced valid plans.

    For per-scenario runs (``output_dir`` sits inside
    ``<project>/output_parquet/<scenario>/``) the function also folds the
    resulting subplot y-ranges into a cross-scenario axis-bounds manifest
    at ``<project>/output_parquet/_axis_bounds.json`` so the viewer
    can keep the y-axis stable when switching scenarios.  Comparison /
    cross-scenario output dirs (which don't live under ``output_parquet/``)
    don't need the shared manifest and skip this step.
    """
    import json
    import tempfile
    from pathlib import Path
    from flextool.plot_outputs.plan import compute_plot_plans_for_result
    from flextool.plot_outputs.shared_manifest import ManifestAccumulator

    # Flatten new-format entries (entry-name grouping) to flat result_key mapping
    plot_settings = flatten_new_format(plot_settings)

    # Extract period weights once for 'y'/'z' rule support
    period_weights = _extract_period_weights(results_dict)

    output_dir = Path(output_dir)
    plan_dir = output_dir / "plot_plans"

    # Clean old plans so stale files from previous runs don't linger
    if plan_dir.is_dir():
        import shutil
        shutil.rmtree(plan_dir)
    plan_dir.mkdir(parents=True, exist_ok=True)

    # Decide whether this batch should contribute to the shared axis-bounds
    # manifest.  Only per-scenario output_dirs (parent named ``output_parquet``)
    # get a ManifestAccumulator — comparison dirs have their own axis logic and
    # don't participate in the cross-scenario stability concern.
    #
    # The scenario name is the on-disk folder name (``output_dir.name``),
    # which matches the keys the GUI's ExecutedScenarioManager uses
    # (the bare scenario name when this source owns it, or
    # ``<scenario>_<source_number>`` when another source does).
    manifest_accumulator = None
    manifest_scenario_name: str | None = None
    if output_dir.parent.name == project_paths.name(project_paths.PARQUET):
        # project_path is two levels up: <project>/output_parquet/<scenario>
        project_path = output_dir.parent.parent
        manifest_scenario_name = output_dir.name
        try:
            manifest_accumulator = ManifestAccumulator(project_path)
        except Exception as exc:
            logger.warning(
                "Failed to initialise shared axis-bounds accumulator: %s", exc,
            )
            manifest_accumulator = None
            manifest_scenario_name = None

    available: list[list[str]] = []
    collected = failures if failures is not None else ViewerFailures(f"the plot plans in {output_dir}")

    for key, df in results_dict.items():
        if key not in plot_settings or df.empty:
            continue
        # Strip the scenario column MultiIndex level for per-scenario plans
        # (per-scenario parquets have it from write_outputs).
        # Comparison plans keep the scenario level — the config expects it.
        if strip_scenario_level and isinstance(df.columns, pd.MultiIndex) and 'scenario' in df.columns.names:
            df = df.droplevel('scenario', axis=1)
        with collected.item(f"the plot plans of '{key}'"):
            pairs = compute_plot_plans_for_result(
                df, key, plot_settings, plan_dir,
                plot_rows, break_times, active_settings,
                period_weights=period_weights,
                manifest_accumulator=manifest_accumulator,
                manifest_scenario_name=manifest_scenario_name,
                color_path=color_path,
                unit_ctx=unit_ctx,
            )
            available.extend([k, s] for k, s in pairs)

    # Write availability manifest atomically (write to temp, then rename)
    plan_dir.mkdir(parents=True, exist_ok=True)
    avail_path = plan_dir / "_availability.json"
    with collected.item("the plot plan list (_availability.json)"):
        fd, tmp_path = tempfile.mkstemp(
            dir=str(plan_dir), prefix="_avail_", suffix=".tmp",
        )
        try:
            with open(fd, "w", encoding='utf-8') as f:
                json.dump({"available": available}, f)
            Path(tmp_path).replace(avail_path)
        except BaseException:
            Path(tmp_path).unlink(missing_ok=True)
            raise

    # Write the cross-scenario axis-bounds manifest (only populated for
    # per-scenario runs — see manifest_accumulator setup above).
    if manifest_accumulator is not None:
        manifest_accumulator.write()

    if failures is None:
        collected.raise_collected()
