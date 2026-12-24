"""
Shared utilities for subplot grid layout and data extraction.

Functions
---------
_calculate_grid_layout  Grid dimensions (n_rows, n_cols) from n_subs and subplots_per_row.
_get_unique_levels      Unique subplot values from DataFrame column index (integer indices).
_extract_subplot_data   Unified .xs() extraction returning always a DataFrame, never a Series.
split_bar_subplot       A bar subplot split into chunks of at most ``max_items_per_plot`` bars.
bar_visual_items        The bars of a bar subplot (labels × grouped bars).
batch_bar_subplots      Bar subplots batched into files (``max_subplots_per_file``, ``max_items_per_subplot_column``).

The bar planning helpers serve both the viewer's plan (``plan/_bar_plan.py``) and the PNG writer
(``plot_bars.build_bar_figures``), so both split and batch alike.
"""

import pandas as pd
from dataclasses import dataclass


@dataclass
class BarLayoutParams:
    """Pre-computed horizontal layout measurements for bar charts (inches).

    Attributes:
        bar_label_width:    Width for the longest bar tick label (the
                            expand-axis group is folded into this label).
        total_label_width:  Total horizontal width reserved for category labels.
        legend_width:       Width reserved for the legend column (0 if not needed).
        legend_height:      Height needed for the legend (0 if not needed).
        base_bar_length:    The drawing-area width (value axis extent).
        value_axis_width:   Width for value-axis tick labels (vertical bar plots).
    """

    bar_label_width: float
    total_label_width: float
    legend_width: float
    legend_height: float
    base_bar_length: float
    value_axis_width: float


@dataclass
class LineLayoutParams:
    """Pre-computed layout measurements for line/area charts (inches).

    Attributes:
        value_label_width: Width for the longest y-axis value tick label.
        legend_width:      Width reserved for the legend column (0 if not needed).
        base_width:        The drawing-area width.
        subplot_height:    The drawing-area height.
    """
    value_label_width: float
    legend_width: float
    base_width: float
    subplot_height: float


def _calculate_grid_layout(n_subs: int, subplots_per_row: int) -> tuple[int, int]:
    """Return (n_rows, n_cols) for a grid of n_subs subplots.

    Args:
        n_subs: Total number of subplots.
        subplots_per_row: Maximum columns per row.

    Returns:
        (n_rows, n_cols) as integers.
    """
    n_cols = min(subplots_per_row, n_subs)
    n_rows = (n_subs + n_cols - 1) // n_cols  # Ceiling division
    return n_rows, n_cols


def _sort_subs(subs: list, order: list | None = None) -> list:
    """Return subplot identifiers in display order: the values listed in *order* (a plot's ``subplot_order``) first,
    in that order, then the others alphabetically (case-insensitive).

    Handles the three shapes :func:`_get_unique_levels` may return:

    * ``[None]`` — a single un-split subplot; returned as-is.
    * list of scalars — ordered by the value.
    * list of tuples — ordered level by level, so multi-level subplot titles order like "a | x", "a | y", "b | x"
      (*order* applies to the values of every level).

    Used wherever subplot identifiers drive the final display order (both
    the viewer's PlotPlan and the PNG builders) so the two render paths
    agree.
    """
    rank = {str(v): i for i, v in enumerate(order or [])}

    def value_key(v):
        text = str(v)
        return (0, rank[text], '') if text in rank else (1, 0, text.lower())

    def key(sub):
        if sub is None:
            return ((1, 0, ''),)
        if isinstance(sub, tuple):
            return tuple(value_key(v) for v in sub)
        return (value_key(sub),)
    return sorted(subs, key=key)


def _get_unique_levels(df_columns: pd.Index, level_indices: list) -> list:
    """Return unique subplot values from DataFrame column index.

    Args:
        df_columns: The .columns attribute of a DataFrame.
        level_indices: Integer position(s) of the level(s) to extract.
            Empty list → returns [None] (single plot, no subplotting).
            Single element → returns list of scalars.
            Multiple elements → returns list of tuples.

    Returns:
        List of subplot values (scalars, tuples, or [None]).
    """
    if not level_indices:
        return [None]
    if len(level_indices) == 1:
        return df_columns.get_level_values(level_indices[0]).unique().tolist()
    sub_df = df_columns.to_frame().iloc[:, level_indices].drop_duplicates()
    return [tuple(row) for row in sub_df.values]


def _extract_subplot_data(df: pd.DataFrame, sub, sub_levels: list) -> pd.DataFrame:
    """Extract data for one subplot value, always returning a DataFrame.

    Handles MultiIndex and single-level columns uniformly. Converts any
    Series result of .xs() back to a single-column DataFrame.

    Args:
        df: Source DataFrame with MultiIndex or single-level columns.
        sub: Subplot value (scalar or tuple) to select, or None for the
            whole frame (when sub_levels is empty / subs == [None]).
        sub_levels: Integer level indices that identify this subplot level.

    Returns:
        DataFrame slice for the requested subplot value.
    """
    if sub is None:
        return df
    if len(sub_levels) == 1 and not isinstance(df.columns, pd.MultiIndex):
        result = df[sub]
    elif len(sub_levels) == 1:
        result = df.xs(sub, level=sub_levels[0], axis=1)
    else:
        result = df.xs(sub, level=sub_levels, axis=1)
    if isinstance(result, pd.Series):
        result = result.to_frame()
    return result


def _count_grouped_bars(df_check: pd.DataFrame, grouped_bar_levels, grouped_bar_level_names) -> int:
    """Count grouped bar members in a DataFrame (the bars drawn at each label of a grouped-bar subplot)."""
    if not grouped_bar_levels:
        return 1
    if isinstance(df_check.columns, pd.MultiIndex) and grouped_bar_level_names:
        if len(grouped_bar_level_names) == 1:
            return len(df_check.columns.get_level_values(
                grouped_bar_level_names[0]).unique())
        gf = df_check.columns.to_frame()[grouped_bar_level_names].drop_duplicates()
        return len(gf)
    elif not isinstance(df_check.columns, pd.MultiIndex) and grouped_bar_levels:
        return len(df_check.columns.unique())
    return 1


def split_bar_subplot(
    df_sub: pd.DataFrame, title: str | None, max_items: int, n_expand_groups: int, expand_level_name,
    has_expand: bool, n_grouped: int,
) -> list[tuple[str | None, pd.DataFrame]]:
    """``(title, frame)`` chunks of bar subplot *df_sub* holding at most *max_items* bars each (``max_items_per_plot``;
    falsy: no split).  A subplot draws its rows × *n_expand_groups* labels, *n_grouped* bars at each label (grouped
    bars; 1 otherwise).  A subplot over the limit is split by expand groups first (titles ``<title>_<i>``), then by
    rows (``<title>_<i>`` without expand groups, ``<title>_<i>.<j>`` within one); a label's grouped bars stay together.
    """
    n_rows = len(df_sub)
    n_grouped = max(n_grouped, 1)
    if not max_items or n_rows * max(n_expand_groups, 1) * n_grouped <= max_items:
        return [(title, df_sub)]
    rows_per_chunk = max(1, max_items // n_grouped)
    chunks: list[tuple[str | None, pd.DataFrame]] = []
    if has_expand and n_expand_groups > 1:
        max_groups = max(1, max_items // max(n_rows * n_grouped, 1))
        multi = isinstance(df_sub.columns, pd.MultiIndex)
        all_groups = (df_sub.columns.get_level_values(expand_level_name) if multi else df_sub.columns).unique().tolist()
        for gi, grp_start in enumerate(range(0, len(all_groups), max_groups)):
            grp_chunk = all_groups[grp_start:grp_start + max_groups]
            mask = (df_sub.columns.get_level_values(expand_level_name) if multi else df_sub.columns).isin(grp_chunk)
            chunk = df_sub.loc[:, mask]
            if n_rows > rows_per_chunk:
                for ri in range(0, n_rows, rows_per_chunk):
                    part = f"{gi + 1}.{ri // rows_per_chunk + 1}"
                    chunks.append((f"{title}_{part}" if title else part, chunk.iloc[ri:ri + rows_per_chunk]))
            else:
                chunks.append((f"{title}_{gi + 1}" if title else None, chunk))
    elif n_rows > rows_per_chunk:
        for i in range(0, n_rows, rows_per_chunk):
            chunks.append((f"{title}_{i // rows_per_chunk + 1}" if title else None, df_sub.iloc[i:i + rows_per_chunk]))
    else:
        chunks.append((title, df_sub))
    return chunks


def bar_visual_items(df_sub: pd.DataFrame, expand_axis_level_names: list, n_grouped: int) -> int:
    """The bars of bar subplot *df_sub*: its labels (rows, per expand group) × *n_grouped* bars at each label."""
    n_grouped = max(n_grouped, 1)
    if not expand_axis_level_names:
        return max(len(df_sub), 1) * n_grouped
    if not isinstance(df_sub.columns, pd.MultiIndex):
        # Single-level columns: each unique value is its own expand group, each contributing one row-set of labels.
        return max(len(df_sub) * len(df_sub.columns.unique()), 1) * n_grouped
    count = 0
    if len(expand_axis_level_names) == 1:
        groups = df_sub.columns.get_level_values(expand_axis_level_names[0]).unique()
    else:
        gf = df_sub.columns.to_frame()[expand_axis_level_names].drop_duplicates()
        groups = [tuple(r) for r in gf.values]
    level = expand_axis_level_names[0] if len(expand_axis_level_names) == 1 else expand_axis_level_names
    for grp in groups:
        try:
            df_g = df_sub.xs(grp, level=level, axis=1)
        except KeyError:
            continue
        count += len(df_g)
    return max(count, 1) * n_grouped


def batch_bar_subplots(
    visual_items: list[int], subplots_per_row: int, max_per_file: int, col_limit: int,
) -> list[list[int]]:
    """Positions of the bar subplots (with *visual_items* bars each) in each file: whole grid rows of
    *subplots_per_row*, a new file when a row would exceed *max_per_file* subplots or put more than *col_limit*
    bars (falsy: no limit) in a grid column of the file."""
    spr = max(subplots_per_row, 1)
    batches: list[list[int]] = []
    current: list[int] = []
    col_counts = [0] * spr
    for start in range(0, len(visual_items), spr):
        row = list(range(start, min(start + spr, len(visual_items))))
        exceeds = len(current) + len(row) > max_per_file or (
            col_limit and current and any(col_counts[j] + visual_items[i] > col_limit for j, i in enumerate(row)))
        if exceeds and current:
            batches.append(current)
            current = []
            col_counts = [0] * spr
        current.extend(row)
        for j, i in enumerate(row):
            col_counts[j] += visual_items[i]
    if current:
        batches.append(current)
    return batches
