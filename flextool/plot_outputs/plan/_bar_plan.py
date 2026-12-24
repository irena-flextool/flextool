"""``_compute_bar_plan``: the :class:`PlotPlan` of a bar chart, with the colour-level resolution of simple
bars (``resolve_color_bar_level``, ``build_simple_bar_color_map``)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from flextool.plot_outputs.plan._model import PlotPlan, _plan_axis_labels
from flextool.plot_outputs.plan._selectors import _encode_column_selector, _encode_row_selector
import pandas as pd

if TYPE_CHECKING:
    from flextool.plot_outputs.config import PlotConfig


# Engine-internal map from a column/index level NAME (set by the output
# processing, see ``flextool/process_outputs/*.py`` ``.columns.names = [...]``)
# to the entity class(es) that level can carry. Some levels are *mixed*: a
# ``process`` is a unit or a connection, and a ``group`` is a nodeGroup or a
# flowGroup (the entity-class split keyed them apart). This is the inverse of
# the masking the engine already owns, so a plot author writes the class hint
# (``color_entity_class: unit`` / ``group``) and never an internal level name.
# A hint that is itself a mixed key (``process`` / ``group``) resolves each
# value against both constituent classes.
_LEVEL_NAME_TO_CLASSES: dict[str, tuple[str, ...]] = {
    'process': ('unit', 'connection'),
    'unit': ('unit',),
    'connection': ('connection',),
    'node': ('node',),
    'source': ('node',),
    'sink': ('node',),
    'group': ('nodeGroup', 'flowGroup'),
    'node_group': ('nodeGroup',),
    'flow_group': ('flowGroup',),
    'nodeGroup': ('nodeGroup',),
    'flowGroup': ('flowGroup',),
    'commodity': ('commodity',),
}


def resolve_color_bar_level(
    level_names: list, entity_class: str | None
) -> str | None:
    """Pick the column/index level that carries ``entity_class`` for a bar.

    Lines / stacked / grouped charts designate their colored level via a
    role char (``l`` / ``s`` / ``g``); a simple bar has none, so given
    ``color_entity_class: unit`` the engine must *find* the level holding
    units. A level matches when its class-set and the hint's class-set
    overlap — so ``unit`` matches the mixed ``process`` level, ``group``
    (= nodeGroup+flowGroup) matches a ``group`` or ``node_group`` level, and
    a literal name match always wins. Returns the first match
    (``process__source__sink`` never reaches plotting, so first-match is a
    safe tiebreak), or ``None`` when nothing matches / no class is set.
    """
    if not entity_class:
        return None
    want = set(_LEVEL_NAME_TO_CLASSES.get(entity_class, (entity_class,)))
    for name in level_names:
        have = set(_LEVEL_NAME_TO_CLASSES.get(name, (name,)))
        if name == entity_class or (want & have):
            return name
    return None


def _color_level_values(df_sub: pd.DataFrame, level: str) -> list:
    """Distinct values of ``level`` in ``df_sub``, from columns or index.

    The color-bar level may sit on the columns (expand / subplot dim) or on
    the row index (a ``b``-role dim moved there by the fm-transform). Returns
    ``[]`` when the level is on neither (e.g. a level dropped from this slice).
    """
    col_multi = isinstance(df_sub.columns, pd.MultiIndex)
    col_names = list(df_sub.columns.names) if col_multi else [df_sub.columns.name]
    if level in col_names:
        if col_multi:
            return df_sub.columns.get_level_values(level).unique().tolist()
        return df_sub.columns.unique().tolist()
    idx_multi = isinstance(df_sub.index, pd.MultiIndex)
    idx_names = list(df_sub.index.names) if idx_multi else [df_sub.index.name]
    if level in idx_names:
        if idx_multi:
            return df_sub.index.get_level_values(level).unique().tolist()
        return df_sub.index.unique().tolist()
    return []


def _multiclass_color_map(
    labels: list, color_template: dict | None, classes: tuple,
) -> dict:
    """Color map for labels that resolve against more than one entity class.

    For a mixed level like ``process`` (each value is *either* a unit or a
    connection), resolve every label against ``classes`` in order — first
    section that lists it wins — and give the rest tab10/tab20 palette
    colors in input order (mirroring ``build_shared_color_map``'s fallback).
    """
    import matplotlib.pyplot as plt
    from flextool.plot_outputs.color_template import resolve_label_color

    template = color_template or {}
    resolved: dict = {}
    palette_needed = 0
    for lbl in labels:
        col = None
        for cls in classes:
            col = resolve_label_color(lbl, template, category=None, entity_class=cls)
            if col is not None:
                break
        resolved[lbl] = col
        if col is None:
            palette_needed += 1
    cmap_colors = (
        plt.colormaps['tab10'].colors if palette_needed <= 10
        else plt.colormaps['tab20'].colors
    )
    out: dict = {}
    pi = 0
    for lbl in labels:
        if resolved[lbl] is not None:
            out[lbl] = resolved[lbl]
        else:
            out[lbl] = cmap_colors[pi % len(cmap_colors)]
            pi += 1
    return out


def build_simple_bar_color_map(
    df_fm: pd.DataFrame,
    entity_class: str | None,
    color_template: dict | None,
) -> tuple[dict | None, str | None]:
    """Color map + color level for a simple (non-stacked, non-grouped) bar.

    Resolves the column/index level carrying ``entity_class`` and builds a
    ``{value: rgb}`` map over that level's distinct values (read from the
    full ``df_fm`` so subplot levels — which subplot extraction would drop —
    are still captured), ordered by the picker's file order. Shared by the
    plan path (``_compute_bar_plan``) and the live render path
    (``build_bar_figures``) so both color identically.

    ``entity_class`` may name a mixed level: ``process`` carries both units
    and connections, so each value is resolved against ``unit`` then
    ``connection`` — the one place a plot author writes ``process``. Returns
    ``(None, None)`` when no class is set or no level carries it.
    """
    from flextool.plot_outputs.legend_helpers import build_shared_color_map
    from flextool.plot_outputs.color_template import order_labels_by_template

    col_names = list(df_fm.columns.names) if isinstance(
        df_fm.columns, pd.MultiIndex) else [df_fm.columns.name]
    idx_names = list(df_fm.index.names) if isinstance(
        df_fm.index, pd.MultiIndex) else [df_fm.index.name]
    # Index first: a 'b'-role dim (sum/total variant) lives on the index;
    # an expand/subplot dim (period variant) lives on a column.
    color_bar_level = resolve_color_bar_level(idx_names + col_names, entity_class)
    if not color_bar_level:
        return None, None
    all_labels: list[str] = []
    for v in _color_level_values(df_fm, color_bar_level):
        label = str(v)
        if label not in all_labels:
            all_labels.append(label)

    # A mixed level (process) resolves against several classes; a plain one
    # against itself.
    classes = _LEVEL_NAME_TO_CLASSES.get(entity_class, (entity_class,))
    if len(classes) > 1:
        shared_color_map = _multiclass_color_map(all_labels, color_template, classes)
    else:
        cls = classes[0]
        all_labels = order_labels_by_template(
            sorted(all_labels), color_template or {}, category=None, entity_class=cls,
        )
        shared_color_map = build_shared_color_map(
            all_labels, color_template=color_template, category=None, entity_class=cls,
        )
    return shared_color_map, color_bar_level


def _compute_bar_plan(
    df_fm: pd.DataFrame,
    effective_plot_name: str,
    cfg: 'PlotConfig',
    fm_stack_levels: list[int],
    fm_expand_axis_levels: list[int],
    fm_subplot_levels: list[int],
    fm_grouped_bar_levels: list[int],
    axis_bounds,
    color_path: Path | None = None,
    axis_units=None,
) -> PlotPlan | None:
    """Compute a PlotPlan for a bar chart (*axis_units* as in :func:`~flextool.plot_outputs.plan._time_plan._time_plan`).

    Replicates the planning steps of build_bar_figures() without actually
    creating matplotlib Figures.
    """
    from flextool.plot_outputs.plot_bars import _compute_bar_layout
    from flextool.plot_outputs.subplot_helpers import (
        _get_unique_levels, _extract_subplot_data, _sort_subs, _count_grouped_bars, split_bar_subplot,
        bar_visual_items, batch_bar_subplots,
    )
    from flextool.plot_outputs.legend_helpers import bar_legend_color_map
    from flextool.plot_outputs.color_template import load_color_template
    from flextool.plot_outputs.unit_labels import _sub_dict
    from flextool.process_outputs._plot_frames import held_labels

    sub_levels = fm_subplot_levels or []
    stack_levels = fm_stack_levels or []
    grouped_bar_levels = fm_grouped_bar_levels or []
    expand_axis_levels = fm_expand_axis_levels or []

    # Convert level indices to names
    if isinstance(df_fm.columns, pd.MultiIndex):
        stack_level_names = [df_fm.columns.names[i] for i in stack_levels] if stack_levels else []
        expand_axis_level_names = [df_fm.columns.names[i] for i in expand_axis_levels] if expand_axis_levels else []
        grouped_bar_level_names = [df_fm.columns.names[i] for i in grouped_bar_levels] if grouped_bar_levels else []
    else:
        stack_level_names = stack_levels
        expand_axis_level_names = [df_fm.columns.name] if expand_axis_levels else []
        grouped_bar_level_names = [df_fm.columns.name] if grouped_bar_levels else []

    subs = _sort_subs(_get_unique_levels(df_fm.columns, sub_levels), cfg.subplot_order)

    # Compute expand-group count. When columns is a plain (single-level)
    # Index, each unique column value still acts as one expand group at
    # render time (see ``_build_bar_figure`` group-iteration loop), so the
    # visual bar count is ``n_rows × n_unique_cols`` — not ``n_rows`` as
    # the old code assumed. Without this, pagination undercounts and a
    # 175×245 frame collapses to "175 items" and renders 42 875 bars in
    # one figure (~2 350-inch height, ~290 MP bitmap → GUI hard hang).
    if expand_axis_levels:
        if isinstance(df_fm.columns, pd.MultiIndex):
            if len(expand_axis_level_names) == 1:
                expand_level_name = expand_axis_level_names[0]
                n_expand_groups = len(df_fm.columns.get_level_values(expand_level_name).unique())
            else:
                expand_frame = df_fm.columns.to_frame()[expand_axis_level_names].drop_duplicates()
                n_expand_groups = len(expand_frame)
        else:
            # Single-level columns: each unique value is its own expand group.
            n_expand_groups = len(df_fm.columns.unique())
    else:
        n_expand_groups = 1

    # Determine max items
    default_max_items = 10
    max_items = (
        cfg.max_items_per_plot
        if cfg.max_items_per_plot is not None
        else default_max_items
    )

    # Split the subplots whose bars exceed max_items_per_plot (shared with build_bar_figures).
    effective_plots: list[tuple[str | None, pd.DataFrame]] = []
    # Parallel list: which sub-value each chunk was extracted from, so
    # the column selector encoder can reinsert it and produce tuples
    # that match df_fm.columns at reconstruction time.
    chunk_subs: list = []
    has_expand = bool(expand_axis_levels and expand_axis_level_names)
    expand_level_name = expand_axis_level_names[0] if has_expand else None
    for sub in subs:
        df_sub = _extract_subplot_data(df_fm, sub, sub_levels)
        df_sub = df_sub.dropna(how='all')
        if df_sub.empty:
            continue
        df_sub = df_sub.fillna(0)
        title = (
            ' | '.join(str(v) for v in sub) if isinstance(sub, tuple)
            else str(sub) if sub is not None else None
        )
        n_grouped = _count_grouped_bars(df_sub, grouped_bar_levels, grouped_bar_level_names)
        for chunk in split_bar_subplot(df_sub, title, max_items, n_expand_groups, expand_level_name, has_expand,
                                       n_grouped):
            effective_plots.append(chunk)
            chunk_subs.append(sub)

    if not effective_plots:
        return None

    # Shared legend colours of grouped / stacked bars (shared with build_bar_figures).
    color_bar_level: str | None = None
    shared_color_map = bar_legend_color_map(
        effective_plots, grouped_bar_level_names if grouped_bar_levels else [], stack_level_names, cfg.legend,
        color_template=load_color_template(color_path), category=cfg.color_category,
        entity_class=cfg.color_entity_class, columns=df_fm.columns,
    ) if (stack_levels or grouped_bar_levels) else None
    if cfg.color_entity_class and not (stack_levels or grouped_bar_levels):
        # Simple bars: no role char designates a colored level, so resolve
        # the level carrying the entity class and color each bar by its value
        # there — a column (expand → per-bar; subplot → whole-subplot) or the
        # row index (a 'b'-role dim, e.g. the sum/total variant). Same
        # entities.<class> resolution + picker order as the line path; shared
        # with the live render path via build_simple_bar_color_map.
        shared_color_map, color_bar_level = build_simple_bar_color_map(
            df_fm, cfg.color_entity_class, load_color_template(color_path),
        )

    # Compute layout
    layout = _compute_bar_layout(
        effective_plots, df_fm,
        expand_axis_levels, expand_axis_level_names,
        stack_levels, stack_level_names,
        grouped_bar_levels, grouped_bar_level_names,
        cfg.legend, cfg.subplots_per_row,
        cfg.base_length,
    )

    # Batch into files respecting max_subplots_per_file and, for horizontal bars, max_items_per_subplot_column
    # (the bars in any single grid column of a file).
    col_limit = cfg.max_items_per_subplot_column if cfg.bar_orientation == 'horizontal' else 0
    visual_item_counts = [
        bar_visual_items(df_sub, expand_axis_level_names,
                         _count_grouped_bars(df_sub, grouped_bar_levels, grouped_bar_level_names))
        for _, df_sub in effective_plots]
    file_batches = batch_bar_subplots(visual_item_counts, cfg.subplots_per_row,
                                      cfg.max_subplots_per_file or len(effective_plots), col_limit)
    total_file_count = len(file_batches)

    # Encode effective_plot_specs: store row index labels AND column
    # selectors so that reconstruction filters both dimensions.
    # The column selector is stored as FULL df_fm tuples (with the
    # sub-level values reinserted) so reconstruction via
    # ``df_fm.columns.isin(...)`` matches exactly. Without this the
    # narrower tuples from ``xs`` never match and the fallback returns
    # the whole df_fm, flooding the subplot with columns from every
    # other subplot.
    effective_plot_specs: list[tuple[str | None, list]] = []
    for (title, df_sub), chunk_sub in zip(effective_plots, chunk_subs):
        selector = {
            'rows': _encode_row_selector(df_sub),
            'cols': _encode_column_selector(df_sub, df_fm, sub_levels, chunk_sub),
        }
        effective_plot_specs.append((title, selector))

    sub_level_names = [df_fm.columns.names[i] for i in sub_levels] if isinstance(df_fm.columns, pd.MultiIndex) else []
    labels = _plan_axis_labels(cfg, axis_units, lambda i: held_labels(effective_plots[i][1]),
                               [_sub_dict(sub, sub_level_names) for sub in chunk_subs], file_batches)

    # Serialize layout
    layout_params = {
        'bar_label_width': layout.bar_label_width,
        'total_label_width': layout.total_label_width,
        'legend_width': layout.legend_width,
        'legend_height': layout.legend_height,
        'base_bar_length': layout.base_bar_length,
        'value_axis_width': layout.value_axis_width,
    }

    return PlotPlan(
        chart_type='bar',
        plot_name=effective_plot_name,
        total_file_count=total_file_count,
        processed_df=df_fm,
        effective_plot_specs=effective_plot_specs,
        file_batches=file_batches,
        shared_color_map=shared_color_map,
        color_category=cfg.color_category,
        color_entity_class=cfg.color_entity_class,
        color_bar_level=color_bar_level,
        axis_bounds=axis_bounds,
        layout_type='bar',
        layout_params=layout_params,
        sub_levels=sub_levels,
        item_level_names=[],
        subplots_per_row=cfg.subplots_per_row,
        legend_position=cfg.legend,
        **labels,
        bar_orientation=cfg.bar_orientation,
        axis_tick_format=cfg.axis_tick_format,
        always_include_zero_in_axis=cfg.always_include_zero_in_axis,
        value_label=cfg.value_label,
        base_bar_length=cfg.base_length,
        skip_data_with_only_zeroes=cfg.skip_data_with_only_zeroes,
        fixed_layout=cfg.fixed_layout,
        stack_levels=stack_levels,
        stack_level_names=stack_level_names,
        expand_axis_levels=expand_axis_levels,
        expand_axis_level_names=expand_axis_level_names,
        grouped_bar_levels=grouped_bar_levels,
        grouped_bar_level_names=grouped_bar_level_names,
    )
