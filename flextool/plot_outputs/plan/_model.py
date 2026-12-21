"""The :class:`PlotPlan` dataclass, its JSON + parquet persistence (``save_plot_plan`` / ``load_plot_plan``)
and the plan fields both planners fill alike (time labels, y-axis buffer, axis labels)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from flextool.lean_parquet import read_lean_parquet, write_lean_parquet
from flextool.safe_names import safe_file_component
from flextool.plot_outputs.plan._selectors import _select_time_columns
import pandas as pd

logger = logging.getLogger(__name__)


# Bump when the on-disk PlotPlan schema or pagination semantics change so
# stale plans get recomputed instead of silently mis-applied. Old JSONs
# without a schema_version (or with a lower one) are ignored by
# load_plot_plan and the GUI's compute_live_plan path takes over.
PLAN_SCHEMA_VERSION = 5


# ---------------------------------------------------------------------------
#  JSON helper: make numpy / tuple types serializable
# ---------------------------------------------------------------------------

def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars, tuples, etc. into JSON-safe types."""
    if obj is None:
        return None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, tuple):
        return list(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
#  Time-axis label extraction (shared by planner + loader)
# ---------------------------------------------------------------------------

def _extract_time_labels(
    df: pd.DataFrame,
) -> tuple[list[str], list[str] | None, int]:
    """Extract x-axis time values and optional period labels from a DataFrame.

    - ``time_values``: last MultiIndex level as strings, or the whole index
      when the DataFrame has a plain Index.
    - ``period_labels``: values of a level named (case-insensitive) ``period``
      or ``solve_period`` when the index is a MultiIndex; otherwise ``None``.
    - ``max_period_label_len``: longest period label length, or 0 when there
      are no period labels.

    Mirrors the extraction pattern used in ``_compute_time_plan`` so both the
    planner and the plan loader agree on how these fields are derived.
    """
    period_labels: list[str] | None = None
    if isinstance(df.index, pd.MultiIndex):
        time_values = df.index.get_level_values(-1).astype(str).tolist()
        for lvl_i, name in enumerate(df.index.names[:-1]):
            if name and str(name).lower() in ('period', 'solve_period'):
                period_labels = (
                    df.index.get_level_values(lvl_i).astype(str).tolist()
                )
                break
    else:
        time_values = df.index.astype(str).tolist()
    max_len = (
        max((len(lbl) for lbl in period_labels), default=0)
        if period_labels else 0
    )
    return time_values, period_labels, max_len


# ---------------------------------------------------------------------------
#  PlotPlan dataclass
# ---------------------------------------------------------------------------

@dataclass
class PlotPlan:
    """Pre-computed plan for rendering a set of figures."""

    chart_type: str  # 'lines', 'stack', 'bar'
    plot_name: str
    total_file_count: int

    # The processed DataFrame -- post dimension rules, time-sliced,
    # file-member filtered, zero-filtered, multiplied.
    # For bar charts: index = bar labels, columns = data.
    # For time charts: index = time, columns = data.
    processed_df: pd.DataFrame

    # Effective plots structure: list of (title, column_labels_list)
    # column_labels_list identifies which columns of processed_df belong
    # to this subplot.
    # For bars: (title, {rows: [...], cols: [...]}) with row and column selectors.
    # For time-series: (title, column_labels_list).
    effective_plot_specs: list[tuple[str | None, list | dict]]

    # Batch structure: file_batches[i] = list of indices into effective_plot_specs
    file_batches: list[list[int]]

    # Visual config
    shared_color_map: dict[str, tuple] | None = None
    axis_bounds: list | None = None

    # Color-template hints carried so the viewer can rebuild ONLY the
    # shared_color_map (colors + file order) in place when the user edits
    # the project's plot_settings.yaml — without recomputing dimension
    # rules, layout, or the processed DataFrame. Mirror cfg.color_category /
    # cfg.color_entity_class. Both None for plots that don't color by
    # template (or non-shared legends).
    color_category: str | None = None
    color_entity_class: str | None = None

    # For simple (non-stacked, non-grouped) bar charts only: the column-index
    # level whose value supplies each bar's color, resolved from
    # ``color_entity_class`` via ``resolve_color_bar_level``. Lines / stacked /
    # grouped charts don't need this — their colored level is fixed by a role
    # char. ``None`` => bars fall back to the default single color.
    color_bar_level: str | None = None

    # Layout (stored as plain dict for JSON serialization)
    layout_type: str = ''  # 'line' or 'bar'
    layout_params: dict = field(default_factory=dict)

    # Figure builder parameters
    sub_levels: list[int] = field(default_factory=list)
    item_level_names: list[str] = field(default_factory=list)
    time_index_values: list[str] | None = None  # serialized time index
    period_labels: list[str] | None = None      # period name per x-position
    max_period_label_len: int = 0               # longest period label (for overlap check)

    # Config params for figure builder
    subplots_per_row: int = 2
    legend_position: str = 'right'
    xlabel: str | None = None
    ylabel: str | None = None
    # The axis labels per file batch when they differ by file (unit tokens filled per subplot from the nodes'
    # unit_of_measure, see plot_outputs.unit_labels); None = xlabel / ylabel for every file.
    batch_xlabels: list | None = None
    batch_ylabels: list | None = None
    bar_orientation: str = 'horizontal'
    axis_tick_format: str = 'dynamic'
    always_include_zero_in_axis: bool = True
    value_label: str | None = None
    base_bar_length: float = 4.0
    skip_data_with_only_zeroes: bool = False
    # A 'stack' plan of chunk averages (the weekly variants) draws one stacked bar per row instead of areas.
    time_bars: bool = False

    # Per-subplot global y-axis range across full time series.
    # List of (min, max) tuples, one per effective_plot_spec entry.
    # Used by the result viewer to keep y-axis stable when scrolling.
    subplot_y_ranges: list[tuple[float, float]] = field(default_factory=list)

    # Bar-specific level metadata
    stack_levels: list[int] = field(default_factory=list)
    stack_level_names: list[str] = field(default_factory=list)
    expand_axis_levels: list[int] = field(default_factory=list)
    expand_axis_level_names: list[str] = field(default_factory=list)
    grouped_bar_levels: list[int] = field(default_factory=list)
    grouped_bar_level_names: list[str] = field(default_factory=list)

    # A plan paged to a plot area (page_to_area, on screen only; never saved): per file, the position of its first
    # subplot in the planned file it came from.  None: the planned files.
    page_offsets: list[int] | None = None

    # The viewer keeps subplots_per_row and all rows of a file on one page (PlotConfig.fixed_layout).
    fixed_layout: bool = False

    # A plan of several file members ('f' rule) joined for the viewer (plan_join.join_member_plans, never saved):
    # processed_df has the member number as an outer column level, each file's title is in batch_titles.
    joined_members: bool = False
    batch_titles: list[str] | None = None

    # The bars-only length of each bar subplot (plot_bars.bar_subplot_extents), by position in
    # effective_plot_specs, filled on screen by fit_area when a fit needs it (never saved).
    bar_extents: dict[int, float] | None = field(default=None, repr=False, compare=False)


# ---------------------------------------------------------------------------
#  save / load
# ---------------------------------------------------------------------------

def _plan_prefix(result_key: str, sub_config: str) -> str:
    """``{result_key}__{sub_config}`` as one file-name part (a ``/`` or ``..`` in a key read from a plot
    configuration cannot put the plan files outside their folder)."""
    return safe_file_component(f"{result_key}__{sub_config}")


def save_plot_plan(
    plan: PlotPlan, output_dir: Path, result_key: str, sub_config: str,
) -> None:
    """Save a PlotPlan to disk as JSON metadata + parquet data."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = _plan_prefix(result_key, sub_config)

    # write_lean_parquet handles single-level MultiIndex correctly, so no
    # flattening is needed (the old pandas-metadata approach required it).
    write_lean_parquet(plan.processed_df, output_dir / f"{prefix}_plan.parquet")

    # Serialize effective_plot_specs: titles may be None, selectors are lists
    # of scalars or tuples.  JSON-encode tuples as lists.
    specs_json: list[list] = []
    for title, selector in plan.effective_plot_specs:
        specs_json.append([title, _json_safe(selector)])

    # Build JSON-serializable metadata
    meta: dict[str, Any] = {
        'schema_version': PLAN_SCHEMA_VERSION,
        'chart_type': plan.chart_type,
        'plot_name': plan.plot_name,
        'total_file_count': plan.total_file_count,
        'effective_plot_specs': specs_json,
        'file_batches': plan.file_batches,
        'shared_color_map': (
            {k: list(v) for k, v in plan.shared_color_map.items()}
            if plan.shared_color_map else None
        ),
        'color_category': plan.color_category,
        'color_entity_class': plan.color_entity_class,
        'color_bar_level': plan.color_bar_level,
        'axis_bounds': _json_safe(plan.axis_bounds),
        'layout_type': plan.layout_type,
        'layout_params': _json_safe(plan.layout_params),
        'sub_levels': plan.sub_levels,
        'item_level_names': plan.item_level_names,
        # time_index_values / period_labels / max_period_label_len are
        # intentionally NOT serialized — ``load_plot_plan`` reconstructs
        # them from ``processed_df.index`` via ``_extract_time_labels``.
        # Old JSON files that still carry these keys are accepted on load
        # so rolling out this change doesn't force a plan regen.
        'subplots_per_row': plan.subplots_per_row,
        'legend_position': plan.legend_position,
        'xlabel': plan.xlabel,
        'ylabel': plan.ylabel,
        'bar_orientation': plan.bar_orientation,
        'axis_tick_format': plan.axis_tick_format,
        'always_include_zero_in_axis': plan.always_include_zero_in_axis,
        'value_label': plan.value_label,
        'base_bar_length': plan.base_bar_length,
        'skip_data_with_only_zeroes': plan.skip_data_with_only_zeroes,
        'time_bars': plan.time_bars,
        'fixed_layout': plan.fixed_layout,
        'stack_levels': plan.stack_levels,
        'stack_level_names': plan.stack_level_names,
        'expand_axis_levels': plan.expand_axis_levels,
        'expand_axis_level_names': plan.expand_axis_level_names,
        'grouped_bar_levels': plan.grouped_bar_levels,
        'grouped_bar_level_names': plan.grouped_bar_level_names,
        'subplot_y_ranges': [list(r) for r in plan.subplot_y_ranges],
        # Legacy: lean_parquet handles single-level MultiIndex now; kept
        # so old plan JSON files still load via the reconstruction below.
        'col_was_single_multi': False,
        'idx_was_single_multi': False,
    }

    # Per-file labels only when they differ by file (never in a run whose nodes are all MWh), so the
    # default plan files are unchanged.
    if plan.batch_xlabels is not None:
        meta['batch_xlabels'] = plan.batch_xlabels
    if plan.batch_ylabels is not None:
        meta['batch_ylabels'] = plan.batch_ylabels

    with open(output_dir / f"{prefix}_plan.json", 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, default=_json_safe)


def load_plot_plan(
    plan_dir: Path, result_key: str, sub_config: str,
) -> PlotPlan | None:
    """Load a PlotPlan from disk. Returns None if files don't exist."""
    plan_dir = Path(plan_dir)
    prefix = _plan_prefix(result_key, sub_config)

    json_path = plan_dir / f"{prefix}_plan.json"
    parquet_path = plan_dir / f"{prefix}_plan.parquet"

    if not json_path.exists() or not parquet_path.exists():
        return None

    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)

        # Reject stale schemas so a code change that affects pagination
        # or plan content does not silently re-use plans saved before
        # the change. compute_live_plan will rebuild from current code.
        if meta.get('schema_version', 0) != PLAN_SCHEMA_VERSION:
            return None

        df = read_lean_parquet(parquet_path)

        # Reconstruct single-level MultiIndex if it was flattened on save
        if meta.get('col_was_single_multi', False):
            df.columns = pd.MultiIndex.from_arrays(
                [df.columns], names=[df.columns.name]
            )
        if meta.get('idx_was_single_multi', False):
            df.index = pd.MultiIndex.from_arrays(
                [df.index], names=[df.index.name]
            )

        # Reconstruct color map tuples
        color_map = None
        if meta.get('shared_color_map'):
            color_map = {k: tuple(v) for k, v in meta['shared_color_map'].items()}

        # Reconstruct effective_plot_specs as list of (title, selector)
        raw_specs = meta.get('effective_plot_specs', [])
        effective_plot_specs: list[tuple[str | None, list]] = [
            (s[0], s[1]) for s in raw_specs
        ]

        chart_type = meta['chart_type']
        # Time-axis fields: prefer values carried in old-format JSON (so
        # rolling out the "don't serialize them" change doesn't force a
        # plan regen). For new-format JSON, reconstruct from
        # ``processed_df.index`` — but only for time-based charts. Bar
        # charts never populate these (matching ``_compute_bar_plan``
        # semantics), so we leave them at their None/0 defaults.
        has_legacy_time_fields = (
            'time_index_values' in meta
            or 'period_labels' in meta
            or 'max_period_label_len' in meta
        )
        if has_legacy_time_fields or chart_type == 'bar':
            time_index_values = meta.get('time_index_values')
            period_labels = meta.get('period_labels')
            max_period_label_len = meta.get('max_period_label_len', 0)
        else:
            time_index_values, period_labels, max_period_label_len = (
                _extract_time_labels(df)
            )

        plan = PlotPlan(
            chart_type=chart_type,
            plot_name=meta['plot_name'],
            total_file_count=meta['total_file_count'],
            processed_df=df,
            effective_plot_specs=effective_plot_specs,
            file_batches=meta['file_batches'],
            shared_color_map=color_map,
            color_category=meta.get('color_category'),
            color_entity_class=meta.get('color_entity_class'),
            color_bar_level=meta.get('color_bar_level'),
            axis_bounds=meta.get('axis_bounds'),
            layout_type=meta.get('layout_type', ''),
            layout_params=meta.get('layout_params', {}),
            sub_levels=meta.get('sub_levels', []),
            item_level_names=meta.get('item_level_names', []),
            time_index_values=time_index_values,
            period_labels=period_labels,
            max_period_label_len=max_period_label_len,
            subplot_y_ranges=[tuple(r) for r in meta.get('subplot_y_ranges', [])],
            subplots_per_row=meta.get('subplots_per_row', 2),
            legend_position=meta.get('legend_position', 'right'),
            xlabel=meta.get('xlabel'),
            ylabel=meta.get('ylabel'),
            batch_xlabels=meta.get('batch_xlabels'),
            batch_ylabels=meta.get('batch_ylabels'),
            bar_orientation=meta.get('bar_orientation', 'horizontal'),
            axis_tick_format=meta.get('axis_tick_format', 'dynamic'),
            always_include_zero_in_axis=meta.get('always_include_zero_in_axis', True),
            value_label=meta.get('value_label'),
            base_bar_length=meta.get('base_bar_length', 4.0),
            skip_data_with_only_zeroes=meta.get('skip_data_with_only_zeroes', False),
            time_bars=meta.get('time_bars', False),
            fixed_layout=meta.get('fixed_layout', False),
            stack_levels=meta.get('stack_levels', []),
            stack_level_names=meta.get('stack_level_names', []),
            expand_axis_levels=meta.get('expand_axis_levels', []),
            expand_axis_level_names=meta.get('expand_axis_level_names', []),
            grouped_bar_levels=meta.get('grouped_bar_levels', []),
            grouped_bar_level_names=meta.get('grouped_bar_level_names', []),
        )

        # Compute subplot_y_ranges from data if not stored in the plan file
        if not plan.subplot_y_ranges and plan.chart_type in ('lines', 'stack'):
            _backfill_subplot_y_ranges(plan)

        return plan
    except Exception as exc:
        logger.warning("Failed to load plot plan %s/%s: %s", result_key, sub_config, exc)
        return None


def _add_y_buffer(lo: float, hi: float, fraction: float = 0.05) -> tuple[float, float]:
    """Add a small buffer to y-axis range so extremes are fully visible."""
    span = hi - lo
    if span == 0:
        return (lo - 0.5, hi + 0.5) if lo == 0 else (lo * 0.95, hi * 1.05)
    return (lo - span * fraction, hi + span * fraction)


def _backfill_subplot_y_ranges(plan: PlotPlan) -> None:
    """Compute subplot_y_ranges from the plan's processed_df.

    Called for plans loaded from disk that predate the subplot_y_ranges field.
    """
    include_zero = plan.always_include_zero_in_axis
    ranges: list[tuple[float, float]] = []
    for _title, selector in plan.effective_plot_specs:
        df_sub = _select_time_columns(plan.processed_df, selector)
        lo, hi = 0.0, 0.0
        if isinstance(df_sub, pd.Series):
            vals = df_sub.dropna()
            if len(vals):
                lo, hi = float(vals.min()), float(vals.max())
        elif isinstance(df_sub, pd.DataFrame):
            num = df_sub.select_dtypes(include='number')
            if not num.empty:
                lo, hi = float(num.min().min()), float(num.max().max())
        if include_zero:
            lo = min(lo, 0.0)
            hi = max(hi, 0.0)
        ranges.append(_add_y_buffer(lo, hi))
    plan.subplot_y_ranges = ranges


# ---------------------------------------------------------------------------
#  Axis labels of a plan (shared by the time and bar planners)
# ---------------------------------------------------------------------------

def _plan_axis_labels(cfg, axis_units, effective_plots, chunk_subs, file_batches, sub_level_names) -> dict:
    """The ``xlabel`` / ``ylabel`` (and, when they differ by file, ``batch_xlabels`` / ``batch_ylabels``) fields of
    a plan: the configured labels filled for MWh without *axis_units*, else filled per subplot of each file."""
    from flextool.plot_outputs.unit_labels import _sub_dict, fill_default

    if axis_units is None:
        return {'xlabel': fill_default(cfg.xlabel), 'ylabel': fill_default(cfg.ylabel)}
    out: dict = {}
    for axis, label in (('x', cfg.xlabel), ('y', cfg.ylabel)):
        per_file = [axis_units.batch_label(label, [(effective_plots[i][1], _sub_dict(chunk_subs[i], sub_level_names))
                                                   for i in batch])
                    for batch in file_batches]
        first = per_file[0] if per_file else fill_default(label)
        out[f'{axis}label'] = first
        out[f'batch_{axis}labels'] = per_file if any(p != first for p in per_file) else None
    return out
