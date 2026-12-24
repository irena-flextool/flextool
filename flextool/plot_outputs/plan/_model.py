"""The :class:`PlotPlan` dataclass, its JSON + parquet persistence (``save_plot_plan`` / ``load_plot_plan``)
and what both planners share (y-axis buffer, axis labels)."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from flextool.safe_names import safe_file_component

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
#  PlotPlan dataclass
# ---------------------------------------------------------------------------

#: Levels whose labels a time chart shows as a second row under the steps.
_PERIOD_LEVELS = ('period', 'solve_period')


@dataclass
class Subplot:
    """One subplot: its *title*, its label on each of the plan's subplot levels, and the positions of its series in
    ``PlotPlan.series``.  A bar chart has also the positions of its *rows* (bar labels) in ``PlotPlan.frame`` (the
    subplots of a time chart show all its rows), and the *color_label* that colours a whole subplot of simple bars, when the
    ``color_bar_level`` is no level of the bar labels."""

    title: str | None
    values: list[str]
    series: list[int]
    rows: list[int] | None = None
    color_label: str | None = None


@dataclass
class LevelOrder:
    """The labels a level has in the result table, in the order of the ordering rule, and the level's kind (``ordering``).
    The plot settings can list the labels in another order later (:func:`~flextool.plot_outputs.plan.plan_order_is_current`)."""

    kind: str
    labels: list[str]


@dataclass
class PlotPlan:
    """Pre-computed plan for rendering a set of figures: the data in :attr:`frame`, what is drawn from it in :attr:`series`
    and :attr:`subplots`, and how."""

    chart_type: str  # 'lines', 'stack', 'bar'
    plot_name: str
    total_file_count: int

    # Batch structure: file_batches[i] = positions of the subplots in file i
    file_batches: list[list[int]]

    # The drawn values after the dimension rules: text columns r0, r1, ... with the labels of the row levels (row_levels),
    # then one Float64 column s0, s1, ... per series (null = empty).  A time chart has a row per step of the full timeline,
    # in its order, incl. the empty rows at the timeline breaks; a bar chart a row per bar label.
    frame: pl.DataFrame = field(default_factory=pl.DataFrame)
    row_levels: list[str] = field(default_factory=list)
    # The labels of each series over the levels it is drawn by (item_level_names; in a bar chart the levels of the outer
    # bar labels, expand_axis_level_names, then those of the stack parts or of the bars side by side).
    series: list[list[str]] = field(default_factory=list)
    subplot_levels: list[str] = field(default_factory=list)
    subplots: list[Subplot] = field(default_factory=list)
    # The order of the labels of each level that is drawn: files, subplots, series and bar labels (subplot_order not counted).
    level_orders: dict[str, LevelOrder] = field(default_factory=dict)

    # Visual config
    shared_color_map: dict[str, tuple] | None = None
    axis_bounds: list | None = None

    # Color-template hints carried so the viewer can rebuild ONLY the
    # shared_color_map (colors + file order) in place when the user edits
    # the project's plot_settings.yaml — without recomputing dimension
    # rules, layout, or the data. Mirror cfg.color_category /
    # cfg.color_entity_class. Both None for plots that don't color by
    # template (or non-shared legends).
    color_category: str | None = None
    color_entity_class: str | None = None

    # For simple (non-stacked, non-grouped) bar charts only: the level
    # whose label supplies each bar's color, resolved from
    # ``color_entity_class`` via ``resolve_color_bar_level``. Lines / stacked /
    # grouped charts don't need this — their colored level is fixed by a role
    # char. ``None`` => bars fall back to the default single color.
    color_bar_level: str | None = None

    # Layout (stored as plain dict for JSON serialization)
    layout_type: str = ''  # 'line' or 'bar'
    layout_params: dict = field(default_factory=dict)

    # Figure builder parameters
    item_level_names: list[str] = field(default_factory=list)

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
    # List of (min, max) tuples, one per subplot.
    # Used by the result viewer to keep y-axis stable when scrolling.
    subplot_y_ranges: list[tuple[float, float]] = field(default_factory=list)

    # Bar-specific: the levels of the stack parts, of the outer bar labels, and of the bars side by side
    stack_level_names: list[str] = field(default_factory=list)
    expand_axis_level_names: list[str] = field(default_factory=list)
    grouped_bar_level_names: list[str] = field(default_factory=list)

    # A plan paged to a plot area (page_to_area, on screen only; never saved): per file, the position of its first
    # subplot in the planned file it came from.  None: the planned files.
    page_offsets: list[int] | None = None

    # The viewer keeps subplots_per_row and all rows of a file on one page (PlotConfig.fixed_layout).
    fixed_layout: bool = False

    # A plan of several file members ('f' rule) joined for the viewer (plan_join.join_member_plans, never saved):
    # each file's title is in batch_titles.
    joined_members: bool = False
    batch_titles: list[str] | None = None

    # The bars-only length of each bar subplot (plot_bars.bar_subplot_extents), by position in
    # subplots, filled on screen by fit_area when a fit needs it (never saved).
    bar_extents: dict[int, float] | None = field(default=None, repr=False, compare=False)

    @property
    def n_rows(self) -> int:
        """The rows of the plot: the steps of a time chart (incl. the gaps at timeline breaks), the bar labels."""
        return len(self.frame)

    def row_labels(self) -> pl.DataFrame:
        """The label columns of the frame."""
        return self.frame.select([f'r{i}' for i in range(len(self.row_levels))])

    @property
    def time_index_values(self) -> list[str] | None:
        """The step label of each row of a time chart, ``None`` for bars."""
        return None if self.chart_type == 'bar' else self.frame.get_column(f"r{len(self.row_levels) - 1}").to_list()

    @property
    def period_labels(self) -> list[str] | None:
        """The period label of each row of a time chart, ``None`` when its rows have no period (or for bars)."""
        level = next((i for i, name in enumerate(self.row_levels[:-1]) if name.lower() in _PERIOD_LEVELS), None)
        return None if self.chart_type == 'bar' or level is None else self.frame.get_column(f"r{level}").to_list()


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

    plan.frame.write_parquet(output_dir / f"{prefix}_plan.parquet")

    # Build JSON-serializable metadata
    meta: dict[str, Any] = {
        'schema_version': PLAN_SCHEMA_VERSION,
        'chart_type': plan.chart_type,
        'plot_name': plan.plot_name,
        'total_file_count': plan.total_file_count,
        'row_levels': plan.row_levels,
        'series': plan.series,
        'subplot_levels': plan.subplot_levels,
        'subplots': [asdict(s) for s in plan.subplots],
        'level_orders': {level: asdict(order) for level, order in plan.level_orders.items()},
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
        'item_level_names': plan.item_level_names,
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
        'stack_level_names': plan.stack_level_names,
        'expand_axis_level_names': plan.expand_axis_level_names,
        'grouped_bar_level_names': plan.grouped_bar_level_names,
        'subplot_y_ranges': [list(r) for r in plan.subplot_y_ranges],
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

        # Reconstruct color map tuples
        color_map = None
        if meta.get('shared_color_map'):
            color_map = {k: tuple(v) for k, v in meta['shared_color_map'].items()}

        return PlotPlan(
            chart_type=meta['chart_type'],
            plot_name=meta['plot_name'],
            total_file_count=meta['total_file_count'],
            file_batches=meta['file_batches'],
            # From memory, so that no handle on the file stays open (a rerun replaces it).
            frame=pl.read_parquet(io.BytesIO(parquet_path.read_bytes())),
            row_levels=meta['row_levels'],
            series=meta['series'],
            subplot_levels=meta['subplot_levels'],
            subplots=[Subplot(**s) for s in meta['subplots']],
            level_orders={level: LevelOrder(**order) for level, order in meta['level_orders'].items()},
            shared_color_map=color_map,
            color_category=meta.get('color_category'),
            color_entity_class=meta.get('color_entity_class'),
            color_bar_level=meta.get('color_bar_level'),
            axis_bounds=meta.get('axis_bounds'),
            layout_type=meta.get('layout_type', ''),
            layout_params=meta.get('layout_params', {}),
            item_level_names=meta.get('item_level_names', []),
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
            stack_level_names=meta.get('stack_level_names', []),
            expand_axis_level_names=meta.get('expand_axis_level_names', []),
            grouped_bar_level_names=meta.get('grouped_bar_level_names', []),
        )

    except Exception as exc:
        logger.warning("Failed to load plot plan %s/%s: %s", result_key, sub_config, exc)
        return None


def _add_y_buffer(lo: float, hi: float, fraction: float = 0.05) -> tuple[float, float]:
    """Add a small buffer to y-axis range so extremes are fully visible."""
    span = hi - lo
    if span == 0:
        return (lo - 0.5, hi + 0.5) if lo == 0 else (lo * 0.95, hi * 1.05)
    return (lo - span * fraction, hi + span * fraction)


# ---------------------------------------------------------------------------
#  Shared by the time and bar planners
# ---------------------------------------------------------------------------

#: ``max_items_per_plot`` of a plot that does not set it.
DEFAULT_MAX_ITEMS = 10


def _chunks(items: list, size: int) -> list[list]:
    """*items* in lists of at most *size* (0: no limit)."""
    return [items[i:i + size] for i in range(0, len(items), size)] if size and items else [items]


def _summed_columns(values: np.ndarray) -> np.ndarray:
    """The sum of the columns of *values* per row, empty where every cell is empty."""
    if values.shape[1] == 1:
        return values[:, 0]
    return np.where(np.isnan(values).all(axis=1), np.nan, np.nansum(values, axis=1))


def _plan_frame(rows: pl.DataFrame, columns: list[np.ndarray]) -> pl.DataFrame:
    """The ``frame`` of a plan with the row labels *rows* and the values of its series in *columns*."""
    return pl.DataFrame([*(column.alias(f'r{i}') for i, column in enumerate(rows.iter_columns())),
                         *(pl.Series(f's{i}', column, dtype=pl.Float64) for i, column in enumerate(columns))],
                        ).with_columns(pl.col(pl.Float64).fill_nan(None))


def _plan_axis_labels(cfg, axis_units, held: Callable[[int], Mapping[str, list[str]]], subplots: list[dict[str, str]],
                      file_batches: list[list[int]]) -> dict:
    """The ``xlabel`` / ``ylabel`` (and, when they differ by file, ``batch_xlabels`` / ``batch_ylabels``) fields of
    a plan: the configured labels filled for MWh without *axis_units*, else filled per subplot of each file.

    *held* gives the distinct labels per level in subplot *i*, *subplots* its label on each subplot level."""
    from flextool.plot_outputs.unit_labels import fill_default

    if axis_units is None:
        return {'xlabel': fill_default(cfg.xlabel), 'ylabel': fill_default(cfg.ylabel)}
    out: dict = {}
    for axis, label in (('x', cfg.xlabel), ('y', cfg.ylabel)):
        per_file = [axis_units.batch_label(label, [(held(i), subplots[i]) for i in batch]) for batch in file_batches]
        first = per_file[0] if per_file else fill_default(label)
        out[f'{axis}label'] = first
        out[f'batch_{axis}labels'] = per_file if any(p != first for p in per_file) else None
    return out
