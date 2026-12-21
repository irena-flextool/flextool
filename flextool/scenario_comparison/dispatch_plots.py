"""Dispatch area plots: render and save stacked-area dispatch plots for nodeGroups and nodes."""

import logging
from typing import NamedTuple

import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np

from flextool import project_paths
from flextool.scenario_comparison.constants import DEFAULT_SPECIAL_COLORS
from flextool.scenario_comparison.data_models import TimeSeriesResults, DispatchMappings
from flextool.scenario_comparison.dispatch_data import (
    prepare_dispatch_data,
    prepare_node_dispatch_data,
)
from flextool.plot_outputs.format_helpers import unique_series_names
from flextool.plot_outputs.plot_lines import draw_stacked_area, plot_line
from flextool.plot_outputs.unit_labels import dispatch_ylabel
from flextool.process_outputs._excel_writer import XLSX_TEXT_OPTIONS
from flextool.process_outputs._sheet_names import excel_sheet_name
from flextool.safe_names import safe_file_component

logger = logging.getLogger(__name__)


def _column_color(col: str, colors: dict) -> object:
    """The color *colors* gives dispatch column *col* (directly, or through its entity's name without the flow
    suffix, :data:`~flextool.plot_outputs.color_template.DISPATCH_FLOW_SUFFIXES`), else a special column's default
    color, else None."""
    from flextool.plot_outputs.color_template import _extract_dispatch_entity_name

    color = colors.get(col)
    if color is None:
        color = colors.get(_extract_dispatch_entity_name(col))
    if color is None:
        color = DEFAULT_SPECIAL_COLORS.get(col)
    return color


def dispatch_column_colors(columns, colors: dict | None) -> list:
    """The colors of the dispatch *columns* of one plot, each clearly different from the others.

    *colors* holds the plot settings' colors (:func:`~flextool.plot_outputs.color_template.resolve_dispatch_colors_and_order`).
    The columns of one entity share its color: the two sides of a mixed column (``_pos`` / ``_neg``) and the two
    sides of its flow (``<unit>`` / ``<unit> consumption``, ``import`` / ``export``, ``discharge`` / ``charge``),
    unless the entity has a ``neg_color`` for its draw side.  The special columns (``LossOfLoad``, ``Charge``,
    …) keep their colors first; then the others, top of the stack first, keep theirs unless too close to one kept
    already; the rest take palette colors (:func:`~flextool.plot_outputs.legend_helpers.assign_distinct_colors`).  The same columns in the
    same order get the same colors, so a nodeGroup keeps its colors across scenarios.
    """
    from flextool.plot_outputs.color_template import _extract_dispatch_entity_name, dispatch_supply_column
    from flextool.plot_outputs.legend_helpers import assign_distinct_colors

    colors = colors or {}
    keyed = []
    for col in (str(c) for c in columns):
        color = _column_color(col, colors)
        if col in DEFAULT_SPECIAL_COLORS:
            keyed.append((('special', col), color, True))
            continue
        name = _extract_dispatch_entity_name(col) or col
        supply = dispatch_supply_column(col)
        own_side = (supply is not None and col in colors
                    and colors[col] != (colors.get(supply) or colors.get(f'{supply}_pos')
                                        or colors.get(_extract_dispatch_entity_name(supply))))
        keyed.append((('neg' if own_side else 'entity', name), color, False))
    # Priority in legend order (the reverse of the stacking order): the top of the stack keeps its color first.
    by_key = assign_distinct_colors(keyed[::-1])
    return [by_key[key] for key, _, _ in keyed]


def _compute_ylim(
    df: pd.DataFrame,
    timeline: tuple[int, int],
    inflow: pd.Series | None = None,
) -> tuple[float, float]:
    """Compute y-axis range from a dispatch DataFrame, including line overlays.

    Accounts for the stacked area, the Curtailed dashed line, and the
    Demand (inflow) solid line so that nothing is clipped.
    """
    df_slice = df.iloc[timeline[0]:timeline[1]]
    plot_cols = [col for col in df.columns if col != 'Curtailed']
    area_slice = df_slice[plot_cols]
    pos_max = area_slice.clip(lower=0).sum(axis=1).max()
    neg_min = area_slice.clip(upper=0).sum(axis=1).min()

    # Include Curtailed line
    if 'Curtailed' in df.columns:
        curtailed_max = df_slice['Curtailed'].max()
        curtailed_min = df_slice['Curtailed'].min()
        pos_max = max(pos_max, curtailed_max)
        neg_min = min(neg_min, curtailed_min)

    # Include Demand (inflow) line
    if inflow is not None and not inflow.empty:
        inflow_slice = inflow.iloc[timeline[0]:timeline[1]]
        pos_max = max(pos_max, inflow_slice.max())
        neg_min = min(neg_min, inflow_slice.min())

    # Guard against a degenerate range. An empty/all-zero/flat dispatch
    # window yields neg_min == pos_max (or NaN from a max()/min() over no
    # rows), which makes ax.set_ylim() emit the "identical low and high
    # ylims" warning and collapse the axis. Fall back to a small
    # non-degenerate band centred on the value so the (empty) plot still
    # renders cleanly.
    if not (np.isfinite(neg_min) and np.isfinite(pos_max)):
        neg_min, pos_max = 0.0, 0.0
    if pos_max - neg_min < 1e-9:
        center = pos_max
        pad = abs(center) * 0.05 if center != 0.0 else 1.0
        neg_min, pos_max = center - pad, center + pad

    return (float(neg_min), float(pos_max))


def _set_step_ticks(ax, index: pd.Index) -> None:
    """Label the x axis (row positions) with the time steps, and the periods below them.

    The rows are ``(period, time)`` steps in timeline order (``time`` alone in
    old outputs).  A gap row at a timeline break carries the label of the row
    before it and gets no label.  When the window covers several periods, the
    first step of each period is marked with the period name on a second row.
    """
    from matplotlib.ticker import FuncFormatter

    names = [str(n).lower() if n is not None else None for n in index.names]
    if 'time' not in names:
        return
    times = index.get_level_values(names.index('time')).astype(str).to_numpy()
    repeated = np.zeros(len(index), dtype=bool)
    repeated[1:] = index[1:] == index[:-1]
    labels = np.where(repeated, '', times)

    def _label(x, _pos):
        i = int(round(x))
        return labels[i] if abs(x - i) < 1e-9 and 0 <= i < len(labels) else ''

    ax.xaxis.set_major_formatter(FuncFormatter(_label))
    ax.set_xlabel('time')
    if 'period' in names and len(index):
        periods = index.get_level_values(names.index('period')).astype(str).to_numpy()
        starts = np.flatnonzero(np.r_[True, periods[1:] != periods[:-1]])
        if len(starts) > 1:
            period_axis = ax.secondary_xaxis(-0.1)
            period_axis.set_xticks(starts, labels=periods[starts])
            period_axis.tick_params(length=0)
            period_axis.spines['bottom'].set_visible(False)
            ax.set_xlabel('')


#: The dispatch and ramp-envelope figures: a drawing area 2.8 in tall (the preferred, maximum height on screen)
#: with 0.8 in below it for the step labels and 0.4 in above it for the title, 4 in in all.
STEP_PLOT_HEIGHT_IN = 4.0
STEP_PLOT_DRAWING_IN = 2.8
STEP_PLOT_BELOW_IN = 0.8


class StepPlotLayout(NamedTuple):
    """The size of a dispatch or ramp-envelope figure in inches and its axes rectangle (fractions of the figure)."""

    width: float
    height: float
    rect: tuple[float, float, float, float]


def step_plot_layout(area: tuple[float | None, float | None] | None, width_in: float, left: float,
                     axes_width: float) -> StepPlotLayout:
    """The layout of a dispatch or ramp-envelope figure, *width_in* inches wide with its axes from *left* over
    *axes_width* of it (fractions; the y-label and tick labels to the left, the legend to the right), on a plot
    area ``(width, height)`` inches (``None``: a file written to disk).

    The drawing area is a maximum in both directions: its width shrinks, in whole tenths of an inch and not below
    :data:`~flextool.plot_outputs.fit_area.MIN_DRAWING_WIDTH_IN`, and its height (2.8 in) not below
    :data:`~flextool.plot_outputs.fit_area.MIN_FREE_LENGTH_IN`, until the figure fits (smaller areas scroll); the
    margins, labels, legend and title keep their size in inches.  An area that holds the whole figure (or none):
    *width_in* × 4 in, the axes from 0.2 to 0.9 of the height.
    """
    from flextool.plot_outputs.fit_area import MIN_DRAWING_WIDTH_IN, MIN_FREE_LENGTH_IN, fitted_length

    max_width_in, max_height_in = area or (None, None)
    fig_w, x0, ax_w = width_in, left, axes_width
    if max_width_in is not None:
        left_in = left * width_in
        fixed_w = width_in - axes_width * width_in
        drawing = fitted_length(axes_width * width_in, MIN_DRAWING_WIDTH_IN, lambda d: d + fixed_w, max_width_in)
        if drawing is not None:
            fig_w = drawing + fixed_w
            x0, ax_w = left_in / fig_w, drawing / fig_w
    fig_h, y0, ax_h = STEP_PLOT_HEIGHT_IN, 0.2, 0.7
    if max_height_in is not None:
        fixed_h = STEP_PLOT_HEIGHT_IN - STEP_PLOT_DRAWING_IN
        drawing = fitted_length(STEP_PLOT_DRAWING_IN, MIN_FREE_LENGTH_IN, lambda d: d + fixed_h, max_height_in)
        if drawing is not None:
            fig_h = drawing + fixed_h
            y0, ax_h = STEP_PLOT_BELOW_IN / fig_h, drawing / fig_h
    return StepPlotLayout(fig_w, fig_h, (x0, y0, ax_w, ax_h))


def new_step_figure(area: tuple[float | None, float | None] | None, width_in: float, left: float,
                    axes_width: float) -> tuple[Figure, Axes]:
    """A dispatch or ramp-envelope figure and its axes laid out by :func:`step_plot_layout`.  The figure keeps the
    configured size as ``flextool_step_size`` ``(width_in, left, axes_width)``: the result viewer re-fits it to a
    resized plot area."""
    layout = step_plot_layout(area, width_in, left, axes_width)
    fig = Figure(figsize=(layout.width, layout.height))
    fig.flextool_step_size = (width_in, left, axes_width)
    return fig, fig.add_axes(list(layout.rect))


def _build_dispatch_figure(
    df_dispatch: pd.DataFrame,
    inflow_series: pd.Series | None,
    title: str,
    ylabel: str = "MWh/h",
    colors: dict | None = None,
    timeline: tuple[int, int] = (0, 168),
    ylim: tuple[float, float] | None = None,
    break_times: pd.MultiIndex | None = None,
    area: tuple[float | None, float | None] | None = None,
) -> plt.Figure | None:
    """Build a dispatch stacked-area Figure and return it (without saving or closing).

    Returns None if there's nothing to plot.  *area* (the plot area's ``(width, height)`` in inches on screen) fits
    the drawing area to it (:func:`step_plot_layout`).
    """
    from flextool.plot_outputs.format_helpers import has_timeline_breaks, insert_timeline_breaks

    # Colors of the stacked columns ('Curtailed' is drawn as a line)
    plot_cols = [col for col in df_dispatch.columns if col != 'Curtailed']
    plot_colors = dispatch_column_colors(plot_cols, colors)

    # Slice to timeline
    df_plot = df_dispatch.iloc[timeline[0]:timeline[1]]

    # Insert NaN rows at timeline breaks for visual gaps
    if has_timeline_breaks(break_times):
        df_plot = insert_timeline_breaks(df_plot, break_times)
        if inflow_series is not None:
            inflow_series = insert_timeline_breaks(
                inflow_series.iloc[timeline[0]:timeline[1]].to_frame(), break_times
            ).iloc[:, 0]

    # Check if there's anything to plot (area, curtailed, or demand); solver noise is exactly 0 in the results
    has_area = bool(plot_cols) and not (df_plot[plot_cols].select_dtypes(include='number').abs() == 0).all().all()
    has_curtailed = 'Curtailed' in df_dispatch.columns and (df_plot['Curtailed'].abs() > 0).any()
    has_demand = inflow_series is not None and not inflow_series.empty
    if not has_area and not has_curtailed and not has_demand:
        return None

    # Estimate legend width to size figure appropriately
    all_labels = list(plot_cols)
    if has_curtailed:
        all_labels.append('Curtailed')
    if has_demand:
        all_labels.append('Demand')
    max_label_len = max((len(str(label)) for label in all_labels), default=0)
    legend_width_in = max(1.5, max_label_len * 0.08 + 0.6)

    plot_width = 10
    fig_width = plot_width + legend_width_in + 0.3
    # Position axes to leave room for legend on the right
    left_margin = 0.08
    right_margin = (legend_width_in + 0.2) / fig_width
    fig, ax = new_step_figure(area, fig_width, left_margin, 1.0 - left_margin - right_margin)

    # Plot area chart.  A timeline-break row (all NaN) is a gap: nothing is
    # drawn there (pandas' stacked plot.area filled it with 0).  The x axis is
    # the row position; _set_step_ticks labels it with the steps.
    if has_area:
        draw_stacked_area(ax, df_plot[plot_cols].reset_index(drop=True), plot_colors)

    # Use integer x-positions for line overlays so NaN gap rows create visible gaps
    # (matching the area chart's internal integer positioning)
    x_positions = np.arange(len(df_plot))

    # Plot curtailed as dashed line
    if has_curtailed:
        curtailed = df_plot['Curtailed']
        plot_line(ax, x_positions, curtailed.values, linestyle='--', color='red', linewidth=1, label='Curtailed')

    # Plot demand line
    if has_demand:
        if has_timeline_breaks(break_times):
            inflow_plot = inflow_series
        else:
            inflow_plot = inflow_series.iloc[timeline[0]:timeline[1]]
        plot_line(ax, np.arange(len(inflow_plot)), inflow_plot.values, linestyle='solid', color='black', linewidth=1.5, label='Demand')

    ax.axhline(y=0, color='black', linestyle=':', linewidth=0.5)
    _set_step_ticks(ax, df_plot.index)

    ax.set_ylabel(ylabel)
    ax.set_title(title)

    if ylim:
        ax.set_ylim(ylim)

    # No x margin (as pandas' plot.area).  Last: set_xlim turns the x
    # autoscale off, so nothing drawn after it can widen the axis.
    if len(df_plot) > 1:
        ax.set_xlim(0, len(df_plot) - 1)

    # Legend — read top-to-bottom to match the VISUAL stack.  The area draw
    # order is neg-block (stacks down, first = nearest axis = top of the
    # negative area) then pos-block (stacks up, first = nearest axis = bottom
    # of the positive area).  A blanket reversal makes positives read
    # top-to-bottom but leaves negatives upside-down, so build the order per
    # sign: positives reversed (top-most positive first), negatives as-is
    # (top-most negative first), with the line overlays (Demand / Curtailed) on
    # top.
    handles, labels = ax.get_legend_handles_labels()
    line_labels = {'Curtailed', 'Demand'}
    pos_h, neg_h, line_h = [], [], []
    for h, lbl in zip(handles, labels):
        if lbl in line_labels or lbl not in df_plot.columns:
            line_h.append((h, lbl))
        elif (df_plot[lbl].fillna(0) < 0).any():
            neg_h.append((h, lbl))
        else:
            pos_h.append((h, lbl))
    ordered = line_h + pos_h[::-1] + neg_h
    ax.legend(
        [h for h, _ in ordered], [lbl for _, lbl in ordered],
        bbox_to_anchor=(1.05, 1), loc='upper left',
    )

    return fig


def dispatch_plot_data(
    df_dispatch: pd.DataFrame,
    inflow_series: pd.Series | None,
    timeline: tuple[int, int],
) -> pd.DataFrame:
    """The data drawn in one dispatch plot: the time window of the flows plus the demand line.

    Rows are the ``(period, time)`` steps of the window, written as the ``period`` and ``time`` columns (no gap
    rows at timeline breaks); columns are the stacked flows and ``Curtailed`` as plotted, then the demand line as
    ``Demand`` (its legend label).  When a flow column is already called ``Demand``, the line is
    ``Demand (line)`` (then ``Demand (line) 2``, ...).  A flow whose name is an index column (``period``,
    ``time``) is written as ``<name> (series)``.  Empty cells stay empty.
    """
    out = df_dispatch.iloc[timeline[0]:timeline[1]]
    index_part = pd.DataFrame(index=out.index).reset_index()
    names = unique_series_names([str(c) for c in out.columns], {str(c) for c in index_part.columns})
    out = out.set_axis(names, axis=1)
    if inflow_series is not None and not inflow_series.empty:
        name = 'Demand'
        n = 1
        while name in out.columns or name in index_part.columns:
            name = 'Demand (line)' if n == 1 else f'Demand (line) {n}'
            n += 1
        inflow = inflow_series.iloc[timeline[0]:timeline[1]]
        if len(inflow) == len(out):
            out[name] = inflow.to_numpy()
        else:
            out[name] = inflow.reindex(out.index)
    return pd.concat([index_part, out.reset_index(drop=True)], axis=1)


def plot_dispatch_area(
    df_dispatch: pd.DataFrame,
    inflow_series: pd.Series | None,
    output_path: str | Path,
    title: str,
    ylabel: str = "MWh/h",
    colors: dict | None = None,
    timeline: tuple[int, int] = (0, 168),
    show_plot: bool = False,
    ylim: tuple[float, float] | None = None,
    break_times: pd.MultiIndex | None = None,
    write_plot_data: bool = False,
) -> None:
    """Create a stacked area dispatch plot with demand line.

    With *write_plot_data*, also write the plotted window as a CSV with the same stem
    (see :func:`dispatch_plot_data`).
    """
    fig = _build_dispatch_figure(
        df_dispatch, inflow_series, title,
        ylabel=ylabel, colors=colors, timeline=timeline,
        ylim=ylim, break_times=break_times,
    )
    if fig is None:
        return

    # Save (bbox_inches='tight' in savefig handles layout)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format='png', bbox_inches='tight', dpi=150)
    if write_plot_data:
        csv_path = output_path.with_suffix('.csv')
        try:
            dispatch_plot_data(df_dispatch, inflow_series, timeline).to_csv(
                csv_path, index=False, float_format='%.8g', encoding='utf-8',
            )
        except Exception as exc:  # an opt-in side output must never stop the plotting
            logger.warning("Plot data CSV %s not written: %s", csv_path, exc)

    if show_plot:
        plt.show()
    plt.close(fig)


def compute_dispatch_metadata_for_scenario(
    results: TimeSeriesResults,
    mappings: DispatchMappings,
    scenario: str,
    timeline: tuple[int, int] = (0, 168),
) -> dict:
    """Compute dispatch ylims + column order for ONE scenario.

    Returns a dict suitable for JSON serialization::

        {
            "nodeGroups": {
                "GroupName": {
                    "ylim": [ymin, ymax],
                    "columns": ["col1", "col2", ...]
                },
                ...
            }
        }

    No margin is applied here; downstream union code adds it. Call sites
    persist this to ``<project>/output_parquet/<scenario>/_dispatch_metadata.json``.
    """
    dispatch_groups_df = mappings.dispatch_groups
    node_groups: list[str] = []
    if dispatch_groups_df is not None and not dispatch_groups_df.empty:
        node_groups = list(dispatch_groups_df['group'].unique())

    meta: dict = {"nodeGroups": {}}
    for ng in node_groups:
        df_dispatch, inflow = prepare_dispatch_data(
            results, mappings, scenario, ng,
        )
        if df_dispatch is not None and not df_dispatch.empty:
            ymin, ymax = _compute_ylim(df_dispatch, timeline, inflow)
            meta["nodeGroups"][ng] = {
                "ylim": [float(ymin), float(ymax)],
                "columns": [str(c) for c in df_dispatch.columns],
            }
    return meta


def _fold_per_scenario_metadata(
    per_scen_meta: dict,
    ng_ylims: dict[str, tuple[float, float]],
    ng_columns: dict[str, list[str]],
) -> None:
    """Fold a per-scenario metadata dict into running ylims/columns dicts.

    Mutates *ng_ylims* and *ng_columns* in place with the union (min/max
    ylim, columns extended in first-seen order).  No margin is applied
    here — callers add the margin once after folding all scenarios.
    """
    for ng, entry in per_scen_meta.get("nodeGroups", {}).items():
        ylim = entry.get("ylim")
        columns = entry.get("columns") or []
        if not ylim or len(ylim) < 2:
            continue
        ymin, ymax = float(ylim[0]), float(ylim[1])
        if ng in ng_ylims:
            ng_ylims[ng] = (
                min(ng_ylims[ng][0], ymin),
                max(ng_ylims[ng][1], ymax),
            )
            for col in columns:
                if col not in ng_columns[ng]:
                    ng_columns[ng].append(col)
        else:
            ng_ylims[ng] = (ymin, ymax)
            ng_columns[ng] = list(columns)


def compute_dispatch_metadata(
    results: TimeSeriesResults,
    mappings: DispatchMappings,
    scenarios: list[str],
    timeline: tuple[int, int] = (0, 168),
) -> dict:
    """Compute cross-scenario ylims and column order per nodeGroup.

    Returns a dict suitable for JSON serialization::

        {
            "nodeGroups": {
                "GroupName": {
                    "ylim": [ymin, ymax],
                    "columns": ["col1", "col2", ...]
                },
                ...
            }
        }
    """
    ng_ylims: dict[str, tuple[float, float]] = {}
    ng_columns: dict[str, list[str]] = {}

    for scenario in scenarios:
        per_scen = compute_dispatch_metadata_for_scenario(
            results, mappings, scenario, timeline,
        )
        _fold_per_scenario_metadata(per_scen, ng_ylims, ng_columns)

    # Add margin
    for key, (ymin, ymax) in ng_ylims.items():
        margin = (ymax - ymin) * 0.05
        ng_ylims[key] = (ymin - margin, ymax + margin)

    meta: dict = {"nodeGroups": {}}
    for ng, ylim in ng_ylims.items():
        meta["nodeGroups"][ng] = {
            "ylim": list(ylim),
            "columns": ng_columns.get(ng, []),
        }
    return meta


def union_dispatch_metadata(
    project_path: Path,
    scenarios: list[str],
    margin_fraction: float = 0.05,
) -> dict:
    """Union per-scenario _dispatch_metadata.json files into a single
    cross-scenario manifest.

    Reads ``<project>/output_parquet/<scenario>/_dispatch_metadata.json``
    for each scenario in *scenarios*; missing files contribute nothing
    (silently skipped).

    Returns a dict matching the same schema as ``compute_dispatch_metadata``
    (with the 5% ylim margin applied at the union level), or
    ``{"nodeGroups": {}}`` if no per-scenario files exist.
    """
    import json as _json

    project_path = Path(project_path)
    ng_ylims: dict[str, tuple[float, float]] = {}
    ng_columns: dict[str, list[str]] = {}

    for scenario in scenarios:
        meta_path = (
            project_paths.parquet_dir(project_path) / scenario / "_dispatch_metadata.json"
        )
        if not meta_path.is_file():
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                per_scen = _json.load(f)
        except (OSError, _json.JSONDecodeError):
            continue
        if not isinstance(per_scen, dict):
            continue
        _fold_per_scenario_metadata(per_scen, ng_ylims, ng_columns)

    # Add margin at the union level
    for key, (ymin, ymax) in ng_ylims.items():
        margin = (ymax - ymin) * margin_fraction
        ng_ylims[key] = (ymin - margin, ymax + margin)

    meta: dict = {"nodeGroups": {}}
    for ng, ylim in ng_ylims.items():
        meta["nodeGroups"][ng] = {
            "ylim": list(ylim),
            "columns": ng_columns.get(ng, []),
        }
    return meta


def create_dispatch_plots(
    results: TimeSeriesResults,
    mappings: DispatchMappings,
    plot_dir: str | Path,
    scenarios: list[str],
    show_plot: bool = False,
    write_xlsx: bool = False,
    plot_rows: list[int] | tuple[int, int] | None = None,
    break_times: pd.MultiIndex | dict[str, pd.MultiIndex] | None = None,
    debug: bool = False,
    settings_path: str | Path | None = None,
    write_plot_data: bool = False,
    unit_ctx: dict | None = None,
) -> None:
    """Create dispatch plots for all nodeGroups (and, in debug, all nodes), and their ramp envelope and ramp
    frequency plots (:func:`~flextool.scenario_comparison.ramp_plots.create_ramp_plots`).

    *unit_ctx* (``{scenario: UnitContext}``) gives each plot's y-axis the unit of its node or the nodeGroup's
    members (:func:`~flextool.plot_outputs.unit_labels.dispatch_ylabel`; ``MWh/h`` for MWh nodes).

    nodeGroup dispatch plots are always generated.  Per-node dispatch plots
    are generated for ALL nodes that have dispatch data (discovered from the
    results, never curated) ONLY when *debug* is true; otherwise no node
    plots are produced.  There is no persisted node selection.

    *scenarios* is the run's scenario set (the data-derived dispatch tags),
    passed in by the caller; there is no longer a ``config.yaml`` fallback.

    *settings_path* is the already-resolved ``plot_settings.yaml`` path (the
    orchestrator resolves it against the derived project root).  When omitted
    it is resolved from ``plot_dir.parent`` — the legacy assumption that the
    comparison output dir lives directly under the project root.
    
    *write_plot_data* also writes each plot's drawn data as a CSV with the
    PNG's stem (see :func:`dispatch_plot_data`).

    *break_times*: the ``(period, time)`` break steps, as ``{scenario: breaks}``
    (each scenario's own plot breaks where its own timeline does) or one set for
    all scenarios.
    """
    plot_dir = Path(plot_dir)

    # Dispatch colors + stacking order now come from the project's
    # ``plot_settings.yaml`` (``entities`` for per-entity flows, new
    # ``categories.dispatch`` block for the special tokens), resolved by
    # ``resolve_dispatch_colors_and_order``.  This replaces the legacy
    # ``config['positive'|'negative']`` parsing.  The template path is the
    # caller-supplied *settings_path* (resolved against the derived project
    # root) or, as a fallback, resolved from the parent of *plot_dir*.
    #
    # ``colors`` / ``config_order`` keep the same shape as before so the
    # downstream ``prepare_dispatch_data`` → ``_order_dispatch_columns`` →
    # render interface is unchanged.  ``colors`` is resolved once the union
    # of actual dispatch columns is known (after the first / ylim pass);
    # special-token colors and the entity ordering do not depend on the
    # data, only the per-column color resolution does.
    from flextool.plot_outputs.color_template import (
        load_color_template,
        resolve_dispatch_colors_and_order,
        resolve_plot_settings_path,
        template_entity_names,
    )

    if settings_path is None:
        settings_path = resolve_plot_settings_path(plot_dir.parent)
    template = load_color_template(settings_path)

    # ``config_order`` (entity stacking order) depends only on the template's
    # entity file order, not on the data, so resolve it once up front and use
    # it identically in the ylim pass and the plot pass.  ``colors`` needs the
    # actual column names (composite / node-level columns resolve to an entity
    # name), so it is resolved after the union of columns is known (below).
    # Resolving config_order from the template entity names keeps the two
    # passes byte-consistent; per-column colors are filled in afterwards.
    _, config_order = resolve_dispatch_colors_and_order(
        template, template_entity_names(template),
    )
    colors: dict[str, str] = {}

    # Time window comes from ``plot_rows`` (GUI/CLI, derived from
    # ``PlotSettings.start_time``/``duration``); a sane default covers the
    # rare path where the caller omits it (the old ``config.yaml``
    # ``time_to_plot`` source is gone).
    if plot_rows and len(plot_rows) >= 2:
        timeline = (int(plot_rows[0]), int(plot_rows[1]) + 1)  # plot_rows is inclusive
    else:
        timeline = (0, 168)

    # Get nodeGroups from data (dispatch_groups mapping), not config
    dispatch_groups_df = mappings.dispatch_groups
    node_groups: list[str] = []
    if dispatch_groups_df is not None and not dispatch_groups_df.empty:
        node_groups = list(dispatch_groups_df['group'].unique())

    excel_data: dict[str, pd.DataFrame] = {}

    # First pass: collect y-axis ranges + column order.  ylims are keyed
    # PER (scenario, group/node) so each plot scales to its own scenario's
    # dispatch — unioning ylims across scenarios of very different magnitude
    # (e.g. a represented-period solve vs an 8760 h trade-only snapshot
    # ~1000x larger) would force the smaller scenario onto the larger one's
    # axis and flatten it.  Columns stay keyed by group/node (unioned across
    # scenarios) so the legend / stacking order is consistent between plots.
    ng_ylims: dict[tuple[str, str], tuple[float, float]] = {}
    node_ylims: dict[tuple[str, str], tuple[float, float]] = {}
    ng_columns: dict[str, list[str]] = {}
    node_columns: dict[str, list[str]] = {}
    # No node curation: ``config['nodes']`` is no longer consumed.  Per-node
    # dispatch is a debug-only convenience covering ALL nodes that have
    # dispatch data (discovered from the results), and is skipped entirely
    # when ``debug`` is false.
    from flextool.scenario_comparison.dispatch_data import (
        available_dispatch_nodes,
    )
    nodes = available_dispatch_nodes(results) if debug else []

    for scenario in scenarios:
        for ng in node_groups:
            df_dispatch, inflow = prepare_dispatch_data(
                results, mappings, scenario, ng,
                colors=colors, config_order=config_order,
            )
            if df_dispatch is not None and not df_dispatch.empty:
                ymin, ymax = _compute_ylim(df_dispatch, timeline, inflow)
                # ylim: per (scenario, group) — each plot scales to itself.
                ng_ylims[(scenario, ng)] = (ymin, ymax)
                # columns: unioned per group for consistent legend/stacking.
                if ng in ng_columns:
                    for col in df_dispatch.columns:
                        if col not in ng_columns[ng]:
                            ng_columns[ng].append(col)
                else:
                    ng_columns[ng] = list(df_dispatch.columns)

        for node in nodes:
            df_node, inflow_node = prepare_node_dispatch_data(
                results, scenario, node
            )
            if df_node is not None and not df_node.empty:
                ymin, ymax = _compute_ylim(df_node, timeline, inflow_node)
                node_ylims[(scenario, node)] = (ymin, ymax)
                if node in node_columns:
                    for col in df_node.columns:
                        if col not in node_columns[node]:
                            node_columns[node].append(col)
                else:
                    node_columns[node] = list(df_node.columns)

    # Add small margin to y-axis limits
    for key, (ymin, ymax) in ng_ylims.items():
        margin = (ymax - ymin) * 0.05
        ng_ylims[key] = (ymin - margin, ymax + margin)
    for key, (ymin, ymax) in node_ylims.items():
        margin = (ymax - ymin) * 0.05
        node_ylims[key] = (ymin - margin, ymax + margin)

    # Resolve per-column colors now that the union of dispatch columns
    # (nodeGroup + node, base + split parts) is known.  Special tokens map to
    # ``categories.dispatch`` (== the old DEFAULT_SPECIAL_COLORS); entity /
    # composite / node-level columns map to ``entities``; anything unresolved
    # takes a palette color in ``dispatch_column_colors`` when the plot is drawn.
    union_columns: list[str] = []
    seen_cols: set[str] = set()
    for col_list in list(ng_columns.values()) + list(node_columns.values()):
        for col in col_list:
            scol = str(col)
            if scol not in seen_cols:
                seen_cols.add(scol)
                union_columns.append(scol)
    resolved_colors, _ = resolve_dispatch_colors_and_order(template, union_columns)
    colors = resolved_colors

    for scenario in scenarios:
        print(f"Creating dispatch plots for scenario: {scenario}")
        scenario_breaks = (
            break_times.get(scenario) if isinstance(break_times, dict) else break_times
        )

        # Plot nodeGroup dispatches
        for ng in node_groups:
            df_dispatch, inflow = prepare_dispatch_data(
                results, mappings, scenario, ng,
                colors=colors, config_order=config_order,
            )

            has_dispatch = df_dispatch is not None and not df_dispatch.empty
            has_demand = inflow is not None and not inflow.empty
            if has_dispatch or has_demand:
                if df_dispatch is None or df_dispatch.empty:
                    # Create a minimal DataFrame so plot_dispatch_area can
                    # draw the demand line even when there are no supply flows.
                    idx = inflow.index if has_demand else pd.RangeIndex(1)
                    df_dispatch = pd.DataFrame(index=idx)
                # Ensure consistent columns across scenarios for same nodeGroup.
                # Build the missing columns in one DataFrame and concat once;
                # the per-column ``df_dispatch[col] = 0.0`` loop triggered a
                # pandas PerformanceWarning about frame fragmentation when
                # ng_columns[ng] had many entries.
                if ng in ng_columns:
                    missing = [
                        c for c in ng_columns[ng]
                        if c not in df_dispatch.columns
                    ]
                    if missing:
                        zeros = pd.DataFrame(
                            0.0, index=df_dispatch.index, columns=missing,
                        )
                        df_dispatch = pd.concat(
                            [df_dispatch, zeros], axis=1,
                        )
                    df_dispatch = df_dispatch[ng_columns[ng]]
                output_path = plot_dir / safe_file_component(f"dispatch_nodeGroup_{ng}_{scenario}.png")
                plot_dispatch_area(
                    df_dispatch, inflow, output_path,
                    title=f"{ng} - {scenario}",
                    ylabel=dispatch_ylabel((unit_ctx or {}).get(scenario), group=ng),
                    colors=colors,
                    timeline=timeline,
                    show_plot=show_plot,
                    ylim=ng_ylims.get((scenario, ng)),
                    break_times=scenario_breaks,
                    write_plot_data=write_plot_data,
                )

                if write_xlsx:
                    excel_data[f"{ng}_{scenario}"] = df_dispatch
            else:
                print(f"  No dispatch data for nodeGroup {ng}")

        # Plot individual node dispatches
        for node in nodes:
            df_node, inflow_node = prepare_node_dispatch_data(
                results, scenario, node
            )
            has_node_dispatch = df_node is not None and not df_node.empty
            has_node_demand = inflow_node is not None and not inflow_node.empty
            if has_node_dispatch or has_node_demand:
                if df_node is None or df_node.empty:
                    idx = inflow_node.index if has_node_demand else pd.RangeIndex(1)
                    df_node = pd.DataFrame(index=idx)
                # Ensure consistent columns across scenarios for same node.
                # Same fragmentation fix as the nodeGroup branch above —
                # build missing zero-columns in one DataFrame + concat once
                # instead of per-column ``df_node[col] = 0.0`` assignment.
                if node in node_columns:
                    missing = [
                        c for c in node_columns[node]
                        if c not in df_node.columns
                    ]
                    if missing:
                        zeros = pd.DataFrame(
                            0.0, index=df_node.index, columns=missing,
                        )
                        df_node = pd.concat([df_node, zeros], axis=1)
                    df_node = df_node[node_columns[node]]
                output_path = plot_dir / safe_file_component(f"dispatch_node_{node}_{scenario}.png")
                plot_dispatch_area(
                    df_node, inflow_node, output_path,
                    title=f"{node} - {scenario}",
                    ylabel=dispatch_ylabel((unit_ctx or {}).get(scenario), node=node),
                    colors=colors,
                    timeline=timeline,
                    show_plot=show_plot,
                    ylim=node_ylims.get((scenario, node)),
                    break_times=scenario_breaks,
                    write_plot_data=write_plot_data,
                )
                if write_xlsx:
                    excel_data[f"node_{node}_{scenario}"] = df_node
            else:
                print(f"  No dispatch data for node {node}")

    # Ramp envelope and ramp frequency plots of the same nodeGroups (and, in debug, nodes).
    from flextool.scenario_comparison.ramp_plots import create_ramp_plots

    create_ramp_plots(
        results, plot_dir, scenarios, groups=node_groups, nodes=nodes,
        plot_rows=plot_rows, break_times=break_times, template=template,
        write_plot_data=write_plot_data, unit_ctx=unit_ctx,
    )

    # Write Excel file
    if write_xlsx and excel_data:
        excel_path = plot_dir / "dispatch_data.xlsx"
        used_sheet_names: set[str] = set()
        # Strings as text: a name starting with '=' is not made a formula (XLSX_TEXT_OPTIONS).
        with pd.ExcelWriter(excel_path, engine='xlsxwriter', engine_kwargs=XLSX_TEXT_OPTIONS) as writer:
            for name, df in excel_data.items():
                # At most 31 characters and distinct without regard to case (two long node names could collide).
                sheet_name = excel_sheet_name(name, used_sheet_names)
                # merge_cells=False: every row shows its period
                df.to_excel(writer, sheet_name=sheet_name, merge_cells=False)
        print(f"Wrote dispatch data to {excel_path}")
