"""Ramp envelope plots: the envelope over time and the ramp histogram (#25).

The tables are ``node_ramp_envelope_dt_ep`` / ``nodeGroup_ramp_envelope_dt_gp`` (``(period, time)`` rows,
``(entity, band)`` columns per scenario; row t is the transition t → t⁺, MW), ``timestep_hours_dt`` (hours a year
of each step, the histogram weight) and ``transition_hours_dt`` ((Δt + Δt⁺)/2 of each row's transition, h).

* Envelope (:func:`build_ramp_envelope_figure`): the up bands stacked above 0, the down bands below (units
  nearest 0, then storage, VRE, connections; colours :func:`ramp_band_colors`), the demand ramp as a solid and
  the net-load ramp as a dotted line over them; empty rows (no single next step) and timeline breaks are gaps.
* Histogram (:func:`build_ramp_histogram_figure`), per entity and period: the demand rate and the net-load rate
  x = line / ((Δt + Δt⁺)/2) [MW/h] of every compared scenario as step histograms weighted by the hours a year
  [h/year], on one bin set per plot (:func:`ramp_histogram_bins`, spec §2.11); vertical lines at the smallest
  up room and the smallest down room over the shown rows of every scenario, per transition divided by the same
  (Δt + Δt⁺)/2 (:func:`room_lines`).
"""
from __future__ import annotations

import logging
import math
from collections.abc import Collection
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib.figure import Figure

from flextool import units_of_measure as uom
from flextool.common_utils.viewer_failures import ViewerFailures
from flextool.plot_outputs.format_helpers import DrawnTable, write_plot_data_csv
from flextool.process_outputs.calc_ramp_envelope import DOWN_BANDS, UP_BANDS
from flextool.result_table import ResultTable
from flextool.safe_names import safe_file_component
from flextool.scenario_comparison.step_frames import drawn_table, insert_timeline_breaks, matrix, window

logger = logging.getLogger(__name__)

#: The band keys in stacking order (units nearest the axis); a band ``<key>_up`` / ``<key>_down`` of the table.
RAMP_BAND_KEYS = ("units", "storage", "vre", "connections")
#: Legend label of each band key.
RAMP_BAND_LABELS = {"units": "Units", "storage": "Storage", "vre": "VRE", "connections": "Connections"}
#: The two histogram series: (band of the envelope table, legend label).
RATE_SERIES = (("ramp_net_load", "net load"), ("ramp_demand", "demand"))
#: The lines of the envelope plot, in legend order: (band of the envelope table, legend label, line style, width).
ENVELOPE_LINES = (("ramp_demand", "Demand ramp", "solid", 1.8), ("ramp_net_load", "Net load ramp", "dotted", 1.8))
#: The plot-settings colour section of the envelope's bands and lines.
RAMP_COLOR_CATEGORY = "ramp_envelope_bands"
#: The y-axis note of the envelope plot (row t is the change from t toward the next step).
ENVELOPE_AXIS_NOTE = "change toward the next step"
#: Default number of bins across [−M, M] the bin width is rounded up from (spec §2.11: w ≥ 2M/40).
_BIN_DIVISOR = 40.0
_REL_TOL = 1e-9
#: The ramp frequency figure: 10 in wide, of which 1 in for the y-label and tick labels; one subplot row per period,
#: a drawing area 2.2 in tall (the preferred, maximum height on screen) with 1 in for the row's title, tick labels and
#: x-label, and 0.8 in for the figure: 3.2 in a period + 0.8 in.
HISTOGRAM_WIDTH_IN = 10.0
HISTOGRAM_SIDE_IN = 1.0
HISTOGRAM_DRAWING_IN = 2.2
HISTOGRAM_ROW_TEXT_IN = 1.0
HISTOGRAM_FIGURE_TEXT_IN = 0.8


# ── Data ─────────────────────────────────────────────────────────────────────────────────────────────────────


def entity_kind_table(kind: str) -> str:
    """The envelope table of an entity kind (``"node"`` / ``"group"``)."""
    return "node_ramp_envelope_dt_ep" if kind == "node" else "nodeGroup_ramp_envelope_dt_gp"


def scenario_table(results, name: str, scenario: str) -> ResultTable | None:
    """The table *name* of *scenario* alone (``TimeSeriesResults.of_scenario``), ``None`` when absent or without a cell."""
    table = results.of_scenario(name, scenario)
    return None if table is None or table.is_empty else table


def entity_bands(table: ResultTable | None, entity: str) -> ResultTable | None:
    """The envelope of *entity*, a column per band, from a scenario's envelope *table* (:func:`scenario_table`); ``None`` when
    the table has no envelope for it."""
    if table is None:
        return None
    level = table.columns.columns[0]
    if entity not in table.columns[level]:
        return None
    return table.where(columns=pl.col(level) == entity).without_first_level()


def hours_at(table: ResultTable | None, rows: pl.DataFrame) -> ResultTable:
    """The hours of a scenario's ``transition_hours_dt`` ((Δt + Δt⁺)/2 of each step, h) or ``timestep_hours_dt`` (the hours a year
    of each step, the weight in the histogram) *table* at *rows*; empty where unknown (results written before the table
    existed)."""
    if table is None or not table.values.width:
        return ResultTable.total(rows, pl.Series([None] * rows.height, dtype=pl.Float64))
    return ResultTable.total(rows, table.on_rows(rows, missing="empty").values["c0"])


def _bands(envelope: ResultTable, bands) -> np.ndarray:
    """The *bands* of an entity's *envelope*, a column per band; NaN where empty or when the envelope has no such band."""
    return matrix(_with_bands(envelope, bands))


def _with_bands(envelope: ResultTable, bands) -> ResultTable:
    return envelope.pick(pl.DataFrame({envelope.columns.columns[0]: list(bands)}), missing="empty")


def ramp_rates(envelope: ResultTable, transition: ResultTable) -> dict[str, np.ndarray]:
    """The net-load and demand rates of each row, line / ((Δt + Δt⁺)/2) [MW/h], by band (``ramp_net_load``,
    ``ramp_demand``); NaN where the row is empty."""
    bands = [band for band, _ in RATE_SERIES]
    rates = _with_bands(envelope, bands).ratio(transition, missing="empty")
    return dict(zip(bands, matrix(rates).T, strict=True))


# ── Histogram ────────────────────────────────────────────────────────────────────────────────────────────────


def _bin_width(m: float) -> float:
    """The smallest 1·10ᵏ, 2·10ᵏ or 5·10ᵏ that is ≥ 2M/40."""
    target = 2.0 * m / _BIN_DIVISOR
    k = math.floor(math.log10(target))
    candidates = np.array([mult * 10.0 ** e for e in (k - 1, k, k + 1) for mult in (1.0, 2.0, 5.0)])
    return float(candidates[candidates >= target * (1.0 - _REL_TOL)].min())


def ramp_histogram_bins(series) -> np.ndarray | None:
    """The bin edges of one histogram plot (spec §2.11), shared by every series in *series* (iterables of rates;
    NaN dropped).

    M = max |x| over all of them; w = the smallest 1·10ᵏ, 2·10ᵏ or 5·10ᵏ ≥ 2M/40; bins k = −K…K, bin k =
    [(k − ½)·w, (k + ½)·w) with K = ⌈M/w − ½⌉, so one bin is centred on 0 and the bins span at least [−M, M]; the
    last bin is closed on both sides (:func:`ramp_histogram`).  M = 0: one bin [−½, ½].  No values: ``None``."""
    parts = [np.asarray(s, dtype=float).ravel() for s in series]
    values = np.concatenate(parts) if parts else np.zeros(0)
    values = values[~np.isnan(values)]
    if not len(values):
        return None
    m = float(np.abs(values).max())
    if m == 0.0:
        return np.array([-0.5, 0.5])
    w = _bin_width(m)
    n_half = max(0, math.ceil(m / w - 0.5 - _REL_TOL))
    return (np.arange(-n_half, n_half + 2) - 0.5) * w


def ramp_histogram(values, weights, edges: np.ndarray) -> np.ndarray:
    """Σ weight of the values in each bin of *edges* (bins closed on the left, open on the right, the last bin
    closed on both sides); rows with a NaN value or weight are dropped."""
    x = np.asarray(values, dtype=float).ravel()
    wgt = np.asarray(weights, dtype=float).ravel()
    keep = ~np.isnan(x) & ~np.isnan(wgt)
    n_bins = len(edges) - 1
    at = np.clip(np.searchsorted(edges, x[keep], side="right") - 1, 0, n_bins - 1)
    return np.bincount(at, weights=wgt[keep], minlength=n_bins).astype(float)


def room_lines(envelopes, transitions) -> tuple[float, float]:
    """``(up, down)``: the smallest up room (Σ up bands) and the smallest down room (Σ down bands, negative) over
    the filled rows of every envelope, each row divided by its (Δt + Δt⁺)/2 [MW/h]; NaN without rows."""
    rooms = []
    for bands in (UP_BANDS, DOWN_BANDS):
        rates = [np.zeros(0)]
        for envelope, transition in zip(envelopes, transitions):
            if envelope is not None:
                room = _bands(envelope, bands)
                room = np.where(np.isnan(room).all(axis=1), np.nan, np.nansum(room, axis=1))
                rates.append(room / matrix(transition.on_rows(envelope.rows, missing="empty"))[:, 0])
        rooms.append(np.concatenate(rates))
    up, down = (rates[~np.isnan(rates)] for rates in rooms)
    return (float(up.min()) if len(up) else math.nan, float(down.max()) if len(down) else math.nan)


def histogram_data(envelopes: dict, transitions: dict, weights: dict) -> dict:
    """The histograms of one entity, per period: ``{period: {"edges", "hours" {(scenario, series): array},
    "room" (up, down)}}``.  *envelopes* (:func:`entity_bands`), *transitions* and *weights* (:func:`hours_at`) are keyed by
    scenario (one entity); a period without any rate gets no entry."""
    envelopes = {scenario: envelope for scenario, envelope in envelopes.items() if envelope is not None}
    # The periods in first-seen order over the envelopes.
    periods = dict.fromkeys(period for envelope in envelopes.values() for period in envelope.rows["period"].unique(maintain_order=True))
    out = {}
    for period in periods:
        rates, envs, trans, wgts = {}, [], [], {}
        for scenario, envelope in envelopes.items():
            of_period = envelope.where(rows=pl.col("period") == period)
            if not of_period.rows.height:
                continue
            transition = transitions[scenario].on_rows(of_period.rows, missing="empty")
            rates[scenario] = ramp_rates(of_period, transition)
            wgts[scenario] = matrix(weights[scenario].on_rows(of_period.rows, missing="empty"))
            envs.append(of_period)
            trans.append(transition)
        edges = ramp_histogram_bins([r[band] for r in rates.values() for band, _ in RATE_SERIES])
        if edges is None:
            continue
        hours = {(scenario, band): ramp_histogram(rate[band], wgts[scenario], edges)
                 for scenario, rate in rates.items() for band, _ in RATE_SERIES}
        out[period] = {"edges": edges, "hours": hours, "room": room_lines(envs, trans)}
    return out


# ── Colours and labels ───────────────────────────────────────────────────────────────────────────────────────


def ramp_band_colors(template: dict | None) -> dict:
    """The colour of each band key (``units``, ..., one for its up and its down part) and line
    (``ramp_demand``, ``ramp_net_load``) of the envelope: ``categories.ramp_envelope_bands`` of the plot-settings
    *template* (the bundled one without a template or when the template has no such section,
    :func:`~flextool.plot_outputs.color_template.category_section`); a key it does not list is grey."""
    from flextool.plot_outputs.color_template import load_color_template, resolve_label_color

    template = template or load_color_template()
    out = {}
    for key in (*RAMP_BAND_KEYS, *(band for band, _, _, _ in ENVELOPE_LINES)):
        color = resolve_label_color(key, template, category=RAMP_COLOR_CATEGORY)
        out[key] = color if color is not None else "gray"
    return out


def ramp_rate_unit(ctx, *, group: str | None = None, node: str | None = None) -> str:
    """The rate unit of the node or the group's members (``MW`` for MWh nodes; mixed for a group over nodes of
    different units)."""
    if ctx is None or ctx.is_default:
        return uom.fill("{R}", uom.DEFAULT_A)
    nodes = (node,) if node is not None else tuple(ctx.group_nodes.get(str(group), ()))
    return uom.fill("{R}", uom.units_of(nodes, ctx.node_units))


def _per_hour(unit: str) -> str:
    return unit if unit == uom.MIXED_UOM else f"{unit}/h"


# ── Figures ──────────────────────────────────────────────────────────────────────────────────────────────────


def drawn_envelope(envelope: ResultTable, timeline: tuple[int, int]) -> ResultTable:
    """The drawn data of one envelope plot: the rows of the window, the band columns and the two lines."""
    return window(_with_bands(envelope, [*UP_BANDS, *DOWN_BANDS, "ramp_net_load", "ramp_demand"]), timeline)


def build_ramp_envelope_figure(
    envelope: ResultTable,
    title: str,
    unit: str = "MW",
    colors: dict | None = None,
    timeline: tuple[int, int] = (0, 168),
    break_times: Collection[tuple[str, str]] | None = None,
    keep_plot_data: bool = False,
    area: tuple[float | None, float | None] | None = None,
) -> Figure | None:
    """The envelope of one entity in one scenario over the rows ``timeline`` (positions); ``None`` when the
    window has no filled row.  With *keep_plot_data* the drawn table is kept for
    :func:`~flextool.plot_outputs.format_helpers.write_plot_data_csv`.  *area* (the plot area's ``(width, height)``
    in inches on screen) fits the drawing area to it
    (:func:`~flextool.scenario_comparison.dispatch_plots.step_plot_layout`)."""
    from flextool.scenario_comparison.dispatch_plots import _set_step_ticks, new_step_figure

    colors = colors or ramp_band_colors(None)
    data = drawn_envelope(envelope, timeline)
    if np.isnan(matrix(data)).all():
        return None
    plot = insert_timeline_breaks(data, break_times)
    fig, ax = new_step_figure(area, 12.0, 0.08, 0.74)
    _draw_envelope_steps(ax, plot, colors)
    ax.axhline(0.0, color="black", linestyle=":", linewidth=0.5)
    _set_step_ticks(ax, plot.rows)
    ax.set_ylabel(f"{unit}, {ENVELOPE_AXIS_NOTE}")
    ax.set_title(title)
    ax.set_xlim(0, plot.rows.height)
    # The bands from the outermost (connections) to the innermost (units), then the two lines.
    handles, labels = ax.get_legend_handles_labels()
    line_labels = [label for _, label, _, _ in ENVELOPE_LINES]
    lines = [(h, lbl) for h, lbl in zip(handles, labels) if lbl in line_labels]
    areas = [(h, lbl) for h, lbl in zip(handles, labels) if lbl not in line_labels]
    ordered = areas[::-1] + lines
    ax.legend([h for h, _ in ordered], [lbl for _, lbl in ordered], bbox_to_anchor=(1.02, 1), loc="upper left")
    if keep_plot_data:
        fig.flextool_plot_batch = [drawn_table(None, data)]
    return fig


def _draw_envelope_steps(ax, plot: ResultTable, colors: dict) -> None:
    """Draw the envelope rows as steps: row i (the transition from step i to the next) spans x ∈ [i, i + 1).  The
    up bands stack above 0 and the down bands below it in band order (units nearest the axis), a band's up and
    down part in its colour (*colors*, :func:`ramp_band_colors`; one legend entry per band); the demand ramp
    is a solid line, the net-load ramp a dotted one.  An empty row (no single next step, a timeline-break gap row) is a gap."""
    n = plot.rows.height
    x = np.arange(n + 1)
    drawn = ~np.isnan(_bands(plot, [*UP_BANDS, *DOWN_BANDS])).all(axis=1)
    # A row's step runs to x = i + 1: the point after a drawn row is in its region too.
    where = np.append(drawn, False) | np.append(False, drawn)

    def ext(values: np.ndarray) -> np.ndarray:
        return np.append(values, values[-1] if n else 0.0)

    for bands, legend in ((UP_BANDS, True), (DOWN_BANDS, False)):
        base = np.zeros(n)
        for band, values in zip(bands, _bands(plot, bands).T, strict=True):
            key = band.rsplit("_", 1)[0]
            top = base + np.nan_to_num(values, nan=0.0)
            ax.fill_between(x, ext(base), ext(top), where=where, step="post", color=colors[key], linewidth=0,
                            label=RAMP_BAND_LABELS[key] if legend else None)
            base = top
    lines = _bands(plot, [band for band, _, _, _ in ENVELOPE_LINES]).T
    for (band, label, style, width), values in zip(ENVELOPE_LINES, lines, strict=True):
        ax.step(x, ext(values), where="post", color=colors[band], linestyle=style,
                linewidth=width, label=label)


def drawn_histogram(title: str, period_data: dict) -> DrawnTable:
    """The drawn data of one histogram subplot: one row per bin (``bin_from``, ``bin_to``), the hours a year of
    each ``scenario | series`` and the two room lines."""
    edges = period_data["edges"].tolist()
    labels = dict(RATE_SERIES)
    series = {f"{scenario} | {labels[band]} [h/year]": hours.tolist() for (scenario, band), hours in period_data["hours"].items()}
    for name, room in zip(("smallest up room", "smallest down room"), period_data["room"], strict=True):
        series[name] = [room] * (len(edges) - 1)
    return DrawnTable(title, ["bin_from", "bin_to"], list(zip(edges[:-1], edges[1:])), list(series), list(series.values()))


def _histogram_height(rows: int, drawing: float) -> float:
    return rows * (drawing + HISTOGRAM_ROW_TEXT_IN) + HISTOGRAM_FIGURE_TEXT_IN


def ramp_histogram_pages(n_periods: int, max_height_in: float | None) -> list[list[int]]:
    """The periods (positions) of each page of a ramp frequency figure of *n_periods* periods on a plot area
    *max_height_in* inches tall: all on one page when they fit at the shortest drawing height
    (:data:`~flextool.plot_outputs.fit_area.MIN_FREE_LENGTH_IN`), else as many per page as fit (at least one).
    ``None`` (a file written to disk): one page."""
    from flextool.plot_outputs.fit_area import MIN_FREE_LENGTH_IN

    rows = n_periods
    if max_height_in is not None and n_periods > 1 and \
            _histogram_height(n_periods, MIN_FREE_LENGTH_IN) > max_height_in + 1e-9:
        rows = next((r for r in range(n_periods - 1, 0, -1)
                     if _histogram_height(r, MIN_FREE_LENGTH_IN) <= max_height_in + 1e-9), 1)
    return [list(range(start, min(start + rows, n_periods))) for start in range(0, max(n_periods, 1), rows or 1)]


def ramp_histogram_size(n_rows: int, area: tuple[float | None, float | None] | None) -> tuple[float, float]:
    """``(width, height)`` in inches of a ramp frequency figure of *n_rows* periods on a plot area ``(width,
    height)`` (``None``: a file written to disk, 10 in × 3.2 in a period + 0.8 in).  The drawing area is a maximum:
    its width shrinks to the area, not below :data:`~flextool.plot_outputs.fit_area.MIN_DRAWING_WIDTH_IN`, and its
    height not below :data:`~flextool.plot_outputs.fit_area.MIN_FREE_LENGTH_IN` (whole tenths of an inch); the text
    keeps its size."""
    from flextool.plot_outputs.fit_area import MIN_DRAWING_WIDTH_IN, MIN_FREE_LENGTH_IN, fitted_length

    max_width_in, max_height_in = area or (None, None)
    width, height = HISTOGRAM_WIDTH_IN, 3.2 * n_rows + 0.8
    if max_width_in is not None:
        drawing = fitted_length(HISTOGRAM_WIDTH_IN - HISTOGRAM_SIDE_IN, MIN_DRAWING_WIDTH_IN,
                                lambda d: d + HISTOGRAM_SIDE_IN, max_width_in)
        if drawing is not None:
            width = drawing + HISTOGRAM_SIDE_IN
    if max_height_in is not None:
        drawing = fitted_length(HISTOGRAM_DRAWING_IN, MIN_FREE_LENGTH_IN, lambda d: _histogram_height(n_rows, d),
                                max_height_in)
        if drawing is not None:
            height = _histogram_height(n_rows, drawing)
    return width, height


def build_ramp_histogram_figure(
    data: dict,
    title: str,
    unit: str = "MW",
    scenario_colors: dict | None = None,
    keep_plot_data: bool = False,
    area: tuple[float | None, float | None] | None = None,
    periods: list[int] | None = None,
) -> Figure | None:
    """The ramp histograms of one entity (:func:`histogram_data`): one subplot per period, a step histogram per
    scenario and series (net load solid, demand dashed), the room lines dotted.  ``None`` without data.

    *periods* (positions in *data*; default all) are the periods drawn: a page of :func:`ramp_histogram_pages`.
    *area* (the plot area's ``(width, height)`` in inches on screen) fits the figure to it
    (:func:`ramp_histogram_size`)."""
    if not data:
        return None
    import matplotlib.pyplot as plt

    all_periods = list(data)
    periods = all_periods if periods is None else [all_periods[i] for i in periods]
    scenarios: list = []
    for period_data in data.values():
        for scenario, _band in period_data["hours"]:
            if scenario not in scenarios:
                scenarios.append(scenario)
    palette = plt.cm.tab10(np.linspace(0, 1, 10))
    colors = {s: (scenario_colors or {}).get(s) or palette[i % 10] for i, s in enumerate(scenarios)}
    fig = Figure(figsize=ramp_histogram_size(len(periods), area))
    axes = fig.subplots(len(periods), 1, squeeze=False)[:, 0]
    rate_unit = _per_hour(unit)
    for ax, period in zip(axes, periods):
        period_data = data[period]
        edges = period_data["edges"]
        for scenario in scenarios:
            for band, label in RATE_SERIES:
                hours = period_data["hours"].get((scenario, band))
                if hours is None:
                    continue
                name = f"{scenario}: {label}" if len(scenarios) > 1 else label
                ax.stairs(hours, edges, color=colors[scenario], linewidth=1.5,
                          linestyle="solid" if band == "ramp_net_load" else "dashed", label=name)
        up, down = period_data["room"]
        if not math.isnan(up):
            ax.axvline(up, color="gray", linestyle=":", linewidth=1.2, label=f"smallest up room {up:.4g}")
        if not math.isnan(down):
            ax.axvline(down, color="gray", linestyle="-.", linewidth=1.2, label=f"smallest down room {down:.4g}")
        ax.set_title(f"{title} — {period}" if len(all_periods) > 1 else title)
        ax.set_xlabel(f"Ramp rate toward the next step ({rate_unit})")
        ax.set_ylabel("h/year")
        ax.legend(loc="upper right", fontsize="small")
    fig.tight_layout()
    if keep_plot_data:
        fig.flextool_plot_batch = [drawn_histogram(str(period), data[period]) for period in periods]
    return fig


def _save(fig: Figure, path: Path, write_plot_data: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", bbox_inches="tight", dpi=150)
    if write_plot_data:
        write_plot_data_csv(fig, path)


def create_ramp_plots(
    results,
    plot_dir: str | Path,
    scenarios: list[str],
    groups: list[str],
    nodes: list[str],
    plot_rows: list[int] | tuple[int, int] | None = None,
    break_times: Collection[tuple[str, str]] | dict | None = None,
    template: dict | None = None,
    write_plot_data: bool = False,
    unit_ctx: dict | None = None,
    failures: ViewerFailures | None = None,
) -> list[Path]:
    """The comparison run's ramp plots: per dispatch group in *groups* and per node in *nodes* (the caller lists
    nodes only with the all-nodes option), an envelope PNG per scenario (``ramp_envelope_<kind>_<entity>_
    <scenario>.png``, the rows of *plot_rows*) and one histogram PNG over all scenarios
    (``ramp_frequency_<kind>_<entity>.png``); with *write_plot_data* each also as a CSV.  Returns the paths.
    A plot that cannot be made is collected in *failures*, or raised at the end."""
    plot_dir = Path(plot_dir)
    collected = failures if failures is not None else ViewerFailures(f"the ramp plots in {plot_dir}")
    timeline = ((int(plot_rows[0]), int(plot_rows[1]) + 1) if plot_rows and len(plot_rows) >= 2 else (0, 168))
    colors = ramp_band_colors(template)
    from flextool.plot_outputs.color_template import resolve_label_color

    scenario_colors = {s: resolve_label_color(s, template or {}, scenario=True) for s in scenarios}
    written: list[Path] = []
    # Each scenario's own tables are taken once, not per entity.
    trans_tables = {s: scenario_table(results, "transition_hours_dt", s) for s in scenarios}
    weight_tables = {s: scenario_table(results, "timestep_hours_dt", s) for s in scenarios}
    for kind, entities, file_kind in (("group", groups, "nodeGroup"), ("node", nodes, "node")):
        if not entities:
            continue
        env_tables = {s: scenario_table(results, entity_kind_table(kind), s) for s in scenarios}
        for entity in entities:
            envelopes, trans, weights = {}, {}, {}
            for scenario in scenarios:
                with collected.item(f"the ramp envelope plot of {file_kind} '{entity}' in scenario '{scenario}'"):
                    env = entity_bands(env_tables[scenario], entity)
                    if env is None:
                        continue
                    envelopes[scenario] = env
                    trans[scenario] = hours_at(trans_tables[scenario], env.rows)
                    weights[scenario] = hours_at(weight_tables[scenario], env.rows)
                    ctx = (unit_ctx or {}).get(scenario)
                    unit = ramp_rate_unit(ctx, **{kind: entity})
                    breaks = break_times.get(scenario) if isinstance(break_times, dict) else break_times
                    fig = build_ramp_envelope_figure(env, f"{entity} - {scenario}: ramp envelope", unit=unit,
                                                     colors=colors, timeline=timeline, break_times=breaks,
                                                     keep_plot_data=write_plot_data)
                    if fig is not None:
                        path = plot_dir / safe_file_component(f"ramp_envelope_{file_kind}_{entity}_{scenario}.png")
                        _save(fig, path, write_plot_data)
                        written.append(path)
            if not envelopes:
                continue
            with collected.item(f"the ramp frequency plot of {file_kind} '{entity}'"):
                ctx = (unit_ctx or {}).get(next(iter(envelopes)))
                fig = build_ramp_histogram_figure(histogram_data(envelopes, trans, weights),
                                                  f"{entity}: ramp frequency", unit=ramp_rate_unit(ctx, **{kind: entity}),
                                                  scenario_colors=scenario_colors, keep_plot_data=write_plot_data)
                if fig is not None:
                    path = plot_dir / safe_file_component(f"ramp_frequency_{file_kind}_{entity}.png")
                    _save(fig, path, write_plot_data)
                    written.append(path)
    if failures is None:
        collected.raise_collected()
    return written
