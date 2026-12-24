"""Today's plot plans as :class:`~plot_snapshot_parts.plan_form.PlanForm`, and as figures.

The one file of ``tools/plot_snapshot.py`` that knows how a plan is stored (time charts: a polars frame with one column
per series and a catalogue of the series and subplots; bar charts: a pandas frame with selectors) and how
``build_figure_from_plan`` is called.  A change of the plan's storage replaces the bodies of
:func:`read_plans`, :func:`plan_form` and :func:`plan_figures`, not their results: the forms of an unchanged plan stay
equal to a snapshot taken before the change.

The order of the series in a form is the order the renderers draw them in: legend colours first
(``shared_color_map``), the others after them in column order.  In a bar chart, columns that no drawn level tells apart are
summed as the renderer sums them, except that a sum without any value stays empty.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from .plan_form import PlanForm

#: ``PlotPlan`` fields copied to the form's ``meta``.  Left out: what the form itself holds, the level positions (the
#: level names are in), and the time labels, which are the rows.
META = ("color_category", "color_entity_class", "color_bar_level", "axis_bounds", "layout_type", "layout_params",
        "subplots_per_row", "legend_position", "xlabel", "ylabel", "batch_xlabels", "batch_ylabels", "bar_orientation",
        "axis_tick_format", "always_include_zero_in_axis", "value_label", "base_bar_length",
        "skip_data_with_only_zeroes", "time_bars", "fixed_layout", "subplot_y_ranges", "stack_level_names",
        "expand_axis_level_names", "grouped_bar_level_names", "item_level_names")


def read_plans(plan_dir: Path) -> Iterator[tuple[str, str, object]]:
    """``(result key, sub-config, PlotPlan)`` of every plan saved in *plan_dir*, in the order of its list.  Raises when
    a plan file is not listed or a listed one cannot be read: a snapshot never leaves a plan out silently."""
    from flextool.plot_outputs.plan import load_plot_plan
    from flextool.plot_outputs.plan._model import _plan_prefix

    unread = {p.name for p in plan_dir.glob("*_plan.json")}
    for key, sub in json.loads((plan_dir / "_availability.json").read_text(encoding="utf-8"))["available"]:
        file = f"{_plan_prefix(key, sub)}_plan.json"
        if file not in unread:
            continue                    # listed as available, saved per file member (or without a plan)
        plan = load_plot_plan(plan_dir, key, sub)
        if plan is None:
            raise RuntimeError(f"{plan_dir / file} cannot be read as a plan")
        unread.discard(file)
        yield key, sub, plan
    if unread:
        raise RuntimeError(f"plans of {plan_dir} not in _availability.json: {sorted(unread)}")


def _names(index: pd.Index) -> list[str]:
    return [str(n) if n is not None else f"level_{i}" for i, n in enumerate(index.names)]


def _keys(index: pd.Index) -> list[tuple]:
    return list(index) if isinstance(index, pd.MultiIndex) else [(v,) for v in index]


def _labels(index: pd.Index) -> list[list[str]]:
    return [[str(v) for v in key] for key in _keys(index)]


def _picked(columns: pd.Index, levels: list) -> list[tuple]:
    """Per column its values of *levels* (names); a single-level axis is that level whatever it is called."""
    if not isinstance(columns, pd.MultiIndex):
        return [(v,) if levels else () for v in columns]
    at = [list(columns.names).index(level) for level in levels]
    return [tuple(key[i] for i in at) for key in columns]


def _drawn_bars(frame: pd.DataFrame, plan) -> tuple[list[tuple], np.ndarray]:
    """The series of one bar subplot in drawing order and their values."""
    outer = _picked(frame.columns, plan.expand_axis_level_names)
    inner = _picked(frame.columns, plan.grouped_bar_level_names or plan.stack_level_names)

    def label(item: tuple) -> str:                      # the label the renderer looks up in the colour map
        return " | ".join(str(v) for v in item)

    rank = {k: i for i, k in enumerate(plan.shared_color_map or {})}
    first = {item: i for i, item in reversed(list(enumerate(inner)))}
    group = {g: i for i, g in enumerate(dict.fromkeys(outer))}
    series = sorted(dict.fromkeys(zip(outer, inner, strict=True)),
                    key=lambda s: (group[s[0]], rank.get(label(s[1]), len(rank)), first[s[1]]))
    data = frame.to_numpy(dtype=float)
    columns: dict[tuple, list[int]] = {}
    for i, key in enumerate(zip(outer, inner, strict=True)):
        columns.setdefault(key, []).append(i)
    out = np.full((len(frame), len(series)), np.nan)
    for c, key in enumerate(series):
        part = data[:, columns[key]]
        out[:, c] = part[:, 0] if part.shape[1] == 1 else np.where(
            np.isnan(part).all(axis=1), np.nan, np.nansum(part, axis=1))
    return [(*g, *item) for g, item in series], out


def _level_names(plan, levels: list) -> list[str]:
    """The names of the column *levels* of the bar chart *plan*, which names them by position when its columns have one
    level."""
    columns = plan.processed_df.columns
    if isinstance(columns, pd.MultiIndex):
        return [str(n) for n in levels]
    return [_names(columns)[0] for _ in levels]


def plan_form(key: str, sub: str, plan) -> PlanForm:
    file_of = {i: f for f, batch in enumerate(plan.file_batches) for i in batch}
    own, values = (_bar_form if plan.chart_type == "bar" else _time_form)(f"{key}/{sub}", plan)
    for i, subplot in enumerate(own["subplots"]):
        subplot["file"] = file_of[i]
    info = {
        "result_key": key, "sub_config": sub, "chart_type": plan.chart_type, "title": plan.plot_name, **own,
        "legend": [[str(k), [float(c) for c in v]] for k, v in (plan.shared_color_map or {}).items()],
        "meta": {name: getattr(plan, name) for name in META} | own["meta"],
    }
    if plan.batch_titles is not None:
        info["batch_titles"] = plan.batch_titles
    return PlanForm(json.loads(json.dumps(info)), values)


def _bar_form(name: str, plan) -> tuple[dict, list[np.ndarray]]:
    """The part of the form that comes from the data of a bar chart, and its matrices."""
    from flextool.plot_outputs.plan._render import subplot_frames

    # a joined plan has the file member as an outer column level, which subplot_frames takes off
    names = _names(plan.processed_df.columns)[int(plan.joined_members):]
    subplots, values = [], []
    for i, (title, frame) in enumerate(subplot_frames(plan, list(range(len(plan.effective_plot_specs))))):
        held = {tuple(str(c[lvl]) for lvl in plan.sub_levels) for c in _keys(frame.columns)}
        if len(held) != 1:
            raise RuntimeError(f"{name}: subplot {i} ({title}) holds {len(held)} subplot values: {sorted(held)}")
        series, data = _drawn_bars(frame, plan)
        subplots.append({"title": title, "sub": list(held.pop()), "rows": _labels(frame.index),
                         "series": [[str(v) for v in s] for s in series]})
        values.append(data)
    return {
        "row_levels": _names(plan.processed_df.index),
        "rows": None,
        "series_levels": _level_names(
            plan, [*plan.expand_axis_level_names, *(plan.grouped_bar_level_names or plan.stack_level_names)]),
        "subplot_levels": [names[lvl] for lvl in plan.sub_levels],
        "subplots": subplots,
        "meta": {name: _level_names(plan, getattr(plan, name)) for name in META if name.endswith("_level_names")},
    }, values


def _time_form(name: str, plan) -> tuple[dict, list[np.ndarray]]:
    """The part of the form that comes from the data of a time chart, and its matrices.  What the frame holds beside the
    series of the subplots, or a series that two subplots show, raises: it would not be in the form."""
    labels = [f"r{i}" for i in range(len(plan.row_levels))]
    shown = [i for sub in plan.subplots for i in sub.series]
    if sorted(shown) != list(range(len(plan.series))) or plan.frame.columns != [
            *labels, *(f"s{i}" for i in range(len(plan.series)))]:
        raise RuntimeError(f"{name}: the frame has the columns {plan.frame.columns}, the subplots the series {shown}")
    rank = {k: i for i, k in enumerate(plan.shared_color_map or {})}

    def label(item: list[str]) -> str:                  # the label the renderer looks up in the colour map
        return item[0] if len(item) == 1 else str(tuple(item))

    subplots, values = [], []
    for sub in plan.subplots:
        order = sorted(sub.series, key=lambda i: rank.get(label(plan.series[i]), len(rank)))
        subplots.append({"title": sub.title, "sub": sub.values, "rows": None, "series": [plan.series[i] for i in order]})
        values.append(plan.frame.select([f"s{i}" for i in order]).to_numpy())
    return {
        "row_levels": plan.row_levels,
        "rows": [list(row) for row in plan.frame.select(labels).iter_rows()],
        "series_levels": plan.item_level_names,
        "subplot_levels": plan.subplot_levels,
        "subplots": subplots,
        "meta": {},
    }, values


def plan_figures(plan, window: tuple[int, int] | None) -> Iterator[tuple[object, list[list[str]]]]:
    """Every file of *plan* drawn by ``build_figure_from_plan``, with the rows of its plot-data CSV (the header first).
    *window*: the time rows shown (``None``: all).

    The rows are the ones ``write_plot_data_csv`` writes for a PNG: the subplot's level is in the title, not in the
    column headers, and the all-empty bar rows of a subplot are left out."""
    from flextool.plot_outputs.format_helpers import frame_table, plot_data_rows
    from flextool.plot_outputs.plan import build_figure_from_plan
    from flextool.plot_outputs.plan._render import subplot_frames, subplot_tables

    for index in range(plan.total_file_count):
        figure = build_figure_from_plan(plan, index, window)
        if figure is None:
            continue
        if plan.chart_type != "bar":
            rows = slice(None) if window is None else slice(*window)
            yield figure, plot_data_rows(subplot_tables(plan, plan.file_batches[index], rows))
            continue
        batch = []
        for title, frame in subplot_frames(plan, plan.file_batches[index]):
            if isinstance(frame.columns, pd.MultiIndex) and 0 < len(plan.sub_levels) < frame.columns.nlevels:
                frame = frame.droplevel(plan.sub_levels, axis=1)
            batch.append(frame_table(title, frame))
        yield figure, plot_data_rows(batch)
