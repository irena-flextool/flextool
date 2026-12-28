"""Today's plot plans as :class:`~plot_snapshot_parts.plan_form.PlanForm`, and as figures.

The one file of ``tools/plot_snapshot.py`` that knows how a plan is stored (a polars frame with one column
per series, and a catalogue of the series and subplots) and how
``build_figure_from_plan`` is called.  A change of the plan's storage replaces the bodies of
:func:`read_plans`, :func:`plan_form` and :func:`plan_figures`, not their results: the forms of an unchanged plan stay
equal to a snapshot taken before the change.

The order of the series in a form is the order the renderers draw them in: legend colours first
(``shared_color_map``), the others after them in column order.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np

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


def _checked_frame(name: str, plan) -> list[str]:
    """The label columns of the plan's frame.  What the frame holds beside them and the series of the subplots raises: it
    would not be in the form."""
    labels = [f"r{i}" for i in range(len(plan.row_levels))]
    shown = {i for sub in plan.subplots for i in sub.series}
    if shown != set(range(len(plan.series))) or plan.frame.columns != [
            *labels, *(f"s{i}" for i in range(len(plan.series)))]:
        raise RuntimeError(f"{name}: the frame has the columns {plan.frame.columns}, the subplots the series {shown}")
    return labels


def _level(name: str) -> str:
    """The form's name of a level: a column level without a name is ``level_<i>``, as a row level is."""
    return re.sub(r"^column_(level_\d+)$", r"\1", name)


def _bar_form(name: str, plan) -> tuple[dict, list[np.ndarray]]:
    """The part of the form that comes from the data of a bar chart, and its matrices.  The drawing order of the series: the
    outer bar labels as they come, then the items in the order of the colour map (the others after them).  A bar label
    that is empty in every subplot is shown nowhere and is not in the form."""
    labels = _checked_frame(name, plan)
    outer, inner = plan.expand_axis_level_names, plan.grouped_bar_level_names or plan.stack_level_names
    if plan.item_level_names != [*outer, *inner]:
        raise RuntimeError(f"{name}: the series have the levels {plan.item_level_names}, not {outer} and {inner}")
    rank = {k: i for i, k in enumerate(plan.shared_color_map or {})}
    subplots, values = [], []
    for sub in plan.subplots:
        groups = list(dict.fromkeys(tuple(plan.series[i][:len(outer)]) for i in sub.series))
        order = sorted(sub.series, key=lambda i: (
            groups.index(tuple(plan.series[i][:len(outer)])), rank.get(" | ".join(plan.series[i][len(outer):]), len(rank))))
        part = plan.frame[sub.rows]
        subplots.append({"title": sub.title, "sub": sub.values, "rows": [list(row) for row in part.select(labels).iter_rows()],
                         "series": [plan.series[i] for i in order], "color_label": sub.color_label})
        values.append(part.select([f"s{i}" for i in order]).to_numpy())
    return {
        "row_levels": [_level(n) for n in plan.row_levels],
        "rows": None,
        "series_levels": [_level(n) for n in plan.item_level_names],
        "subplot_levels": [_level(n) for n in plan.subplot_levels],
        "subplots": subplots,
        "meta": {"item_level_names": [],        # they are the series levels
                 **{name: [_level(n) for n in getattr(plan, name)] for name in META if name.endswith("_level_names")
                    and name != "item_level_names"}},
    }, values


def _time_form(name: str, plan) -> tuple[dict, list[np.ndarray]]:
    """The part of the form that comes from the data of a time chart, and its matrices.  A series that two subplots show
    raises."""
    labels = _checked_frame(name, plan)
    if sum(len(sub.series) for sub in plan.subplots) != len(plan.series):
        raise RuntimeError(f"{name}: some series are in two subplots")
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
    from flextool.plot_outputs.format_helpers import plot_data_rows
    from flextool.plot_outputs.plan import build_figure_from_plan
    from flextool.plot_outputs.plan._render import subplot_tables

    rows = slice(None) if window is None else slice(*window)
    for index in range(plan.total_file_count):
        figure = build_figure_from_plan(plan, index, window)
        if figure is not None:
            yield figure, plot_data_rows(subplot_tables(plan, plan.file_batches[index], rows))
