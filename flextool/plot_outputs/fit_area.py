"""Fitting a plot plan's figure to the result viewer's plot area.

On screen the configured sizes of a plan are maximums: :func:`fit_to_area` gives the subplot columns, drawing width
and free vertical length a file is drawn with on a plot area, :func:`page_to_area` splits a file whose subplot rows
do not fit into pages.  A plot written to a file passes no area and keeps the configured sizes.
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, NamedTuple

if TYPE_CHECKING:
    from flextool.plot_outputs.plan import PlotPlan


#: The narrowest drawing area, in inches, a figure is shrunk to on screen (:func:`fit_to_area`): about six
#: 10-pt tick labels side by side.  Below it the plot area gets a horizontal scroll bar instead.
MIN_DRAWING_WIDTH_IN = 3.0
#: The shortest free vertical length, in inches, a figure is shrunk to on screen (:func:`fit_to_area`): the
#: subplot height of a line / stack figure, the value axis of a vertical-bar figure.  Below it a file is shown as
#: pages of fewer subplot rows (:func:`page_to_area`), and a single row taller than the area scrolls.
MIN_FREE_LENGTH_IN = 2.0


class AreaFit(NamedTuple):
    """How a figure is drawn on a plot area (:func:`fit_to_area`): the subplot columns, and the drawing width and
    free vertical length in inches (``None``: as configured)."""

    columns: int
    width: float | None
    height: float | None


def fitted_length(preferred: float, minimum: float, size_of: Callable[[float], float], limit: float) -> float | None:
    """The longest length, at most *preferred* and in whole tenths of an inch (rounded down, so a resize redraws only
    when the fit changes by a tenth), at which *size_of* (the figure's size for a length) is within *limit*.

    ``None`` when *preferred* fits (or is not longer than *minimum*: never grown).  When nothing fits, the longest length
    whose size is that of *minimum*.
    """
    limit = max(limit, size_of(minimum))        # what no length can fit (a legend, the labels) does not shrink it
    if preferred <= minimum or size_of(preferred) <= limit + 1e-9:
        return None
    for tenths in range(math.floor(preferred * 10 + 1e-9), math.ceil(minimum * 10 - 1e-9), -1):
        length = tenths / 10
        if length < preferred and size_of(length) <= limit + 1e-9:
            return length
    return minimum


def _file_ylabel(plan: PlotPlan, file_index: int):
    return (plan.batch_ylabels[file_index] if plan.batch_ylabels and file_index < len(plan.batch_ylabels)
            else plan.ylabel)


def _file_xlabel(plan: PlotPlan, file_index: int):
    return (plan.batch_xlabels[file_index] if plan.batch_xlabels and file_index < len(plan.batch_xlabels)
            else plan.xlabel)


def _height_model(plan: PlotPlan, file_index: int) -> tuple[float, Callable[[int, float], float]] | None:
    """``(preferred free length, height(rows, free length))`` of file *file_index* of *plan*, for the figures whose
    height has a free length: line / stack subplots and vertical bars.  ``None`` for the others (horizontal bars:
    their height is bars times a text-sized slot)."""
    batch = plan.file_batches[file_index]
    has_xlabel = bool(_file_xlabel(plan, file_index))
    if plan.chart_type in ('lines', 'stack') and plan.layout_type == 'line':
        from flextool.plot_outputs.plot_lines import _line_figure_height
        from flextool.plot_outputs.subplot_helpers import LineLayoutParams

        layout = LineLayoutParams(**plan.layout_params)
        has_titles = any(plan.subplots[i].title is not None for i in batch)
        return layout.subplot_height, lambda rows, h: _line_figure_height(
            replace(layout, subplot_height=h), rows, has_titles, has_xlabel)
    if plan.chart_type == 'bar' and plan.layout_type == 'bar' and plan.bar_orientation == 'vertical':
        from flextool.plot_outputs.plot_bars import _vertical_bar_figure_height
        from flextool.plot_outputs.subplot_helpers import BarLayoutParams

        layout = BarLayoutParams(**plan.layout_params)
        return layout.base_bar_length, lambda rows, b: _vertical_bar_figure_height(
            replace(layout, base_bar_length=b), rows, has_xlabel)
    return None


def _bar_extents(plan: PlotPlan, file_index: int) -> list[float]:
    """The bars-only length (:func:`~flextool.plot_outputs.plot_bars.bar_subplot_extents`) of each subplot of file
    *file_index* of a bar plan, kept in ``plan.bar_extents`` (pages of a plan share it)."""
    batch = plan.file_batches[file_index]
    cache = getattr(plan, 'bar_extents', None)
    if cache is None:
        cache = {}
        plan.bar_extents = cache
    missing = [i for i in batch if i not in cache]
    if missing:
        from flextool.plot_outputs.plan._render import bar_subplots, bar_value_format
        from flextool.plot_outputs.plot_bars import bar_subplot_extents

        cache.update(zip(missing, bar_subplot_extents(
            bar_subplots(plan, missing), plan.bar_orientation, bar_value_format(plan),
            bool(plan.grouped_bar_level_names), plan.skip_data_with_only_zeroes)))
    return [cache[i] for i in batch]


def legend_entries(plan: PlotPlan) -> list:
    """What the legend of each subplot of *plan* says (:func:`~flextool.plot_outputs.legend_helpers.legends_shown`), kept in
    ``plan.legend_entries``."""
    if plan.legend_entries is None:
        from flextool.plot_outputs.plan._render import bar_subplots

        if plan.legend_position == 'shared':
            plan.legend_entries = [()] * len(plan.subplots)
        elif plan.chart_type == 'bar':
            plan.legend_entries = [
                sub.legend_entries(not plan.grouped_bar_level_names, plan.skip_data_with_only_zeroes, not plan.shared_color_map)
                for sub in bar_subplots(plan, list(range(len(plan.subplots))))]
        else:
            plan.legend_entries = [frozenset(tuple(plan.series[i]) for i in sub.series if plan.series[i]) for sub in plan.subplots]
    return plan.legend_entries


def plan_legend_room(plan: PlotPlan, n_cols: int) -> str:
    """The legend position that the files of *plan* with *n_cols* subplot columns make room for
    (:func:`~flextool.plot_outputs.legend_helpers.legend_room`)."""
    from flextool.plot_outputs.legend_helpers import legend_room

    entries = legend_entries(plan)
    return legend_room(([entries[i] for i in batch] for batch in plan.file_batches), plan.legend_position, n_cols)


def _horizontal_bar_page_height(plan: PlotPlan, file_index: int) -> Callable[[list[int], int], float] | None:
    """For a horizontal-bar file: the figure height of the subplots at positions (in the file's batch) of a page,
    in the columns that fit; ``None`` for other plans.  Their height is bars times a text-sized slot: nothing
    shrinks, the rows that do not fit go to pages (:func:`page_to_area`)."""
    if not (plan.chart_type == 'bar' and plan.layout_type == 'bar' and plan.bar_orientation == 'horizontal'):
        return None
    from flextool.plot_outputs.plot_bars import _horizontal_bar_figure_height, bar_legend_heights
    from flextool.plot_outputs.subplot_helpers import BarLayoutParams

    layout = BarLayoutParams(**plan.layout_params)
    extents = _bar_extents(plan, file_index)
    entries = [legend_entries(plan)[i] for i in plan.file_batches[file_index]]
    has_xlabel = bool(_file_xlabel(plan, file_index))
    return lambda positions, n_cols: _horizontal_bar_figure_height(
        layout, [extents[i] for i in positions], n_cols, has_xlabel,
        bar_legend_heights([entries[i] for i in positions], plan.legend_position, n_cols))


def _height_without_note(plan: PlotPlan, max_height_in: float | None) -> float | None:
    """The height of the plot area without the line on the scenarios left out, when *plan* has one."""
    from flextool.plot_outputs.subplot_helpers import NOTE_HEIGHT

    return max_height_in - NOTE_HEIGHT if max_height_in is not None and getattr(plan, 'left_out', None) else max_height_in


def fit_to_area(
    plan: PlotPlan, file_index: int, max_width_in: float | None, max_height_in: float | None,
) -> AreaFit:
    """How file *file_index* of *plan* is drawn on a plot area *max_width_in* × *max_height_in* inches.

    ``plan.subplots_per_row``, the plan's drawing width (``base_width`` of a line / stack figure,
    ``base_bar_length`` of a horizontal-bar figure) and its free vertical length (``subplot_height`` of a line /
    stack figure, ``base_bar_length`` of a vertical-bar figure) are maximums on screen:

    * a line or stack figure first drops subplot columns, down to one, until it fits the width;
    * then the drawing width shrinks, down to :data:`MIN_DRAWING_WIDTH_IN`, until it fits (wider than the
      area below that: the plot area scrolls);
    * then, with the rows those columns give, the free vertical length shrinks, down to
      :data:`MIN_FREE_LENGTH_IN`, until it fits the height (:func:`page_to_area` pages the rows that do not fit
      at that length).  Labels, titles, legends and gaps keep their size.

    A bar figure drops subplot columns the same way (its files are batched for ``subplots_per_row`` at plan time:
    fewer columns re-flow the same subplots into more rows, which :func:`page_to_area` pages).  Then horizontal bars
    shrink their bar length to the width and keep their height (bars × a text-sized slot); vertical bars (whose width
    comes from the number of bars) shrink their value axis to the height.  A size ``None`` (a file written to disk:
    both ``None``) changes nothing in that direction.

    A plan with ``fixed_layout`` keeps its columns (the drawing width still shrinks, then the area scrolls).
    """
    max_height_in = _height_without_note(plan, max_height_in)
    spr = max(plan.subplots_per_row, 1)
    if (max_width_in is None and max_height_in is None) or not 0 <= file_index < len(plan.file_batches):
        return AreaFit(spr, None, None)
    n_subs = len(plan.file_batches[file_index])
    has_ylabel = bool(_file_ylabel(plan, file_index))
    width_fit = None
    if plan.chart_type in ('lines', 'stack') and plan.layout_type == 'line':
        from flextool.plot_outputs.plot_lines import _line_figure_widths
        from flextool.plot_outputs.subplot_helpers import LineLayoutParams

        layout = LineLayoutParams(**plan.layout_params)

        def width(n: int, drawing: float) -> float:
            return _line_figure_widths(replace(layout, base_width=drawing), n, plan_legend_room(plan, n),
                                       has_ylabel)[2]

        n_cols = max(min(spr, n_subs), 1)
        if max_width_in is not None:
            while n_cols > 1 and not getattr(plan, 'fixed_layout', False) and \
                    width(n_cols, layout.base_width) > max_width_in:
                n_cols -= 1
            width_fit = fitted_length(layout.base_width, MIN_DRAWING_WIDTH_IN, lambda d: width(n_cols, d),
                                      max_width_in)
        columns = n_cols
    elif plan.chart_type == 'bar' and plan.layout_type == 'bar':
        from flextool.plot_outputs.plot_bars import _horizontal_bar_figure_width, _vertical_bar_figure_width
        from flextool.plot_outputs.subplot_helpers import BarLayoutParams

        layout = BarLayoutParams(**plan.layout_params)
        n_cols = max(min(spr, n_subs), 1)
        if plan.bar_orientation == 'horizontal':
            def bar_width(n: int, length: float) -> float:
                return _horizontal_bar_figure_width(replace(layout, base_bar_length=length), n,
                                                    plan_legend_room(plan, n), has_ylabel)
        else:
            def bar_width(n: int, length: float) -> float:
                return _vertical_bar_figure_width(layout, _bar_extents(plan, file_index), n, plan_legend_room(plan, n),
                                                  has_ylabel)
        if max_width_in is not None:
            while n_cols > 1 and not getattr(plan, 'fixed_layout', False) and \
                    bar_width(n_cols, layout.base_bar_length) > max_width_in:
                n_cols -= 1
            if plan.bar_orientation == 'horizontal':
                width_fit = fitted_length(layout.base_bar_length, MIN_DRAWING_WIDTH_IN,
                                          lambda b: bar_width(n_cols, b), max_width_in)
        columns = n_cols
    else:
        return AreaFit(spr, None, None)
    height_fit = None
    model = _height_model(plan, file_index) if max_height_in is not None else None
    if model is not None:
        preferred, height = model
        n_rows = -(-n_subs // n_cols)
        height_fit = fitted_length(preferred, MIN_FREE_LENGTH_IN, lambda length: height(n_rows, length),
                                   max_height_in)
    return AreaFit(columns, width_fit, height_fit)


def page_to_area(plan: PlotPlan, max_width_in: float | None, max_height_in: float | None) -> PlotPlan:
    """*plan* with each file whose subplot rows do not fit a plot area *max_height_in* inches tall at the shortest
    free length (:data:`MIN_FREE_LENGTH_IN`, or the configured length when shorter) split into pages of as many
    rows as fit (at least one: a row taller than the area scrolls).  Horizontal-bar rows have no free length: a
    page takes rows of their own heights (the tallest subplot of the row) while they fit.  The columns are those
    that fit *max_width_in* (:func:`fit_to_area`).

    A plan with ``fixed_layout`` keeps all rows of a file on one page (the free length shrinks to its minimum, then
    the area scrolls).  Returns *plan* itself when nothing is split, else a copy whose ``file_batches`` are the pages (with their
    ``batch_xlabels`` / ``batch_ylabels``) and whose ``page_offsets`` hold each page's first subplot position in the
    file it came from (per-subplot ``axis_bounds`` keep their subplots).
    """
    if max_height_in is None or getattr(plan, 'fixed_layout', False):
        return plan
    max_height_in = _height_without_note(plan, max_height_in)
    pages: list[list[int]] = []
    offsets: list[int] = []
    sources: list[int] = []
    split = False
    for f, batch in enumerate(plan.file_batches):
        starts = [0]
        model = _height_model(plan, f) if batch else None
        page_height = _horizontal_bar_page_height(plan, f) if batch else None
        if model is not None or page_height is not None:
            n_cols = fit_to_area(plan, f, max_width_in, None).columns
            n_rows = -(-len(batch) // n_cols)
        if model is not None:
            preferred, height = model
            shortest = min(preferred, MIN_FREE_LENGTH_IN)
            # Pages do not help against what one row takes anyway (a legend taller than the area).
            limit = max(max_height_in, height(1, shortest)) + 1e-9
            if n_rows > 1 and height(n_rows, shortest) > limit:
                rows = next(r for r in range(n_rows - 1, 0, -1) if height(r, shortest) <= limit)
                starts = list(range(0, len(batch), rows * n_cols))
        elif page_height is not None and n_rows > 1:
            # Rows of their own heights: each page takes rows while they fit (at least one).
            for row_start in range(n_cols, len(batch), n_cols):
                rows = list(range(starts[-1], min(row_start + n_cols, len(batch))))
                if page_height(rows, n_cols) > max_height_in + 1e-9:
                    starts.append(row_start)
        split = split or len(starts) > 1
        base = plan.page_offsets[f] if getattr(plan, 'page_offsets', None) else 0
        for start, stop in zip(starts, [*starts[1:], len(batch)]):
            pages.append(batch[start:stop])
            offsets.append(base + start)
            sources.append(f)
    if not split:
        return plan
    paged = copy.copy(plan)
    paged.file_batches = pages
    paged.total_file_count = len(pages)
    paged.batch_xlabels = [_file_xlabel(plan, f) for f in sources] if plan.batch_xlabels else None
    paged.batch_ylabels = [_file_ylabel(plan, f) for f in sources] if plan.batch_ylabels else None
    titles = getattr(plan, 'batch_titles', None)
    paged.batch_titles = [titles[f] for f in sources] if titles else None
    paged.page_offsets = offsets
    return paged


def page_holding(plan: PlotPlan, spec_index: int) -> int:
    """The file (page) of *plan* that draws the subplot at position *spec_index* of the plan (0 when none does)."""
    return next((f for f, batch in enumerate(plan.file_batches) if spec_index in batch), 0)
