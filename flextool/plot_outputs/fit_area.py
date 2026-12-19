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

    ``None`` when *preferred* fits (or is not longer than *minimum*: never grown); *minimum* when nothing fits.
    """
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
        has_titles = any(plan.effective_plot_specs[i][0] is not None for i in batch)
        return layout.subplot_height, lambda rows, h: _line_figure_height(
            replace(layout, subplot_height=h), rows, has_titles, has_xlabel)
    if plan.chart_type == 'bar' and plan.layout_type == 'bar' and plan.bar_orientation == 'vertical':
        from flextool.plot_outputs.plot_bars import _vertical_bar_figure_height
        from flextool.plot_outputs.subplot_helpers import BarLayoutParams

        layout = BarLayoutParams(**plan.layout_params)
        return layout.base_bar_length, lambda rows, b: _vertical_bar_figure_height(
            replace(layout, base_bar_length=b), rows, has_xlabel)
    return None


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

    Bar plans keep their columns (their files are batched for ``subplots_per_row`` at plan time: no grid row
    split, the per-column item limit); horizontal bars shrink their bar length to the width and keep their height
    (bars × a text-sized slot), vertical bars (whose width comes from the number of bars) shrink their value axis to
    the height.  A size ``None`` (a file written to disk: both ``None``) changes nothing in that direction.

    A plan with ``fixed_layout`` keeps its columns (the drawing width still shrinks, then the area scrolls).
    """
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
            return _line_figure_widths(replace(layout, base_width=drawing), n, plan.legend_position,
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
        n_cols = max(min(spr, n_subs), 1)
        columns = spr
        if plan.bar_orientation == 'horizontal' and max_width_in is not None:
            from flextool.plot_outputs.plot_bars import _horizontal_bar_figure_width
            from flextool.plot_outputs.subplot_helpers import BarLayoutParams

            layout = BarLayoutParams(**plan.layout_params)
            width_fit = fitted_length(
                layout.base_bar_length, MIN_DRAWING_WIDTH_IN,
                lambda b: _horizontal_bar_figure_width(replace(layout, base_bar_length=b), n_cols,
                                                       plan.legend_position, has_ylabel),
                max_width_in)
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
    rows as fit (at least one: a row taller than the area scrolls).  The columns are those that fit
    *max_width_in* (:func:`fit_to_area`).

    A plan with ``fixed_layout`` keeps all rows of a file on one page (the free length shrinks to its minimum, then
    the area scrolls).  Returns *plan* itself when nothing is split, else a copy whose ``file_batches`` are the pages (with their
    ``batch_xlabels`` / ``batch_ylabels``) and whose ``page_offsets`` hold each page's first subplot position in the
    file it came from (per-subplot ``axis_bounds`` keep their subplots).
    """
    if max_height_in is None or getattr(plan, 'fixed_layout', False):
        return plan
    pages: list[list[int]] = []
    offsets: list[int] = []
    sources: list[int] = []
    split = False
    for f, batch in enumerate(plan.file_batches):
        chunk = len(batch)
        model = _height_model(plan, f) if batch else None
        if model is not None:
            preferred, height = model
            n_cols = fit_to_area(plan, f, max_width_in, None).columns if plan.chart_type != 'bar' else (
                max(min(max(plan.subplots_per_row, 1), len(batch)), 1))
            n_rows = -(-len(batch) // n_cols)
            shortest = min(preferred, MIN_FREE_LENGTH_IN)
            if n_rows > 1 and height(n_rows, shortest) > max_height_in + 1e-9:
                rows = next((r for r in range(n_rows - 1, 0, -1) if height(r, shortest) <= max_height_in + 1e-9),
                            1)
                chunk = rows * n_cols
                split = True
        base = plan.page_offsets[f] if getattr(plan, 'page_offsets', None) else 0
        for start in range(0, max(len(batch), 1), max(chunk, 1)):
            pages.append(batch[start:start + chunk])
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
    """The file (page) of *plan* that draws subplot *spec_index* of ``effective_plot_specs`` (0 when none does)."""
    return next((f for f, batch in enumerate(plan.file_batches) if spec_index in batch), 0)
