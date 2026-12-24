"""Draw/legend order follows the shared color map's key order.

Stack and stacked-bar charts already ordered their series by
``shared_color_map`` key order (file order from ``plot_settings.yaml``).
These tests pin the same behaviour for **line** charts (trace/legend order)
and **grouped bars** (side-by-side category order), which previously drew in
raw-dataframe order / alphabetical order and so ignored the picker's
reordering.
"""

from __future__ import annotations

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - matplotlib always present in CI
    plt = None


def _drawn_lines(shared_color_map: dict | None) -> list[str]:
    """The lines nodeB and nodeA (in this order in the data) as drawn."""
    from flextool.plot_outputs.plot_lines import SubplotData, _build_lines_figure, _compute_line_layout

    subplots = [SubplotData(None, [("nodeB",), ("nodeA",)], np.ones((5, 2)))]
    layout = _compute_line_layout(subplots, "right", 6.0, 4.0, "1,.0f")
    fig = _build_lines_figure(
        subplots, "test", [f"t{i:03d}" for i in range(5)], subplots_per_row=1, legend_position="right", xlabel=None,
        ylabel=None, axis_bounds=None, axis_tick_format="1,.0f", always_include_zero_in_axis=True, layout=layout,
        shared_color_map=shared_color_map)
    return [line.get_label() for line in fig.axes[0].get_lines()]


def test_line_trace_order_follows_color_map() -> None:
    """Line traces (and thus the legend) are drawn in color-map key order, not in the order of the data."""
    assert _drawn_lines({"nodeA": (1.0, 0.0, 0.0), "nodeB": (0.0, 0.0, 1.0)}) == ["nodeA", "nodeB"]


def test_line_trace_order_native_when_no_color_map() -> None:
    """Without a shared color map, line order stays the order of the data."""
    assert _drawn_lines(None) == ["nodeB", "nodeA"]


def _drawn_groups(labels: list[str], shared_color_map: dict) -> list[str]:
    """The bars *labels* (10, 20, 30 in this order in the data) of one slot, as drawn from the top."""
    from flextool.plot_outputs.plot_bars_detail import _plot_grouped_bars

    fig, ax = plt.subplots(figsize=(3, 2))
    _plot_grouped_bars(ax, labels, np.array([[10.0, 20.0, 30.0]]), [0.0], "horizontal", None, shared_color_map)
    drawn = {bars.get_label(): bars[0].get_y() for bars in ax.containers}
    legend = ax.get_legend_handles_labels()[1]
    plt.close(fig)
    assert sorted(drawn, key=drawn.get, reverse=True) == legend
    return legend


def test_grouped_bar_order_follows_color_map() -> None:
    """Bars side by side follow the colour map's key order, not the order of the data and not the alphabet."""
    colors = {"C": (1.0, 0.0, 0.0), "A": (0.0, 1.0, 0.0), "B": (0.0, 0.0, 1.0)}
    assert _drawn_groups(["B", "A", "C"], colors) == ["C", "A", "B"]


def test_grouped_bar_absent_from_map_goes_last() -> None:
    assert _drawn_groups(["Z", "B", "A"], {"A": (0.0, 1.0, 0.0), "B": (0.0, 0.0, 1.0)}) == ["A", "B", "Z"]
