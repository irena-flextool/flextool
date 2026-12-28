"""Regression tests: sub-pixel bars must still get their value labels.

When a bar's value is tiny relative to the largest bar in the same chart
(e.g. comparing two scenarios where one is ~120x the other), the small
bar falls below the 1-display-pixel width threshold. The bar itself stays
invisibly thin, but its numeric value LABEL must still be drawn — the
label is the whole point of showing that data exists at that category.

These tests exercise the draw functions directly and count the value-label
Text artists (matplotlib's ``ax.bar_label`` emits one Text per bar). Prior
to the fix, sub-pixel bars were dropped from the drawn container and so got
no label; the asserts below would have seen only the single largest bar's
label.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from flextool.plot_outputs.plot_bars_detail import (  # noqa: E402
    _autoscale_value_range,
    _min_visible_data_width,
    _plot_grouped_bars,
    _plot_simple_bars,
)

# One huge value plus two values that are far below the 1-pixel threshold in
# a small figure. The 120000:10:5 ratio guarantees the small bars are
# sub-pixel (verified by _assert_small_bars_subpixel).
_VALUES = np.array([120000.0, 10.0, 5.0])


def _assert_small_bars_subpixel() -> None:
    """Guard: the two small values really are below the draw threshold.

    If a future geometry change made them visible, the regression these
    tests protect would no longer be exercised — fail loudly so the test is
    updated rather than silently passing for the wrong reason.
    """
    fig, ax = plt.subplots(figsize=(3, 2))
    lo, hi = _autoscale_value_range(_VALUES)
    ax.set_xlim(lo, hi)
    fig.canvas.draw()
    threshold = _min_visible_data_width(ax, "x")
    plt.close(fig)
    n_small_subpixel = int((np.abs(_VALUES[1:]) < threshold).sum())
    assert n_small_subpixel == 2, (
        f"expected both small bars sub-pixel, got {n_small_subpixel} "
        f"(threshold={threshold})"
    )


def _labels(draw, *args) -> list[str]:
    fig, ax = plt.subplots(figsize=(3, 2))
    draw(ax, *args)
    fig.canvas.draw()
    texts = [t.get_text() for t in ax.texts]
    plt.close(fig)
    return texts


def test_simple_bars_subpixel_values_still_labeled() -> None:
    """Every non-zero simple bar gets a label, even sub-pixel ones."""
    _assert_small_bars_subpixel()
    assert _labels(_plot_simple_bars, _VALUES, [0.0, 1.0, 2.0], "horizontal", "dynamic") == ["120,000", "10", "5.0"]


def test_grouped_bars_subpixel_values_still_labeled() -> None:
    """Every non-zero grouped bar gets a label, even sub-pixel ones."""
    _assert_small_bars_subpixel()
    assert _labels(_plot_grouped_bars, ["A", "B", "C"], _VALUES.reshape(1, -1), [0.0], "horizontal", "dynamic") == [
        "120,000", "10", "5.0"]


def test_zero_and_empty_bars_are_not_labeled() -> None:
    values = np.array([100.0, 0.0, np.nan, 5.0])
    assert _labels(_plot_simple_bars, values, [0.0, 1.0, 2.0, 3.0], "horizontal", "dynamic") == ["100", "5.0"]
    assert _labels(_plot_grouped_bars, list("ABCD"), values.reshape(1, -1), [0.0], "vertical", ".1f") == ["100.0", "5.0"]
