"""The layout measurements of bar charts (``plot_bars._compute_bar_layout``) and the size of the bars in their slots."""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flextool.plot_outputs.plot_bars import CHAR_WIDTH, BarSubplot, _build_bar_figure, _compute_bar_layout  # noqa: E402


def _subplot(bars: list[str], groups=((),), items=((),), value: float = 1.0) -> BarSubplot:
    shape = (len(bars), len(groups), len(items))
    return BarSubplot("s", [(bar,) for bar in bars], list(groups), list(items), np.full(shape, value))


def _layout(*subplots: BarSubplot, items=(), stacked=True, legend="right"):
    return _compute_bar_layout(list(subplots), items, stacked, legend, 4.0)


def test_simple_bars_have_no_legend() -> None:
    """The longest label ``p10`` has 3 characters."""
    layout = _layout(_subplot(["p1", "p10"]))
    assert layout.bar_label_width == layout.total_label_width == pytest.approx(3 * CHAR_WIDTH)
    assert layout.legend_width == layout.legend_height == 0


def test_the_outer_label_is_a_part_of_the_bar_label() -> None:
    """``scenario | p1`` has 8 + 3 + 2 characters; the longest label of any subplot counts."""
    layout = _layout(_subplot(["p1"], groups=[("sc",), ("scenario",)]), _subplot(["p10"], groups=[("sc",)]))
    assert layout.bar_label_width == pytest.approx(13 * CHAR_WIDTH)


def test_a_long_label_is_shortened() -> None:
    """24 characters at most per part of a label."""
    assert _layout(_subplot(["x" * 60])).bar_label_width == pytest.approx(24 * CHAR_WIDTH)


def test_the_legend_has_room_for_its_longest_label() -> None:
    """0.07 inch per character (at least 1.5 inch) plus 0.8; 0.22 inch per entry, 0.25 for the title, 0.15 around."""
    items = [("i" * 40,), ("b",)]
    layout = _layout(_subplot(["p1"], items=items), items=["unit"])
    assert layout.legend_width == pytest.approx(40 * 0.07 + 0.8)
    assert layout.legend_height == pytest.approx(2 * 0.22 + 0.25 + 0.15)


def test_a_shared_legend_has_the_items_of_all_subplots() -> None:
    subplots = [_subplot(["p1"], items=[("a",), ("b",)]), _subplot(["p1"], items=[("b",), ("c",)])]
    assert _layout(*subplots, items=["unit"], legend="shared").legend_height == pytest.approx(3 * 0.22 + 0.4)
    assert _layout(*subplots, items=["unit"], legend="all").legend_height == pytest.approx(2 * 0.22 + 0.4)


def test_the_value_axis_has_room_for_its_longest_label() -> None:
    """``1,234.56`` has 8 characters."""
    assert _layout(_subplot(["p1"], value=1234.56)).value_axis_width == pytest.approx(8 * CHAR_WIDTH + 0.15)


# ---------------------------------------------------------------------------
# A single bar side by side with none must not overflow its row slot when value labels are on: only several bars in a
# slot are thickened (VALUE_LABEL_BAR_THICKNESS_MULT), with a slot to match.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value_fmt", ["dynamic", None])
def test_a_single_grouped_bar_fits_its_slot(value_fmt) -> None:
    sub = _subplot([f"node_{i}" for i in range(8)], items=[("y2050",)], value=500.0)
    fig = _build_bar_figure([sub], "cap", 2, "right", None, None, None, None, True,
                            _layout(sub, items=["period"], stacked=False), item_levels=["period"], value_fmt=value_fmt)
    ax = fig.axes[0]
    heights = [bar.get_height() for bar in ax.patches]
    assert len(heights) == 8
    assert max(heights) <= ax.get_ylim()[1] / 8
