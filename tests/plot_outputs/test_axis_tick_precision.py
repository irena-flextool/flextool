"""A fixed ``axis_tick_format`` precision does not hide the values of the axis.

The hourly *Curtailment amount* plot uses ``'1,.0f'``: an axis from 0 to 2e-6 MWh/h (curtailment within the
solver's tolerance) read 0, 0, 0, ...  The ticks now get the fewest decimals that tell them apart (5e-7 steps need
seven), a lone nonzero value two significant digits, and an axis the spec shows apart keeps it.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from matplotlib.figure import Figure  # noqa: E402

from flextool.plot_outputs.format_helpers import SpecFormatter, _get_value_formatter  # noqa: E402


def test_ticks_that_would_read_alike_get_decimals() -> None:
    fmt = SpecFormatter("1,.0f")
    assert fmt.format_ticks([0.0, 5e-7, 1e-6, 1.5e-6, 2e-6]) == [
        "0.0000000", "0.0000005", "0.0000010", "0.0000015", "0.0000020"]
    assert fmt.format_ticks([0.0, 5000.0, 10000.0]) == ["0", "5,000", "10,000"]
    percent = SpecFormatter(".0%")
    assert percent.format_ticks([0.0, 0.25, 0.5]) == ["0%", "25%", "50%"]
    assert percent.format_ticks([0.0, 1e-8, 2e-8]) == ["0.000000%", "0.000001%", "0.000002%"]


def test_a_single_value_keeps_two_significant_digits() -> None:
    fmt = SpecFormatter("1,.0f")
    assert fmt(2.4e-6) == "0.0000024"
    assert fmt(1234.6) == "1,235" and fmt(0.0) == "0"
    assert SpecFormatter(",.2f")(0.5) == "0.50"


def test_a_spec_without_precision_is_used_as_given() -> None:
    assert SpecFormatter(",").format_ticks([1000, 2000]) == ["1,000", "2,000"]


def test_the_axis_of_a_plot_shows_the_small_values() -> None:
    fig = Figure()
    ax = fig.add_subplot()
    ax.plot([0, 1, 2], [0.0, 1e-6, 2e-6])
    ax.yaxis.set_major_formatter(_get_value_formatter("1,.0f", 0))
    fig.canvas.draw()
    labels = [t.get_text() for t in ax.get_yticklabels() if t.get_text()]
    assert len(set(labels)) == len(labels) and any(label != "0" and "0.000" in label for label in labels)
