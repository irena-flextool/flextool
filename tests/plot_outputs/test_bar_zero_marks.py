"""Bar charts write "0" where a value is a true zero, and nothing where there is no value.

Expected marks are derived by hand from the tables below."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402

from tests._support.result_frames import write_lean_parquet  # noqa: E402
from flextool.plot_outputs.config import PlotConfig  # noqa: E402
from flextool.plot_outputs.long_table import long_table, read_wide_table  # noqa: E402
from flextool.plot_outputs.plan import build_figure_from_plan  # noqa: E402
from tests._support.plot_figures import live_plan  # noqa: E402

EMPTY = float("nan")
ORIENTATIONS = ["horizontal", "vertical"]


def _table(columns: dict, levels: list[str], periods=("p1", "p2")) -> pd.DataFrame:
    """A result table with a row per period and the *columns* over the column *levels*."""
    keys = [key if isinstance(key, tuple) else (key,) for key in columns]
    index = pd.MultiIndex.from_tuples(keys, names=levels) if len(levels) > 1 else pd.Index([k for k, in keys], name=levels[0])
    return pd.DataFrame(np.array(list(columns.values()), dtype=float).T, index=pd.Index(list(periods), name="period"),
                        columns=index)


def _figure(df: pd.DataFrame, dimensions: str, rules: str, area=None, **cfg):
    fig = build_figure_from_plan(live_plan(df, PlotConfig(map_dimensions_for_plots=[dimensions, rules], **cfg), "test"),
                                 area=area)
    FigureCanvasAgg(fig).draw()
    return fig


def _marks(ax, orientation: str, text: str = "0") -> list[str]:
    """The bar labels nearest to the texts *text* of *ax*, in reading order."""
    axis, at = (ax.yaxis, 1) if orientation == "horizontal" else (ax.xaxis, 0)
    places, labels = axis.get_majorticklocs(), [t.get_text() for t in axis.get_ticklabels()]
    centres = sorted((t.xy[at] for t in ax.texts if t.get_text() == text), reverse=orientation == "horizontal")
    return [labels[int(np.argmin(np.abs(places - c)))] for c in centres]


def _boxes(ax) -> list:
    """The boxes in pixels of the texts drawn in *ax* (matplotlib leaves out those of a place off the axis)."""
    renderer = ax.figure.canvas.get_renderer()
    return [t.get_window_extent(renderer) for t in ax.texts if t.get_text() and t._check_xy(renderer)]


def _assert_readable(ax) -> None:
    """The texts of *ax* lie inside the axes and do not cover each other."""
    boxes, frame = _boxes(ax), ax.get_window_extent()
    for i, box in enumerate(boxes):
        assert frame.x0 - 1 <= box.x0 and box.x1 <= frame.x1 + 1
        assert frame.y0 - 1.5 <= box.y0 and box.y1 <= frame.y1 + 1.5
        for other in boxes[:i]:
            over = min(box.x1, other.x1) - max(box.x0, other.x0), min(box.y1, other.y1) - max(box.y0, other.y0)
            # A text's box has room for descenders below the digits, a quarter of the line.
            assert min(over) <= 0.3 * min(box.height, other.height), "one text covers another"


# ---------------------------------------------------------------------------
#  Which slots have a mark
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_a_zero_is_marked_and_an_empty_slot_is_not(orientation) -> None:
    """a: 5, nothing; b: 0, 3."""
    ax = _figure(_table({"a": [5, EMPTY], "b": [0, 3]}, ["unit"]), "d_e", "b_e", bar_orientation=orientation).axes[0]
    assert _marks(ax, orientation) == ["b | p1"]
    assert [t.get_text() for t in ax.texts] == ["0"]


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("value_label", [None, "dynamic"])
def test_bars_side_by_side(orientation, value_label) -> None:
    """Under p1 a 5, b 0, c nothing; under p2 a 0, b 0, c 2: three zeros, each at the place of its bar."""
    df = _table({"a": [5, 0], "b": [0, 0], "c": [EMPTY, 2]}, ["unit"])
    ax = _figure(df, "d_e", "b_g", bar_orientation=orientation, value_label=value_label).axes[0]
    assert _marks(ax, orientation) == ["p1", "p2", "p2"]
    _assert_readable(ax)
    # c has a bar under p2 only; a is before b before c, a bar and a gap apart.
    at, step = (1, -1) if orientation == "horizontal" else (0, 1)
    c = next(p for p in ax.patches if (p.get_width() if at else p.get_height()) == 2)
    c_centre = c.get_y() + c.get_height() / 2 if at else c.get_x() + c.get_width() / 2
    pitch = 0.24 / 4.3 * (2.5 if value_label else 1) + 0.02
    marks = sorted((t.xy[at] for t in ax.texts if t.get_text() == "0"), key=lambda v: step * v)
    assert marks[1:] == pytest.approx([c_centre - 2 * step * pitch, c_centre - step * pitch])


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_a_stack_is_zero_when_all_its_values_are(orientation) -> None:
    """Stacks of x and y: (0, nothing) and (0, 0) are zeros; (0, 2) and (4, -4) have parts; (nothing, nothing) is empty."""
    df = _table({"x": [0, 0, 0, 4, EMPTY], "y": [EMPTY, 0, 2, -4, EMPTY]}, ["part"], ["p1", "p2", "p3", "p4", "p5"])
    # A step without any value has no row in a table without sums, so p5 needs a sum: over the nodes n1 and n2.
    df = pd.concat({"n1": df, "n2": df * EMPTY}, axis=1, names=["node", "part"])
    ax = _figure(df, "d_ee", "b_ms", bar_orientation=orientation).axes[0]
    assert len(ax.get_yticks() if orientation == "horizontal" else ax.get_xticks()) == 5
    assert _marks(ax, orientation) == ["p1", "p2"]


def test_a_stack_with_a_part_too_small_to_be_seen_is_no_zero() -> None:
    df = _table({"x": [0, 1000], "y": [1e-9, 0]}, ["part"])
    assert _marks(_figure(df, "d_e", "b_s").axes[0], "horizontal") == []


def test_stacks_under_outer_labels_have_a_mark_each() -> None:
    """Node n1: 0 in p1, 3 in p2; node n2: 1 in p1 and nothing in p2."""
    df = _table({("n1", "x"): [0, 3], ("n1", "y"): [0, 0], ("n2", "x"): [1, EMPTY], ("n2", "y"): [0, EMPTY]}, ["node", "part"])
    assert _marks(_figure(df, "d_ee", "b_es").axes[0], "horizontal") == ["n1 | p1"]


def test_a_label_pair_that_the_table_does_not_have_is_empty() -> None:
    """Units a at n1 and b at n2, both 0: the slots (n1, b) and (n2, a) have no value."""
    df = _table({("a", "n1"): [0, 0], ("b", "n2"): [0, 0]}, ["unit", "node"])
    assert _marks(_figure(df, "d_ee", "m_be").axes[0], "horizontal") == ["n1 | a", "n2 | b"]


def test_what_is_zero_throughout_stays_out_when_zeroes_are_skipped() -> None:
    """b is 0 or empty throughout and p3 too: neither is there.  In the rest one zero: a in p2."""
    df = _table({"a": [5, 0, 0], "b": [0, EMPTY, 0], "c": [1, 2, EMPTY]}, ["unit"], ["p1", "p2", "p3"])
    ax = _figure(df, "d_e", "b_g", skip_data_with_only_zeroes=True).axes[0]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["a", "c"]
    assert sorted(t.get_text() for t in ax.get_yticklabels()) == ["p1", "p2"]
    assert _marks(ax, "horizontal") == ["p2"]


def test_a_comparison_marks_each_scenario() -> None:
    """Unit u: 0 in scenario s1, nothing in s2; unit v: 3 and 0."""
    df = _table({("s1", "u"): [0], ("s2", "u"): [EMPTY], ("s1", "v"): [3], ("s2", "v"): [0]}, ["scenario", "unit"], ["p1"])
    assert _marks(_figure(df, "d_se", "b_ge").axes[0], "horizontal") == ["u | p1", "v | p1"]


# ---------------------------------------------------------------------------
#  The text
# ---------------------------------------------------------------------------

def test_a_zero_has_the_format_of_the_value_labels_and_nothing_else_reads_as_zero() -> None:
    df = _table({"a": [0, 0.004], "b": [0.5, -0.0], "c": [2e-20, -0.001]}, ["unit"])
    ax = _figure(df, "d_e", "b_e", value_label=".0%").axes[0]
    assert sorted(t.get_text() for t in ax.texts) == sorted(["0%", "0.40%", "50%", "0%", "2e-20", "-0.10%"])
    assert _marks(ax, "horizontal", "0%") == ["a | p1", "b | p2"]


@pytest.mark.parametrize("value_label, expected", [("dynamic", ["-3.2e-17", "1e-17", "0.00015"]),
                                                  (".0%", ["-3.2e-17", "1e-17", "0.015%"]),
                                                  (".3g", ["-3.2e-17", "1e-17", "0.00015"]),
                                                  (".5f", ["-3.2e-17", "1e-17", "0.00015"])])
@pytest.mark.parametrize("rules", ["b_g", "b_e"])
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_noise_has_a_short_label_inside_the_picture(orientation, rules, value_label, expected) -> None:
    """Solver noise beside a large value: scientific notation, never "0", whatever side of the axis it is on."""
    df = _table({"a": [-3.2e-17], "b": [1e-17], "c": [0.00015], "d": [-900.0]}, ["unit"], ["p1"])
    for area in (None, (3.0, 2.0)):
        ax = _figure(df, "d_e", rules, area, bar_orientation=orientation, value_label=value_label).axes[0]
        texts = [t.get_text() for t in ax.texts]
        assert set(expected) < set(texts) and len(texts) == 4 and "0" not in texts
        _assert_readable(ax)


def test_a_small_value_that_its_format_shows_is_written_in_it() -> None:
    from flextool.plot_outputs.format_helpers import value_label_text

    assert [value_label_text(2e-5, fmt) for fmt in (".5f", ".4f", "dynamic", ".3%")] == ["0.00002", "2e-05", "2e-05", "0.002%"]


def test_a_bar_too_small_to_be_seen_gets_no_zero_without_value_labels() -> None:
    ax = _figure(_table({"a": [1000, 1e-9]}, ["unit"]), "d_e", "b_e").axes[0]
    assert [t.get_text() for t in ax.texts] == []


# ---------------------------------------------------------------------------
#  The place of the text
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("bounds", [None, [[-8, 0]], [[0, 8]], [[2, 8]], [[-8, -2]]])
@pytest.mark.parametrize("value_label", [None, "dynamic", ".1%"])
@pytest.mark.parametrize("rules", ["b_g", "b_e", "b_s"])
def test_the_texts_stay_in_the_axes_and_off_each_other(orientation, bounds, value_label, rules) -> None:
    """All values but the zeros negative (positive on a positive axis); axes that end at zero, or do not reach it; the smallest size of the viewer."""
    df = _table({"a": [-5, 0], "b": [0, 0], "c": [-0.001, -7.25], "d": [0, -0.002], "e": [-3, 0]}, ["unit"])
    if bounds and bounds[0][1] > 0:
        df = -df
    for area in (None, (3.0, 2.0)):
        ax = _figure(df, "d_e", rules, area, bar_orientation=orientation, axis_bounds=bounds, value_label=value_label).axes[0]
        zero = "0.0%" if value_label == ".1%" else "0"
        assert len(_marks(ax, orientation, zero)) == {"b_g": 5, "b_e": 5, "b_s": 0}[rules]
        _assert_readable(ax)


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_many_thin_bars_side_by_side(orientation) -> None:
    """Forty bars at a label, every second one zero: a mark each, none on its neighbours' bars."""
    df = _table({f"u{i}": [0 if i % 2 else -i - 1] for i in range(40)}, ["unit"], ["p1"])
    ax = _figure(df, "d_e", "b_g", bar_orientation=orientation, max_items_per_plot=100, axis_bounds=[[-40, 0]]).axes[0]
    boxes = _boxes(ax)
    assert len(boxes) == 20
    _assert_readable(ax)
    at = 1 if orientation == "horizontal" else 0
    bars = [p.get_window_extent() for p in ax.patches if p.get_width() and p.get_height()]
    centres = [(b.y0 + b.y1) / 2 if at else (b.x0 + b.x1) / 2 for b in bars]
    pitch = (0.24 / 4.3 + 0.02) * ax.figure.dpi
    for box, mark in zip(boxes, ax.texts, strict=True):
        ink = mark.get_fontsize() * (0.73 if at else 0.64) / 72 * ax.figure.dpi / 2
        middle = ax.transData.transform([mark.xy])[0][at]
        assert min(abs(c - middle) for c in centres) == pytest.approx(pitch, abs=0.1)
        assert ink < pitch - 0.24 / 4.3 / 2 * ax.figure.dpi


# ---------------------------------------------------------------------------
#  From the result file to the picture
# ---------------------------------------------------------------------------

def test_zero_and_empty_cells_keep_apart_from_the_result_file_to_the_picture(tmp_path) -> None:
    """A result file with 7, 0 and an empty cell, read as the viewer reads it, planned, saved, loaded and drawn."""
    from flextool.plot_outputs.plan import load_plot_plan, save_plot_plan
    from flextool.plot_outputs.plan._members import member_plans

    df = _table({"a": [7, 0], "b": [EMPTY, 1]}, ["unit"])
    path = tmp_path / "unit_x__d.parquet"
    write_lean_parquet(df, path)
    table = read_wide_table(path)
    assert table.values.rows() == [(7.0, None), (0.0, 1.0)]
    cfg = PlotConfig(map_dimensions_for_plots=["d_e", "b_e"])
    (_, plan), = member_plans(long_table(table), cfg, "test")
    save_plot_plan(plan, tmp_path, "unit_x__d", "default")
    loaded = load_plot_plan(tmp_path, "unit_x__d", "default")
    assert loaded.frame.rows() == [("p1", 7.0, None), ("p2", 0.0, 1.0)]
    assert _marks(build_figure_from_plan(loaded).axes[0], "horizontal") == ["a | p2"]
