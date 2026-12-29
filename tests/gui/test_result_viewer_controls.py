"""The controls of the result viewer: modes, file pages, the scenario list, the plot list, the variant letters, colours.

The project has the runs ``base_1`` and ``high_1``, both ticked, and its own plot configuration of two plots.  *Shares*
draws one table with one subplot per node group and one subplot per page, so ``north``, ``south`` and ``west`` are pages 1, 2
and 3; its variant ``h`` is the hourly table, ``w`` the same table named *Shares again*.  *Prices* has one page.  The shares
of ``base`` are 0.1, 0.2 and 0.3 (north, south, west) in each of four hours, those of ``high`` 0.5 higher.  The values are
read from the lines of the figure on the screen.

Run headless:  env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_result_viewer_controls.py
--run-gui -n 1
"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from flextool.gui.data_models import PlotSettings, ViewerSettings
from tests._support.result_frames import write_lean_parquet
from tests.gui.assistant.tk_helpers import key, pump, widgets
from tests.gui.window_kit import click_at, close_window, in_dialog, make_project, press

pytestmark = pytest.mark.gui

GROUPS = {"north": 0.1, "south": 0.2, "west": 0.3}
HOURS = pd.MultiIndex.from_product([["p1"], ["t1", "t2", "t3", "t4"]], names=["period", "time"])
PLOTS = """\
plots:
  Shares:
    group: 1
    order: 1
    shares:
      default:
        plot_name: Shares
        variant: h
        map_dimensions_for_plots: [dt_g, tt_u]
        max_subplots_per_file: 1
        comparison_overrides:
          map_dimensions_for_plots: [dt_sg, tt_lu]
      again:
        plot_name: Shares again
        variant: w
        map_dimensions_for_plots: [dt_g, tt_u]
        max_subplots_per_file: 1
  Prices:
    group: 1
    order: 2
    prices:
      default:
        plot_name: Prices
        variant: h
        map_dimensions_for_plots: [dt_g, tt_l]
"""


@pytest.fixture
def viewer(open_window, tmp_path: Path):
    """The viewer as "Results viewer…" opens it, its first figure drawn."""
    (tmp_path / "plots.yaml").write_text(PLOTS, encoding="utf-8")
    project = make_project(
        tmp_path, sources={"model.sqlite": ["base", "high"]}, results={"base_1": "base", "high_1": "high"},
        checked_executed_scenarios=["1|base", "1|high"], viewer_settings=ViewerSettings(last_variant="h"),
        single_plot_settings=PlotSettings(config_file="plots.yaml"),
        comparison_plot_settings=PlotSettings(config_file="plots.yaml"))
    for scenario, more in (("base", 0.0), ("high", 0.5)):
        folder = project / "output_parquet" / f"{scenario}_1"
        for table, scale in (("shares", 1), ("prices", 100)):
            frame = pd.DataFrame({g: [scale * (v + more)] * 4 for g, v in GROUPS.items()}, index=HOURS)
            frame.columns.name = "group"
            write_lean_parquet(pd.concat({scenario: frame}, axis=1, names=["scenario"]), folder / f"{table}.parquet")
        (folder / "plot_plans").mkdir()
        (folder / "plot_plans" / "_availability.json").write_text(
            json.dumps({"available": [["shares", "default"], ["shares", "again"], ["prices", "default"]]}), encoding="utf-8")
    main = open_window("P")
    press(main.view_results_btn)
    _shows(main._result_viewer, [0.1])
    return main._result_viewer


def _values(viewer) -> list[float]:
    """The height of each line on the screen (all are level), lowest first; empty for a message."""
    return sorted(round(float(line.get_ydata()[0]), 6) for ax in viewer._plot_canvas._figure.axes for line in ax.lines)


def _shows(viewer, values: list[float]) -> None:
    """Wait until the lines of the figure are *values*."""
    try:
        pump(viewer, lambda: _values(viewer) == values, timeout=20)
    except AssertionError:
        raise AssertionError(f"not {values} but {_values(viewer)} {_message(viewer)!r}") from None


def _title(viewer) -> str | None:
    title = viewer._plot_canvas._figure._suptitle
    return None if title is None else title.get_text()


def _message(viewer) -> str:
    return " ".join(text.get_text() for ax in viewer._plot_canvas._figure.axes for text in ax.texts)


def _mode(viewer, name: str) -> None:
    (radio,) = [w for w in widgets(viewer) if w.winfo_class() == "TRadiobutton" and str(w.cget("text")) == name]
    press(radio)


@pytest.mark.parametrize("next_page, previous_page", [
    (lambda viewer: press(viewer._next_file_btn), lambda viewer: press(viewer._prev_file_btn)),
    (lambda viewer: key(viewer._plot_tree, "<Next>"), lambda viewer: key(viewer._plot_tree, "<Prior>")),
], ids=["buttons", "keys"])
def test_next_and_prev_turn_the_pages(viewer, next_page: Callable, previous_page: Callable):
    """north, south, west and no further; then back to south."""
    pages = [viewer._file_label.cget("text")]
    for turn, values in ((next_page, [0.2]), (next_page, [0.3]), (next_page, [0.3]), (previous_page, [0.2])):
        turn(viewer)
        _shows(viewer, values)
        pages.append(viewer._file_label.cget("text"))
    assert pages == ["File 1/3", "File 2/3", "File 3/3", "File 3/3", "File 2/3"]


def test_each_mode_shows_its_own_view(viewer):
    """Comparison: the list of ticks instead of the scenario list, and one line per scenario on north's page.  Dispatch:
    its view selector, and that the results have no node group.  Network: that no node has a location.  Single: north
    of ``base`` again."""
    names, ticks, views = viewer._scenario_listbox, viewer._comp_tree, viewer._dispatch_view_combo
    _mode(viewer, "Comparison")
    _shows(viewer, [0.1, 0.6])
    assert (names.winfo_ismapped(), ticks.winfo_ismapped(), views.winfo_ismapped()) == (False, True, False)
    _mode(viewer, "Dispatch")
    assert "node group" in _message(viewer).lower() and _values(viewer) == []
    assert (names.winfo_ismapped(), ticks.winfo_ismapped(), views.winfo_ismapped()) == (True, False, True)
    _mode(viewer, "Network")
    assert _message(viewer).startswith("The input database model.sqlite has no nodes to draw")
    assert (names.winfo_ismapped(), ticks.winfo_ismapped(), views.winfo_ismapped()) == (True, False, False)
    _mode(viewer, "Single")
    _shows(viewer, [0.1])


def test_the_lists_and_the_variant_letters_choose_the_plot(viewer):
    """``high`` in the scenario list: its north, 0.6.  *Prices* in the plot list: its three lines on one page.  Back on
    *Shares*, the letter w draws the variant of that name."""
    names, plots = viewer._scenario_listbox, viewer._plot_tree
    x, y, width, height = names.bbox(1)
    click_at(names, x + width // 2, y + height // 2)
    _shows(viewer, [0.6])

    def click_plot(iid: str) -> None:
        x, y, _width, height = plots.bbox(iid)
        click_at(plots, x + 40, y + height // 2)

    click_plot("entry_1.2")
    _shows(viewer, [60.0, 70.0, 80.0])
    assert viewer._file_label.cget("text") == "File 1/1"
    click_plot("entry_1.1")
    _shows(viewer, [0.6])
    assert _title(viewer) == "Shares (1/3)"
    canvas = viewer._variant_canvas
    (letter,) = [item for item in canvas.find_all() if canvas.type(item) == "text" and canvas.itemcget(item, "text") == "w"
                 and canvas.coords(item)[1] < plots.bbox("entry_1.2")[1]]
    click_at(canvas, *map(int, canvas.coords(letter)))
    pump(viewer, lambda: _title(viewer) == "Shares again (1/3)", timeout=20)


def test_colors_opens_the_colours_window(viewer):
    from flextool.gui.dialogs.plot_settings_picker import PlotSettingsPicker

    titles: list[str] = []

    def read(picker) -> None:
        titles.append(picker.title())
        close_window(picker)

    with in_dialog(viewer, PlotSettingsPicker, read):
        press(viewer._change_colors_btn)
    assert len(titles) == 1 and titles[0]
