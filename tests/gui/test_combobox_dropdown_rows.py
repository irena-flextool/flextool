"""The main window's project dropdown shows as many projects as fit on the monitor.

``dropdown_rows`` is the rule: ``min(projects, max(10, room // row))``, at least one row.  ``fit_combobox_height``
applies it when the list opens (the combobox's ``postcommand``), with the room taken from the monitor's work area
(the larger of below and above the combobox) and the row height measured on the popdown listbox.  The display
tests need ``--run-gui`` (under ``xvfb-run -a``); the work area is faked so the room is known.
"""
from __future__ import annotations

import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk
from types import SimpleNamespace

import pytest

import flextool.gui.ui_metrics as ui_metrics
from flextool.gui import main_window as mw
from flextool.gui.ui_metrics import dropdown_rows


def test_rows_capped_by_the_number_of_projects() -> None:
    # 800 px of room at 22 px a row: 800 // 22 = 36 rows fit, but only 35 projects.
    assert dropdown_rows(35, 800, 22) == 35


def test_rows_capped_by_the_room() -> None:
    # 500 px at 22 px a row: 500 // 22 = 22 rows fit (22 * 22 = 484 <= 500 < 506), 35 projects.
    assert dropdown_rows(35, 500, 22) == 22


def test_few_projects_give_a_short_list() -> None:
    # 5 projects, room for 36: the list has the 5.
    assert dropdown_rows(5, 800, 22) == 5


def test_short_room_keeps_ten_rows() -> None:
    # 150 px at 22 px a row: 6 rows fit, the minimum of 10 (Tk's default height) holds; 35 projects scroll.
    assert dropdown_rows(35, 150, 22) == 10
    # Unknown room (no work area, no measured row): the minimum.
    assert dropdown_rows(35, 0, 0) == 10


def test_never_zero_rows() -> None:
    assert dropdown_rows(0, 800, 22) == 1


@pytest.fixture
def combo():
    root = tk.Tk()
    try:
        import sv_ttk
        sv_ttk.set_theme("light", root)
    except Exception:  # the theme is optional for the rule; the GUI uses it
        pass
    root.geometry("+100+300")
    cb = ttk.Combobox(root, state="readonly", values=[f"project_{i:02d}" for i in range(35)])
    cb.pack()
    root.update()
    try:
        yield cb
    finally:
        root.destroy()


def _row_px(cb: ttk.Combobox) -> int:
    """A listbox row is the font's linespace + 1 + 2 x selectborderwidth (Tk's listbox geometry rule)."""
    lb = str(cb.tk.call("ttk::combobox::PopdownWindow", cb)) + ".f.l"
    font = tkfont.Font(root=cb, font=cb.tk.call(lb, "cget", "-font"))
    return font.metrics("linespace") + 1 + 2 * int(cb.tk.call(lb, "cget", "-selectborderwidth"))


def _post(cb: ttk.Combobox) -> None:
    cb.tk.call("ttk::combobox::Post", cb)
    cb.update_idletasks()
    cb.tk.call("ttk::combobox::Unpost", cb)


@pytest.mark.gui
def test_height_set_from_room_below_when_the_list_opens(combo, monkeypatch) -> None:
    top = combo.winfo_rooty()
    bottom = top + combo.winfo_height()
    row = _row_px(combo)
    # Room below for 20.5 rows; above, none.  The list's frame (listbox border, popdown padding: a few px) is
    # under half a row, so 20 rows fit.
    monkeypatch.setattr(ui_metrics, "monitor_work_area",
                        lambda _w, probe=True: (0, top, 1000, bottom - top + 20 * row + row // 2))
    combo.configure(postcommand=lambda: ui_metrics.fit_combobox_height(combo))
    _post(combo)
    assert int(combo.cget("height")) == 20
    lb = str(combo.tk.call("ttk::combobox::PopdownWindow", combo)) + ".f.l"
    assert int(combo.tk.call(lb, "cget", "-height")) == 20


@pytest.mark.gui
def test_height_uses_room_above_when_larger(combo, monkeypatch) -> None:
    top = combo.winfo_rooty()
    bottom = top + combo.winfo_height()
    row = _row_px(combo)
    # 15.5 rows above, 2 rows below: Tk posts the list upward, so the room above counts.
    monkeypatch.setattr(ui_metrics, "monitor_work_area",
                        lambda _w, probe=True: (0, top - 15 * row - row // 2, 1000,
                                                bottom - top + 15 * row + row // 2 + 2 * row))
    combo.configure(postcommand=lambda: ui_metrics.fit_combobox_height(combo))
    _post(combo)
    assert int(combo.cget("height")) == 15


@pytest.mark.gui
def test_main_window_project_dropdown_fits_tall_monitor_and_short(combo, monkeypatch) -> None:
    """The main window's postcommand sizes the project list: all 35 on a tall monitor, 10 on a short one."""
    top = combo.winfo_rooty()
    owner = SimpleNamespace(project_combo=combo)
    combo.configure(postcommand=lambda: mw.MainWindow._fit_project_combo_height(owner))
    monkeypatch.setattr(ui_metrics, "monitor_work_area", lambda _w, probe=True: (0, 0, 1000, top + 5000))
    _post(combo)
    assert int(combo.cget("height")) == 35
    row = _row_px(combo)
    monkeypatch.setattr(ui_metrics, "monitor_work_area",
                        lambda _w, probe=True: (0, top, 1000, combo.winfo_height() + 3 * row))
    _post(combo)
    assert int(combo.cget("height")) == 10
