"""The main window's single-key shortcuts work from any widget of the main window, not while typing.

'a' selects all rows of Available scenarios, space checks / unchecks the selected available scenarios (as 'e' does
for the executed scenarios), F9 adds the checked scenarios to the execution list.  A text entry keeps the keys (it
types them), a focused button keeps its space (it presses the button), and another window never gets them.

Run headless:  xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_main_window_shortcuts.py --run-gui
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import pytest

from flextool.gui.main_window import CHECK_OFF, CHECK_ON, MainWindow
from tests.gui.assistant.tk_helpers import key

pytestmark = pytest.mark.gui

ROWS = ("s1", "s2", "s3")


@pytest.fixture
def main(open_window) -> MainWindow:
    window = open_window()
    for n, name in enumerate(ROWS, start=1):
        window.available_tree.insert("", "end", iid=name, values=(CHECK_OFF, n, name))
    window.update()
    return window


def _checked(window: MainWindow) -> list[str]:
    tree = window.available_tree
    return [iid for iid in tree.get_children() if tree.set(iid, "check") == CHECK_ON]


def test_a_selects_all_available_scenarios_from_another_widget(main):
    main.executed_tree.insert("", "end", iid="done", values=(CHECK_OFF, 1, "done", "", ""))
    for widget in (main.executed_tree, main.input_sources_tree, main.project_combo, main.select_all_btn):
        main.available_tree.selection_set(())
        key(widget, "<Key-a>")
        assert main.available_tree.selection() == ROWS, widget
        assert main.focus_get() is main.available_tree
    assert main.executed_tree.selection() == ()         # 'a' no longer selects all in the focused list


def test_the_select_all_button_selects_all_available_scenarios(main):
    main.executed_tree.insert("", "end", iid="done", values=(CHECK_OFF, 1, "done", "", ""))
    main.executed_tree.focus_force()
    main.update()
    main.select_all_btn.invoke()
    assert main.available_tree.selection() == ROWS
    assert main.executed_tree.selection() == ()


def test_space_toggles_the_selected_available_scenarios_from_another_widget(main):
    main.available_tree.selection_set(("s1", "s3"))
    key(main.project_combo, "<Key-space>")
    assert _checked(main) == ["s1", "s3"]
    key(main.project_combo, "<Key-space>")
    assert _checked(main) == []
    key(main.available_tree, "<Key-space>")              # in the list itself: toggled once, not twice
    assert _checked(main) == ["s1", "s3"]


def test_ctrl_a_selects_the_rows_of_the_list_it_is_pressed_in(main):
    """Ctrl+A in Executed scenarios selects its rows, not those of Available scenarios as A does; Ctrl+E ticks
    nothing."""
    for name in ("done", "too"):
        main.executed_tree.insert("", "end", iid=name, values=(CHECK_OFF, 1, name, "", ""))
    key(main.executed_tree, "<Control-Key-a>")
    assert main.executed_tree.selection() == ("done", "too")
    assert main.available_tree.selection() == ()
    key(main.executed_tree, "<Control-Key-e>")
    assert [main.executed_tree.set(iid, "check") for iid in ("done", "too")] == [CHECK_OFF, CHECK_OFF]


def test_a_focused_button_keeps_its_space(main):
    pressed: list[str] = []
    main.select_all_btn.configure(command=lambda: pressed.append("pressed"))
    main.available_tree.selection_set(("s2",))
    key(main.select_all_btn, "<Key-space>")
    assert pressed == ["pressed"]
    assert _checked(main) == []


def test_typing_in_an_entry_of_the_main_window_reaches_no_shortcut(main):
    entry = ttk.Entry(main)
    entry.grid(row=99, column=0)
    main.available_tree.selection_set(("s1",))
    for sequence in ("<Key-a>", "<Key-space>", "<Key-A>"):
        key(entry, sequence)
    assert entry.get() == "a A"
    assert main.available_tree.selection() == ("s1",)
    assert _checked(main) == []
    assert main.focus_get() is entry


def test_another_window_gets_no_main_window_key(main):
    other = tk.Toplevel(main)
    frame = ttk.Frame(other, takefocus=True)
    frame.pack()
    main.available_tree.selection_set(("s1",))
    try:
        for sequence in ("<Key-a>", "<Key-space>", "<Key-e>"):
            key(frame, sequence)
        assert main.available_tree.selection() == ("s1",)
        assert _checked(main) == []
    finally:
        other.destroy()


def test_f9_adds_the_checked_scenarios_from_another_widget(main, monkeypatch):
    added: list[str] = []
    monkeypatch.setattr(main, "_on_add_to_execution", lambda: added.append("F9"))
    key(main.project_combo, "<F9>")
    assert added == ["F9"]
