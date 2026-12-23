"""How every text field of the FlexTool window behaves, whichever dialog it is in.

Ctrl+A selects all of the text in a one-line field (``Entry``, ``ttk.Entry``, ``Combobox``, ``Spinbox``) and in a
``Text``, as in other programs.  Tk's own binding moves the cursor to the start of the line (an Emacs key), so a
name typed after Ctrl+A was put in front of the old one.  The binding is on the widget classes, so it serves the
dialogs too, and it ends the event there: the main window's application-wide Ctrl+A (select all rows of a list)
does not also fire.
"""
from __future__ import annotations

import tkinter as tk

#: The classes of the one-line text fields (Tk and ttk).
_LINE_CLASSES = ("Entry", "TEntry", "TCombobox", "Spinbox", "TSpinbox")
_SEQUENCES = ("<Control-Key-a>", "<Control-Key-A>")


def _select_line(event: tk.Event) -> str:  # type: ignore[type-arg]
    widget = event.widget
    try:
        widget.select_range(0, "end")
        widget.icursor("end")
    except (tk.TclError, AttributeError):
        pass
    return "break"


def _select_text(event: tk.Event) -> str:  # type: ignore[type-arg]
    widget = event.widget
    try:
        widget.tag_add("sel", "1.0", "end-1c")
        widget.mark_set("insert", "end-1c")
    except (tk.TclError, AttributeError):
        pass
    return "break"


def install_select_all(root: tk.Misc) -> None:
    """Bind Ctrl+A to select all in every text field of *root*'s application (Tk thread, once at start)."""
    for sequence in _SEQUENCES:
        for cls in _LINE_CLASSES:
            root.bind_class(cls, sequence, _select_line)
        root.bind_class("Text", sequence, _select_text)
