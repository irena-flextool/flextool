"""How every text field of the FlexTool window behaves, whichever dialog it is in.

A number field takes only what can become its number as it is typed (:func:`accept_numbers`).  Ctrl+A selects all of the text in a one-line field (``Entry``, ``ttk.Entry``, ``Combobox``, ``Spinbox``) and in a
``Text``, as in other programs.  Tk's own binding moves the cursor to the start of the line (an Emacs key), so a
name typed after Ctrl+A was put in front of the old one.  The binding is on the widget classes, so it serves the
dialogs too, and it ends the event there: the main window's application-wide Ctrl+A (select all rows of a list)
does not also fire.
"""
from __future__ import annotations

import re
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


#: What a number field may hold while it is typed: digits, and with decimals one decimal point; empty mid-edit.
_WHOLE = re.compile(r"\d*")
_DECIMAL = re.compile(r"\d*\.?\d*")


def number_text_ok(proposed: str, *, decimals: bool = False) -> bool:
    """Whether *proposed*, the text a key would leave in a number field, can still become its number: digits (and
    with *decimals* one decimal point), or empty.  A sign or a letter is refused."""
    return (_DECIMAL if decimals else _WHOLE).fullmatch(proposed) is not None


def accept_numbers(field: tk.Misc, *, decimals: bool = False) -> None:
    """Let the one-line field *field* (``Entry``, ``Spinbox``, their ttk forms) take only a whole number (with
    *decimals* also a decimal one, not negative) as it is typed (:func:`number_text_ok`): a refused key leaves
    the text as it was.  The arrows of a spinbox are not keys and still work."""
    command = (field.register(lambda proposed: number_text_ok(proposed, decimals=decimals)), "%P")
    field.configure(validate="key", validatecommand=command)
