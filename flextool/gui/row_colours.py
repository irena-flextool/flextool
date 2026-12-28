"""The row tags of the window's lists, with their look in the light and in the dark theme.

One table (:data:`ROW_TAG_STYLES`) holds every row colour of the main window's lists (input sources, available and
executed scenarios) and of the Execution window's jobs list: a light value for the light theme's near-white rows
and a dark value for the dark theme's near-black ones.  :func:`configure_row_tags` applies them to a tree for the
theme in use and again on ``<<ThemeChanged>>``.  An italic tag (:data:`ITALIC_TAGS`) keeps the text colour and
slants the text: a cue that is not a colour.
"""
from __future__ import annotations

import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

from flextool.gui.ui_metrics import italic_font

LIGHT = "light"
DARK = "dark"

# Shared values: grey for rows that are only informational, red for failed runs.
_GREY = {LIGHT: "#737373", DARK: "#8c8c8c"}
_RED = {LIGHT: "#c62828", DARK: "#ff6b6b"}
#: A run with warnings that change what the model did (``WarningSpec.changes_model``).
_ORANGE = {LIGHT: "#b35900", DARK: "#ff9f43"}


def _fg(values: dict[str, str]) -> dict[str, dict[str, str]]:
    return {theme: {"foreground": colour} for theme, colour in values.items()}


def _bg(light: str, dark: str) -> dict[str, dict[str, str]]:
    return {LIGHT: {"background": light}, DARK: {"background": dark}}


#: ``{tag: {theme: tag options}}``.
ROW_TAG_STYLES: dict[str, dict[str, dict[str, str]]] = {
    # Input sources.
    "error": _bg("#f5cdc9", "#6b2020"),          # FlexTool cannot use the file (or it is newer than FlexTool)
    "empty": _bg("#f8eab0", "#5c4a00"),          # no scenarios
    "retired": _fg(_GREY),                       # input file gone, results remain; or frozen at an older version
    "flash_open": _bg("#ec9c9c", "#aa3333"),     # an open refused: the file is open elsewhere (a brief flash)
    "external": {LIGHT: {}, DARK: {}},           # outside the project folder: the "→ path" after the name says it
    # Available scenarios.
    "editing_source": _bg("#cde0f5", "#1f3d5c"),  # the source is open in the database editor
    "newer_source": _fg(_GREY),                   # the database is newer than this FlexTool
    # Executed scenarios.
    "warned": _fg(_ORANGE),
    "run_failed": _fg(_RED),
    "run_running": _fg({LIGHT: "#1d5fb4", DARK: "#6aaef0"}),
    "run_no_results": _fg(_GREY),
    "orphan": _fg(_GREY),                         # its input source is no longer in the project
    # Execution jobs (their selected forms are drawn on the selection's blue: ``execution_window._SELECTED_FG``).
    "failed": _fg(_RED),
    "forced": _fg({LIGHT: "#8a6100", DARK: "#e0a800"}),
}

#: Tags drawn in italic in the list's own text colour: a run whose input file changed after it.
ITALIC_TAGS = ("input_changed",)


def theme_of(widget: tk.Misc) -> str:
    """The theme in use, :data:`LIGHT` or :data:`DARK` (``sun-valley-dark`` is dark; any other ttk theme light)."""
    return DARK if "dark" in str(ttk.Style(widget).theme_use()) else LIGHT


def style_font(widget: tk.Misc, style: str) -> str:
    """The named font the ttk style *style* draws with (``TkDefaultFont`` when it names none)."""
    name = str(ttk.Style(widget).lookup(style, "font") or "")
    return name if name in tkfont.names(root=widget) else "TkDefaultFont"


def configure_row_tags(tree: ttk.Treeview, tags: tuple[str, ...]) -> None:
    """Give *tree*'s row tags *tags* (keys of :data:`ROW_TAG_STYLES` or :data:`ITALIC_TAGS`) their look in the
    theme in use, and again whenever the theme changes."""
    unknown = [tag for tag in tags if tag not in ROW_TAG_STYLES and tag not in ITALIC_TAGS]
    if unknown:
        raise KeyError(f"row tags without a style: {unknown}")

    def apply(_event: tk.Event | None = None) -> None:  # type: ignore[type-arg]
        theme = theme_of(tree)
        italic = None
        if any(tag in ITALIC_TAGS for tag in tags):
            italic = italic_font(tree, style_font(tree, str(tree.cget("style") or "Treeview")))
        for tag in tags:
            if tag in ITALIC_TAGS:
                tree.tag_configure(tag, font=italic)
            else:
                tree.tag_configure(tag, **ROW_TAG_STYLES[tag][theme])

    apply()
    tree.bind("<<ThemeChanged>>", apply, add="+")
