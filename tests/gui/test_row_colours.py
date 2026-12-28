"""The row colours of the window's lists follow the theme (``flextool.gui.row_colours``).

Every row tag has a light and a dark look with the same options; tinted tags differ between the themes (a dark
background under the light theme's black text was the fault); a tree's tags take the look of the theme in use and
change with ``sv_ttk.set_theme``.  Run under ``xvfb-run -a``.
"""
from __future__ import annotations

from tkinter import ttk

import pytest

from flextool.gui.row_colours import DARK, ITALIC_TAGS, LIGHT, ROW_TAG_STYLES, configure_row_tags

#: The tags the main window's lists and the jobs list use (main_window, _source_actions, scenario_lists, execution
#: window): each needs a style.
LIST_TAGS = ("error", "empty", "retired", "flash_open", "external", "editing_source", "newer_source", "warned",
             "run_failed", "run_running", "run_no_results", "orphan", "failed", "forced")


def test_every_list_tag_has_a_light_and_a_dark_look():
    assert set(LIST_TAGS) == set(ROW_TAG_STYLES)
    for tag, looks in ROW_TAG_STYLES.items():
        assert set(looks) == {LIGHT, DARK}, tag
        assert set(looks[LIGHT]) == set(looks[DARK]), tag
        if looks[LIGHT]:
            assert looks[LIGHT] != looks[DARK], tag
    assert "input_changed" in ITALIC_TAGS and "input_changed" not in ROW_TAG_STYLES


def test_a_background_is_light_in_the_light_theme_and_dark_in_the_dark_one():
    def lightness(colour: str) -> float:
        r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
        return (r + g + b) / 3

    for tag, looks in ROW_TAG_STYLES.items():
        if "background" in looks[LIGHT]:
            assert lightness(looks[LIGHT]["background"]) > 180, tag
            assert lightness(looks[DARK]["background"]) < 110, tag


@pytest.mark.gui
def test_unknown_tags_are_refused(sv_ttk_root):
    with pytest.raises(KeyError):
        configure_row_tags(ttk.Treeview(sv_ttk_root), ("amber",))


@pytest.mark.gui
def test_the_tags_follow_the_theme(sv_ttk_root):
    import sv_ttk

    tree = ttk.Treeview(sv_ttk_root)
    configure_row_tags(tree, ("error", "warned", "input_changed"))
    try:
        assert str(tree.tag_configure("error", "background")) == "#6b2020"
        assert str(tree.tag_configure("warned", "foreground")) == "#ff9f43"
        sv_ttk.set_theme("light", sv_ttk_root)
        sv_ttk_root.update()
        assert str(tree.tag_configure("error", "background")) == ROW_TAG_STYLES["error"][LIGHT]["background"]
        assert str(tree.tag_configure("warned", "foreground")) == ROW_TAG_STYLES["warned"][LIGHT]["foreground"]
        assert str(tree.tag_configure("input_changed", "font")).endswith(".Italic")
    finally:
        sv_ttk.set_theme("dark", sv_ttk_root)
        tree.destroy()
