"""A saved window size is restored as saved, whatever the text size: only the screen bounds it."""

from flextool.gui.ui_metrics import resolve_saved_geometry


def test_a_full_height_window_stays_full_height_after_a_text_size_change():
    # Saved full height on a 3840 x 2160 monitor while a character was 14 px wide; now it is 10 px wide.
    saved = {"3840x2160+0+0": "3187x2076+600+0"}
    assert resolve_saved_geometry(saved, "3840x2160+0+0", 3840, 2160, min_w=700, min_h=400) == "3187x2076+600+0"


def test_a_saved_size_that_fits_keeps_its_position():
    saved = {"3840x2160+0+0": "1630x1477+1558+44"}
    assert resolve_saved_geometry(saved, "3840x2160+0+0", 3840, 2160, min_w=700, min_h=400) == "1630x1477+1558+44"


def test_a_saved_size_is_clamped_to_the_screen_and_the_minimum():
    saved = {"legacy": "5000x300+0+0"}
    assert resolve_saved_geometry(saved, "1920x1080+0+0", 1920, 1080, min_w=700, min_h=400) == "1880x400"


def test_nothing_saved_for_this_monitor_layout_keeps_the_default():
    assert resolve_saved_geometry({"1920x1080+0+0": "800x600"}, "3840x2160+0+0", 3840, 2160,
                                  min_w=700, min_h=400) is None
