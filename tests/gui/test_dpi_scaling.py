"""``apply_dpi_scaling`` and ``scale_theme_fonts`` without a display.

A fake root stands in for Tk: it starts at the ``tk scaling`` Tk derives from the X server DPI (X dpi / 72) and
records what the function sets.  ``sys.platform``, ``xrdb -query``, ``xrandr`` and the environment are faked, so
each case is one (platform, Xft.dpi, X dpi) combination.

Expected values are derived by hand from the rule in ``docs/flextool_gui_interface.md`` ("Display scaling"):
``tk scaling = dpi / 72`` (pixels per point) and the sv_ttk pixel fonts scaled by ``dpi / 96`` (sv_ttk sizes them
for 96 DPI), where the DPI is FLEXTOOL_DPI, else Xft.dpi, else GDK_SCALE x 96, else the xrandr DPI of the monitor,
else the X server's DPI (the last three never below 96).  On Linux the DPI is capped so that the 96-DPI layout
(1280 x 800 px) still fits the primary monitor: cap = 96 x max(1, min(width / 1280, height / 800)).  macOS is left
to Tk.  The Tk-font tests at the end need a display (``--run-gui``).
"""
from __future__ import annotations

import subprocess
import sys

import pytest

import flextool.gui.platform_utils as platform_utils
import flextool.gui.ui_metrics as ui_metrics
from flextool.gui.platform_utils import apply_dpi_scaling, scale_theme_fonts, screen_cap_dpi, set_theme_text_scale


class _FakeTk:
    def __init__(self, scaling: float) -> None:
        self.scaling = scaling
        self.set_calls: list[float] = []

    def call(self, *args: object) -> object:
        assert args[:2] == ("tk", "scaling"), args
        if len(args) == 3:
            self.scaling = float(args[2])  # type: ignore[arg-type]
            self.set_calls.append(self.scaling)
            return ""
        return self.scaling


class _FakeRoot:
    """What ``apply_dpi_scaling`` uses of a Tk root; ``x_dpi`` is the DPI the X server reports, *screen* its size."""

    def __init__(self, x_dpi: float, screen: tuple[int, int] = (3840, 2160)) -> None:
        self.tk = _FakeTk(x_dpi / 72.0)
        self.screen = screen

    def winfo_screenwidth(self) -> int:
        return self.screen[0]

    def winfo_screenheight(self) -> int:
        return self.screen[1]

    def winfo_pointerxy(self) -> tuple[int, int]:
        return (10, 10)


def _xrandr_line(width: int, height: int, dpi: float) -> str:
    """One connected-monitor line of ``xrandr`` whose mm size gives *dpi*."""
    mm_w = round(width * 25.4 / dpi)
    mm_h = round(height * 25.4 / dpi)
    return f"screen connected primary {width}x{height}+0+0 (normal) {mm_w}mm x {mm_h}mm\n"


@pytest.fixture(autouse=True)
def _fresh_scaling_state(monkeypatch):
    """The module state apply_dpi_scaling / scale_theme_fonts write, fresh per test and restored after it."""
    monkeypatch.setattr(platform_utils, "_XFT_POINT_DPI", [None])
    monkeypatch.setattr(platform_utils, "_THEME_FONT_BASE", {})
    monkeypatch.setattr(platform_utils, "_THEME_FACTOR", [1.0])


@pytest.fixture
def linux(monkeypatch):
    """Linux with no Xft.dpi, no GDK_SCALE, no FLEXTOOL_DPI and no xrandr, unless a test sets them."""
    monkeypatch.setattr(sys, "platform", "linux")
    for name in ("FLEXTOOL_DPI", "GDK_SCALE"):
        monkeypatch.delenv(name, raising=False)
    outputs: dict[str, str] = {}

    def fake_check_output(argv, **_kwargs):
        if argv[0] in outputs:
            return outputs[argv[0]]
        raise FileNotFoundError(argv[0])

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    # No screeninfo monitor: the fake root's screen size is the monitor.
    monkeypatch.setattr(ui_metrics, "primary_monitor_bounds", lambda: None)
    return outputs


# (Xft.dpi, X server dpi) -> tk scaling = Xft.dpi / 72, theme factor = Xft.dpi / 96, whatever the X server says.
@pytest.mark.parametrize(
    ("xft_dpi", "x_dpi", "scaling", "factor"),
    [
        (96, 96, 4 / 3, 1.0),        # 100 %: what Tk already had
        (120, 96, 5 / 3, 1.25),      # text scaling 1.25 on a 96-DPI X server
        (120, 208, 5 / 3, 1.25),     # the reported case: 4K panel, X server 208, desktop 1.25 -> lowered
        (144, 96, 2.0, 1.5),
        (192, 96, 8 / 3, 2.0),       # 200 % desktop: twice the 96-DPI layout (was 1.7 / 1.275)
        (96, 208, 4 / 3, 1.0),       # X server DPI from the panel size, desktop at 100 %
        (72, 96, 1.0, 0.75),         # desktop text scaling below 1 is honoured
    ],
)
def test_linux_xft_dpi_sets_scaling_even_when_lower(linux, xft_dpi, x_dpi, scaling, factor):
    linux["xrdb"] = f"Xft.antialias:\t1\nXft.dpi:\t{xft_dpi}\nXft.hinting:\t1\n"
    root = _FakeRoot(x_dpi)
    assert apply_dpi_scaling(root) == pytest.approx(factor)
    assert root.tk.scaling == pytest.approx(scaling)


@pytest.mark.parametrize(
    ("screen", "cap"),
    [
        ((1366, 768), 96.0),          # 1366/1280 = 1.067, 768/800 = 0.96 -> floor 1
        ((1920, 1080), 129.6),        # 1080/800 = 1.35
        ((2560, 1440), 172.8),        # 1440/800 = 1.8
        ((3840, 2160), 259.2),        # 2160/800 = 2.7
        ((1920, 1200), 144.0),        # min(1.5, 1.5)
        ((1280, 720), 96.0),          # smaller than the layout: never below 96
    ],
)
def test_screen_cap_dpi(screen, cap):
    assert screen_cap_dpi(*screen) == pytest.approx(cap)


@pytest.mark.parametrize(
    ("xft_dpi", "screen", "dpi"),
    [
        (144, (1366, 768), 96.0),     # 150 % on a 1366 x 768 laptop: the 96-DPI layout already fills it
        (120, (1366, 768), 96.0),
        (192, (1920, 1080), 129.6),   # 200 % on 1080p: capped at 1080/800 x 96
        (120, (1920, 1080), 120.0),   # under the cap: as the desktop says
        (192, (2560, 1440), 172.8),
        (192, (3840, 2160), 192.0),
        (72, (1366, 768), 72.0),      # below 96 is the desktop's choice, the cap only lowers
    ],
)
def test_linux_dpi_is_capped_by_the_screen(linux, xft_dpi, screen, dpi):
    linux["xrdb"] = f"Xft.dpi:\t{xft_dpi}\n"
    root = _FakeRoot(96, screen)
    assert apply_dpi_scaling(root) == pytest.approx(dpi / 96)
    assert root.tk.scaling == pytest.approx(dpi / 72)


def test_linux_cap_uses_the_primary_monitor_not_the_whole_x_screen(linux, monkeypatch):
    # Two monitors side by side make a 3286 x 1080 X screen; the primary is 1366 x 768.
    monkeypatch.setattr(ui_metrics, "primary_monitor_bounds", lambda: (0, 0, 1366, 768))
    linux["xrdb"] = "Xft.dpi:\t144\n"
    root = _FakeRoot(96, (3286, 1080))
    assert apply_dpi_scaling(root) == pytest.approx(1.0)


def test_flextool_dpi_is_not_capped(linux, monkeypatch):
    monkeypatch.setenv("FLEXTOOL_DPI", "192")
    root = _FakeRoot(96, (1366, 768))
    assert apply_dpi_scaling(root) == pytest.approx(2.0)


def test_linux_without_xft_dpi_uses_gdk_scale(linux, monkeypatch):
    monkeypatch.setenv("GDK_SCALE", "2")
    root = _FakeRoot(96)
    # 2 x 96 = 192 DPI.
    assert apply_dpi_scaling(root) == pytest.approx(2.0)
    assert root.tk.scaling == pytest.approx(192 / 72)


def test_linux_without_xft_dpi_uses_xrandr_dpi(linux):
    # 3840 px over 469 mm = 208.0 DPI (Xvfb -dpi 208 at 3840x2160).
    linux["xrandr"] = _xrandr_line(3840, 2160, 208)
    root = _FakeRoot(208)
    dpi = 3840 * 25.4 / round(3840 * 25.4 / 208)
    assert apply_dpi_scaling(root) == pytest.approx(dpi / 96)
    assert root.tk.scaling == pytest.approx(dpi / 72)


def test_linux_xrandr_dpi_below_96_keeps_the_96_dpi_layout(linux):
    # 27" 1080p: 1920 px over 598 mm = 81.6 DPI -> floored at 96.
    linux["xrandr"] = "HDMI-1 connected primary 1920x1080+0+0 (normal) 598mm x 336mm\n"
    root = _FakeRoot(96)
    assert apply_dpi_scaling(root) == pytest.approx(1.0)
    assert root.tk.scaling == pytest.approx(96 / 72)


@pytest.mark.parametrize(("x_dpi", "dpi"), [(208, 208), (96, 96), (72, 96)])
def test_linux_without_any_hint_matches_theme_fonts_to_the_x_server_dpi(linux, x_dpi, dpi):
    # Xvfb / VNC: no Xft.dpi, no GDK_SCALE, xrandr reports 0 mm.  The X server DPI (floored at 96) is used, so the
    # theme fonts match the point fonts: X 208 -> factor 208/96 with Tk's own 208/72 kept.
    linux["xrandr"] = "screen connected 3840x2160+0+0 0mm x 0mm\n"
    root = _FakeRoot(x_dpi)
    assert apply_dpi_scaling(root) == pytest.approx(dpi / 96)
    assert root.tk.scaling == pytest.approx(dpi / 72)


def test_linux_flextool_dpi_overrides_xft_dpi(linux, monkeypatch):
    linux["xrdb"] = "Xft.dpi:\t120\n"
    monkeypatch.setenv("FLEXTOOL_DPI", "144")
    root = _FakeRoot(208)
    assert apply_dpi_scaling(root) == pytest.approx(1.5)
    assert root.tk.scaling == pytest.approx(2.0)


# Windows: unchanged by item 270 (these cases pass on the code before it).  FLEXTOOL_DPI stands in for
# GetDpiForSystem, which needs ctypes.windll.
@pytest.mark.parametrize("dpi", [96, 120, 144, 192])
def test_windows_scaling_is_dpi_over_72(monkeypatch, dpi):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("FLEXTOOL_DPI", str(dpi))
    root = _FakeRoot(dpi)   # a DPI-aware process: Tk already reads the true DPI
    assert apply_dpi_scaling(root) == pytest.approx(dpi / 96)
    assert root.tk.scaling == pytest.approx(dpi / 72)


def test_windows_system_dpi_is_not_capped_by_a_small_screen(monkeypatch):
    """GetDpiForSystem 144 (150 %) on a 1366 x 768 screen: dpi / 72 as before, no cap on Windows."""
    import ctypes
    import types

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("FLEXTOOL_DPI", raising=False)
    user32 = types.SimpleNamespace(GetDpiForSystem=lambda: 144)
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(user32=user32), raising=False)
    root = _FakeRoot(144, (1366, 768))
    assert apply_dpi_scaling(root) == pytest.approx(1.5)
    assert root.tk.scaling == pytest.approx(2.0)


def test_windows_sets_scaling_when_tk_guessed_otherwise(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("FLEXTOOL_DPI", "144")
    root = _FakeRoot(96)
    assert apply_dpi_scaling(root) == pytest.approx(1.5)
    assert root.tk.set_calls == [pytest.approx(2.0)]


@pytest.mark.parametrize("flextool_dpi", [None, "192"])
def test_macos_is_left_to_tk(monkeypatch, flextool_dpi):
    monkeypatch.setattr(sys, "platform", "darwin")
    if flextool_dpi is None:
        monkeypatch.delenv("FLEXTOOL_DPI", raising=False)
    else:
        monkeypatch.setenv("FLEXTOOL_DPI", flextool_dpi)
    root = _FakeRoot(72)
    assert apply_dpi_scaling(root) == 1.0
    assert root.tk.set_calls == []


class _FakeFont:
    sizes: dict[str, int] = {}

    def __init__(self, root=None, name: str = "", exists: bool = False) -> None:
        self.name = name

    def cget(self, option: str) -> int:
        assert option == "size"
        return self.sizes[self.name]

    def configure(self, size: int) -> None:
        self.sizes[self.name] = size


@pytest.mark.parametrize(
    ("factor", "expected"),
    [
        (1.0, {"SunValleyBodyFont": -14, "SunValleyCaptionFont": -12, "TkDefaultFont": 10}),
        # 14 x 1.25 = 17.5 -> 18 (round half to even), 12 x 1.25 = 15.
        (1.25, {"SunValleyBodyFont": -18, "SunValleyCaptionFont": -15, "TkDefaultFont": 10}),
        # Xft.dpi 72: 14 x 0.75 = 10.5 -> 10, 12 x 0.75 = 9.
        (0.75, {"SunValleyBodyFont": -10, "SunValleyCaptionFont": -9, "TkDefaultFont": 10}),
    ],
)
def test_scale_theme_fonts_scales_only_sun_valley_fonts_both_ways(monkeypatch, factor, expected):
    import tkinter.font as tkfont

    _FakeFont.sizes = {"SunValleyBodyFont": -14, "SunValleyCaptionFont": -12, "TkDefaultFont": 10}
    monkeypatch.setattr(tkfont, "names", lambda root=None: tuple(_FakeFont.sizes))
    monkeypatch.setattr(tkfont, "Font", _FakeFont)
    scale_theme_fonts(object(), factor)  # type: ignore[arg-type]
    assert _FakeFont.sizes == expected



def test_theme_fonts_follow_the_font_size_setting(monkeypatch):
    """Body size 12 pt at 120 DPI: SunValleyBody 14 x 1.25 x 1.2 = 21 px, Caption 12 x 1.25 x 1.2 = 18 px; back to
    10 pt gives the DPI-scaled sizes again (17.5 -> 18, 15)."""
    import tkinter.font as tkfont

    _FakeFont.sizes = {"SunValleyBodyFont": -14, "SunValleyCaptionFont": -12}
    monkeypatch.setattr(tkfont, "names", lambda root=None: tuple(_FakeFont.sizes))
    monkeypatch.setattr(tkfont, "Font", _FakeFont)
    scale_theme_fonts(object(), 1.25)  # type: ignore[arg-type]
    set_theme_text_scale(object(), 12 / 10)  # type: ignore[arg-type]
    assert _FakeFont.sizes == {"SunValleyBodyFont": -21, "SunValleyCaptionFont": -18}
    set_theme_text_scale(object(), 1.0)  # type: ignore[arg-type]
    assert _FakeFont.sizes == {"SunValleyBodyFont": -18, "SunValleyCaptionFont": -15}


# ── With a display (``--run-gui``, under xvfb) ─────────────────────────────────────────────────────────────────


@pytest.fixture()
def tk_root():
    import tkinter as tk

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("No display available")
    root.withdraw()
    saved = {name: tk.font.nametofont(name, root=root).configure()
             for name in ("TkDefaultFont", "TkHeadingFont", "TkCaptionFont")}
    yield root
    for name, options in saved.items():
        tk.font.nametofont(name, root=root).configure(**options)
    root.destroy()


@pytest.mark.gui
def test_x11_fonts_are_set_in_pixels_at_tk_scaling(tk_root, monkeypatch):
    """At tk scaling 2.0 (144 DPI) and body 10 pt: TkDefaultFont 20 px, TkHeadingFont 11 x 2 = 22 px,
    TkCaptionFont (12 pt) 24 px, when Xft would draw points at another DPI (Xft.dpi 192).  Xft then draws exactly
    these pixels, so a capped DPI reaches the Tk fonts too.  (Tk keeps the scaling in its own units, so 1.5 reads back as 1.5003: a .5 product
    would round either way.)"""
    import tkinter.font as tkfont

    if ui_metrics.is_x11(tk_root) is False:
        pytest.skip("X11 only")
    monkeypatch.setattr(platform_utils, "_XFT_POINT_DPI", [192.0])    # Xft.dpi 192, capped to 144
    tk_root.tk.call("tk", "scaling", 2.0)
    tkfont.nametofont("TkCaptionFont", root=tk_root).configure(size=12)
    ui_metrics.setup_fonts(tk_root, body_pt=10, code_pt=10)
    size = {name: int(tkfont.nametofont(name, root=tk_root).cget("size"))
            for name in ("TkDefaultFont", "TkHeadingFont", "TkCaptionFont")}
    assert size == {"TkDefaultFont": -20, "TkHeadingFont": -22, "TkCaptionFont": -24}
    assert ui_metrics.font_size(tk_root, 16) == -32


@pytest.mark.gui
@pytest.mark.parametrize("xft", [None, 144.0])
def test_x11_fonts_stay_in_points_when_xft_draws_them_at_flextools_dpi(tk_root, monkeypatch, xft):
    """No Xft.dpi (Tk uses tk scaling) or Xft.dpi 144 = 72 x tk scaling 2.0: points, as before."""
    import tkinter.font as tkfont

    monkeypatch.setattr(platform_utils, "_XFT_POINT_DPI", [xft])
    tk_root.tk.call("tk", "scaling", 2.0)
    ui_metrics.setup_fonts(tk_root, body_pt=10, code_pt=10)
    assert int(tkfont.nametofont("TkDefaultFont", root=tk_root).cget("size")) == 10
    assert ui_metrics.font_size(tk_root, 16) == 16


@pytest.mark.gui
def test_derived_font_keeps_a_size_in_pixels(tk_root):
    """A bold copy of a 15-px TkDefaultFont is 15 px; ``Font.copy()`` would turn it into points (15 at tk scaling
    1.0), which Xft draws at Xft.dpi."""
    import tkinter.font as tkfont

    tk_root.tk.call("tk", "scaling", 1.0)
    tkfont.nametofont("TkDefaultFont", root=tk_root).configure(size=-15)
    bold = ui_metrics.derived_font(tk_root, "TkDefaultFont", weight="bold")
    assert (int(bold.cget("size")), bold.cget("weight")) == (-15, "bold")


@pytest.mark.parametrize(
    ("pane_total", "cw", "expected"),
    [
        (1230, 8, 308),     # 1366 x 768 viewer: 25 % = 307.5 -> 308 (32 chars = 256 is less)
        (1728, 8, 432),     # 1920 x 1080: 25 %
        (1728, 16, 512),    # larger text: 32 chars = 512 > 25 %
        (700, 10, 320),     # narrow window: 32 characters (25 % = 175 would cut the plot names)
        (500, 10, 250),     # never more than half
        (0, 8, 0),
    ],
)
def test_result_viewer_left_column_default(pane_total, cw, expected):
    assert ui_metrics.default_left_pane_px(pane_total, cw) == expected
