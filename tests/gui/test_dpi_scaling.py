"""``apply_dpi_scaling`` and ``scale_theme_fonts`` without a display.

A fake root stands in for Tk: it starts at the ``tk scaling`` Tk derives from the X server DPI (X dpi / 72) and
records what the function sets.  ``sys.platform``, ``xrdb -query``, ``xrandr`` and the environment are faked, so
each case is one (platform, Xft.dpi, X dpi) combination.

Expected values are derived by hand from the rule in ``docs/flextool_gui_interface.md`` ("Display scaling"):
``tk scaling = dpi / 72`` (pixels per point) and the sv_ttk pixel fonts scaled by ``dpi / 96`` (sv_ttk sizes them
for 96 DPI), where the DPI is FLEXTOOL_DPI, else Xft.dpi, else GDK_SCALE x 96, else the xrandr DPI of the monitor,
else the X server's DPI (the last three never below 96).  macOS is left to Tk.
"""
from __future__ import annotations

import subprocess
import sys

import pytest

from flextool.gui.platform_utils import apply_dpi_scaling, scale_theme_fonts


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
    """What ``apply_dpi_scaling`` uses of a Tk root; ``x_dpi`` is the DPI the X server reports."""

    def __init__(self, x_dpi: float) -> None:
        self.tk = _FakeTk(x_dpi / 72.0)

    def winfo_pointerxy(self) -> tuple[int, int]:
        return (10, 10)


def _xrandr_line(width: int, height: int, dpi: float) -> str:
    """One connected-monitor line of ``xrandr`` whose mm size gives *dpi*."""
    mm_w = round(width * 25.4 / dpi)
    mm_h = round(height * 25.4 / dpi)
    return f"screen connected primary {width}x{height}+0+0 (normal) {mm_w}mm x {mm_h}mm\n"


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

