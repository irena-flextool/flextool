"""Cross-platform helper functions for opening files and launching external tools."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from flextool._child_python import python_module_argv

if TYPE_CHECKING:
    import tkinter as tk

logger = logging.getLogger(__name__)


def _clean_env() -> dict[str, str]:
    """Return a copy of os.environ without Python virtualenv variables.

    LibreOffice and other desktop apps bundle their own Python and crash
    (std::bad_alloc) if they inherit PYTHONPATH/VIRTUAL_ENV from the
    parent process.  This only affects the child process — the current
    Python process keeps its full environment.
    """
    env = {
        k: v for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "VIRTUAL_ENV", "VIRTUAL_ENV_DISABLE_PROMPT",
                     "PYTHONHOME", "CONDA_PREFIX", "CONDA_DEFAULT_ENV")
    }
    if "VIRTUAL_ENV" in os.environ:
        venv_bin = os.path.join(os.environ["VIRTUAL_ENV"], "bin")
        env["PATH"] = os.pathsep.join(
            p for p in os.environ.get("PATH", "").split(os.pathsep)
            if p != venv_bin
        )
    return env


def open_file_in_default_app(filepath: Path) -> None:
    """Open a file using the OS default application.

    Windows: os.startfile
    macOS: subprocess.Popen(['open', str(filepath)])
    Linux: subprocess.Popen(['xdg-open', str(filepath)])

    Raises:
        OSError: If the file does not exist or the platform command fails.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise OSError(f"File does not exist: {filepath}")

    if sys.platform == "win32":
        os.startfile(str(filepath))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(filepath)])
    else:
        subprocess.Popen(
            ["xdg-open", str(filepath)],
            start_new_session=True,
            env=_clean_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def open_folder(dirpath: Path) -> None:
    """Open a folder in the OS file manager.

    Windows: os.startfile
    macOS: subprocess.Popen(['open', str(dirpath)])
    Linux: subprocess.Popen(['xdg-open', str(dirpath)])

    Raises:
        OSError: If the directory does not exist.
    """
    dirpath = Path(dirpath)
    if not dirpath.is_dir():
        raise OSError(f"Directory does not exist: {dirpath}")

    if sys.platform == "win32":
        os.startfile(str(dirpath))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(dirpath)])
    else:
        subprocess.Popen(
            ["xdg-open", str(dirpath)],
            start_new_session=True,
            env=_clean_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


#: Module run (``python -m``) to start the standalone Spine DB editor — the
#: target of Spine Toolbox's ``spine-db-editor`` console script.
SPINE_DB_EDITOR_MODULE = "spinetoolbox.spine_db_editor.main"


def spine_toolbox_available() -> bool:
    """Whether Spine Toolbox is importable by the interpreter running FlexTool.

    Deliberately not a PATH lookup: ``flextool-gui`` started from a venv that
    is not activated (``.venv/bin/flextool-gui``) does not have the venv's
    ``bin`` on PATH, and a ``spine-db-editor`` found on PATH may belong to a
    different environment.
    """
    import importlib.util

    return importlib.util.find_spec("spinetoolbox") is not None


def spine_db_editor_argv(db_urls: str | Sequence[str]) -> list[str]:
    """argv that opens *db_urls* (one URL or several, each a tab) in the
    Spine DB editor of the current environment
    (``<sys.executable> -P -m spinetoolbox.spine_db_editor.main -- <url>...``).

    The single source for every FlexTool launcher of the editor (GUI and
    CLI), so they cannot drift back to a PATH lookup.  ``-P`` keeps the
    current folder off ``sys.path`` (:mod:`flextool._child_python`); ``--``
    ends the options, so no URL is read as one.
    """
    urls = [db_urls] if isinstance(db_urls, str) else list(db_urls)
    return python_module_argv(SPINE_DB_EDITOR_MODULE, "--", *urls)


def open_spine_db_editor(db_urls: str | Sequence[str]) -> subprocess.Popen | None:
    """Launch the Spine DB editor on *db_urls* as a subprocess, using the
    current environment's Spine Toolbox (:func:`spine_db_editor_argv`)
    rather than a ``spine-db-editor`` found anywhere on PATH.

    Returns:
        The :class:`subprocess.Popen` object, or ``None`` if Spine Toolbox is
        not installed in this environment.
    """
    if not spine_toolbox_available():
        logger.warning(
            "Spine Toolbox (spinetoolbox) is not installed in this Python "
            "environment (%s); cannot open the Spine DB editor", sys.executable)
        return None

    try:
        proc = subprocess.Popen(spine_db_editor_argv(db_urls))
        return proc
    except OSError:
        logger.warning("Failed to launch the Spine DB editor", exc_info=True)
        return None


def set_process_dpi_awareness() -> None:
    """Mark the process DPI-aware on Windows, before the first Tk window.

    MUST be called **before** the Tk root (HWND) exists — Windows only
    honours ``SetProcessDpiAwareness`` while the process owns no windows.
    Called afterwards it is a silent no-op, leaving the process DPI-
    *unaware*: the OS then hands Tk a virtualized, bitmap-upscaled (blurry)
    screen and lies about its size. Setting awareness here makes Tk render
    at native pixels and report the true DPI, which ``apply_dpi_scaling``
    then converts into the matching ``tk scaling``. No-op off Windows
    (macOS handles Retina internally; Linux scales via ``tk scaling``).
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes
        # 1 = PROCESS_SYSTEM_DPI_AWARE.
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
    except Exception:
        pass


def apply_dpi_scaling(root: tk.Tk) -> float:
    """Detect the OS display scale factor and apply it to tkinter.

    Must be called **before** any widgets or themes are created so that
    default fonts (and everything derived from them) pick up the correct
    size.

    Resolution order:

    1. ``FLEXTOOL_DPI`` environment variable — explicit user override
       (e.g. ``FLEXTOOL_DPI=144``) for setups where auto-detection fails.
    2. On Windows, ``ctypes`` queries the system DPI directly (the process
       must already be DPI-aware via :func:`set_process_dpi_awareness`,
       called before the Tk root existed) and sets ``tk scaling`` to
       ``dpi / 72`` so fonts match the OS scale.
    3. On Linux/X11, ``Xft.dpi`` (set by GNOME/KDE/Xfce from the text
       scaling) is the most reliable hint, followed by ``GDK_SCALE`` and
       an ``xrandr``-derived DPI and last the X server's DPI
       (:func:`_linux_desktop_dpi`), capped so that the layout fits the
       screen (:func:`screen_cap_dpi`).  The xrandr fallback uses the monitor
       under the cursor at startup (which is where the WM will open
       the window on every desktop I've tested), and falls back to
       the primary monitor when the cursor's monitor reports a clearly
       bogus physical size (e.g. virtual / mirrored displays often
       report 0mm or copy a real monitor's dimensions verbatim).
    4. On macOS, Tk handles Retina internally — nothing to do.

    Once-at-startup is intentional.  ``tk scaling`` doesn't re-flow
    widgets that are already laid out, so changing it mid-session
    would only partially update the UI.

    A best-effort per-monitor handler in :class:`MainWindow` reapplies
    ``setup_fonts`` when ``winfo_fpixels('1i')`` swings by more than 10 %,
    so text rescales on monitor changes; widget positions still need a
    restart to fully re-flow.

    On Windows and Linux ``tk scaling`` is then set to ``dpi / 72``.

    Returns:
        ``dpi / 96``, the factor for the theme fonts sized in pixels for 96
        DPI (:func:`scale_theme_fonts`); 1.0 on macOS or when no DPI is found.
    """
    if sys.platform == "darwin":
        return 1.0

    dpi: float | None = None
    _XFT_POINT_DPI[0] = xft_dpi() if sys.platform not in ("win32", "darwin") else None

    # Explicit override always wins.
    flextool_dpi = os.environ.get("FLEXTOOL_DPI")
    if flextool_dpi:
        try:
            dpi = float(flextool_dpi)
        except ValueError:
            pass

    if dpi is None and sys.platform == "win32":
        # Awareness is set earlier (set_process_dpi_awareness, before the Tk
        # root existed); here we only read the now-truthful system DPI.
        try:
            import ctypes
            dpi = ctypes.windll.user32.GetDpiForSystem()  # type: ignore[attr-defined]
        except Exception:
            pass
    elif dpi is None:
        dpi = min(_linux_desktop_dpi(root, _XFT_POINT_DPI[0]), screen_cap_dpi(*_screen_size(root)))

    if dpi is None or dpi <= 0:
        return 1.0
    # ``tk scaling`` is pixels per point: the documented ``dpi / 72`` makes
    # point-sized fonts (TkDefaultFont & co.) track the desktop scale. It is
    # set even when lower than Tk's startup value: on X11 Tk starts from the
    # X server's DPI (its mm size, e.g. 208 on a 4K panel), which is not the
    # desktop's text scaling (Xft.dpi 120 at GNOME 125 %). Tk's Xft fonts are
    # drawn at Xft.dpi when it is set, but everything Tk sizes from ``tk
    # scaling`` (lengths in points or mm, the plot toolbar's icons,
    # ``ui_metrics.scaled_px``) followed the X server instead.
    #
    # The factor returned is the *absolute* ``dpi / 96`` that lifts sv_ttk's
    # pixel fonts (sized for 96 DPI, immune to ``tk scaling``) to the same
    # DPI, so the pixel and point fonts scale together. Not ``new / current``:
    # on a DPI-aware Windows box Tk already reads the true DPI, so that ratio
    # collapses to ~1.0 and the pixel fonts would stay at their 96-DPI size.
    root.tk.call("tk", "scaling", dpi / 72.0)
    return dpi / 96.0


#: The screen, in pixels, that FlexTool's layout needs at 96 DPI: the main window's natural size (about
#: 1260 x 720 px) plus room for the desktop's panel and the window's title bar.
LAYOUT_PX_AT_96_DPI = (1280, 800)


def screen_cap_dpi(width: int, height: int) -> float:
    """The largest DPI at which the 96-DPI layout (:data:`LAYOUT_PX_AT_96_DPI`) still fits a *width* x *height*
    screen, never below 96: 96 on 1366 x 768, 130 on 1920 x 1080, 173 on 2560 x 1440, 259 on 3840 x 2160.

    Used on Linux, where the desktop's text scaling (Xft.dpi) is the same on every monitor and nothing stops a
    200 % setting meant for a 4K panel from being applied to a 1080p one.
    """
    layout_w, layout_h = LAYOUT_PX_AT_96_DPI
    return 96.0 * max(1.0, min(width / layout_w, height / layout_h))


def _screen_size(root: tk.Tk) -> tuple[int, int]:
    """Size of the primary monitor (the main window opens there), else of the whole X screen."""
    from flextool.gui.ui_metrics import primary_monitor_bounds

    bounds = primary_monitor_bounds()
    if bounds is not None:
        return bounds[2], bounds[3]
    return root.winfo_screenwidth(), root.winfo_screenheight()


#: The DPI at which Tk's Xft draws fonts sized in points: the desktop's Xft.dpi, read by
#: :func:`apply_dpi_scaling` (``None``: not read, or not set, so Tk turns points into pixels with ``tk scaling``).
_XFT_POINT_DPI: list[float | None] = [None]


def xft_dpi() -> float | None:
    """The desktop's ``Xft.dpi`` from ``xrdb -query`` (X11), or ``None`` when it is not set."""
    try:
        out = subprocess.check_output(
            ["xrdb", "-query"], text=True, encoding="utf-8", errors="replace", timeout=2, stderr=subprocess.DEVNULL,
        )
        for line in out.splitlines():
            if line.startswith("Xft.dpi:"):
                return float(line.split(":", 1)[1].strip())
    except Exception:
        pass
    return None


def xft_point_dpi() -> float | None:
    """The DPI at which Tk's Xft draws a font sized in points, when it is not ``tk scaling`` x 72: the Xft.dpi
    :func:`apply_dpi_scaling` found (``ui_metrics.font_size`` then gives sizes in pixels)."""
    return _XFT_POINT_DPI[0]


def _linux_desktop_dpi(root: tk.Tk, xft: float | None) -> float:
    """The desktop's DPI on Linux / X11.

    ``Xft.dpi`` (*xft*: GNOME, KDE and Xfce write it from their text-scaling
    setting) is taken as it is, also below 96.  Without it, ``GDK_SCALE`` x 96
    , the xrandr DPI of the monitor under the cursor and last the X server's
    DPI are hints of the screen rather than a user choice, so they are never
    taken below 96: a physical DPI of 82 (27" 1080p) keeps the 96-DPI layout.
    """
    if xft is not None:
        return xft
    dpi: float | None = None
    gdk_scale = os.environ.get("GDK_SCALE")
    if gdk_scale:
        try:
            dpi = 96.0 * float(gdk_scale)
        except ValueError:
            pass
    if dpi is None:
        try:
            cursor_x, cursor_y = root.winfo_pointerxy()
        except Exception:
            cursor_x, cursor_y = (None, None)
        dpi = _xrandr_dpi_for_window(cursor_x, cursor_y)
    if dpi is None:
        # No monitor size from xrandr (Xvfb, VNC and virtual displays report
        # 0 mm): the X server's own DPI, from which Tk derived its scaling.
        dpi = float(root.tk.call("tk", "scaling")) * 72.0
    return max(dpi, 96.0)


def log_dpi_diagnostics(root: tk.Tk) -> None:
    """Log ground-truth DPI / font-scaling values for support diagnosis.

    Call this once at startup AFTER the theme and fonts are configured (so
    the theme's own fonts exist). Emitted at WARNING so the single line lands
    in ``flextool_gui.log`` regardless of the configured level; marked
    ``file_only`` so the console handler does not print it at every start.

    The point is to stop guessing: it reveals the real display DPI, whether
    the process is genuinely DPI-aware, the effective ``tk scaling``, and —
    crucially — that the sv_ttk theme paints widgets with PIXEL-sized fonts
    (negative ``size``) that ``tk scaling`` cannot affect. That distinguishes
    a 100%-scale no-op from a silent DPI-awareness failure in one run.
    """
    import tkinter.font as tkfont
    parts: list[str] = []

    if sys.platform == "win32":
        try:
            import ctypes
            try:
                aw = ctypes.c_int(-1)
                ctypes.windll.shcore.GetProcessDpiAwareness(  # type: ignore[attr-defined]
                    None, ctypes.byref(aw),
                )
                awareness = aw.value  # 0=unaware 1=system 2=per-monitor
            except Exception:
                awareness = -1
            try:
                sysdpi: object = ctypes.windll.user32.GetDpiForSystem()  # type: ignore[attr-defined]
            except Exception:
                sysdpi = "err"
            parts.append(f"awareness={awareness}(0=unaware,1=system,2=permon)")
            parts.append(f"GetDpiForSystem={sysdpi}")
        except Exception:
            parts.append("win_dpi=err")

    for label, getter in (
        ("tk_scaling", lambda: f"{float(root.tk.call('tk', 'scaling')):.4f}"),
        ("fpixels_1i", lambda: f"{float(root.winfo_fpixels('1i')):.1f}"),
        ("screen", lambda: f"{root.winfo_screenwidth()}x{root.winfo_screenheight()}"),
    ):
        try:
            parts.append(f"{label}={getter()}")
        except Exception:
            pass

    for name in ("TkDefaultFont", "TkHeadingFont", "TkFixedFont"):
        try:
            sz = tkfont.nametofont(name).cget("size")
            parts.append(f"{name}={sz}{'pt' if sz > 0 else 'px'}")
        except Exception:
            pass
    try:
        sv = tkfont.Font(root=root, name="SunValleyBodyFont", exists=True)
        parts.append(f"SunValleyBodyFont={sv.cget('size')}px(scaling-immune)")
    except Exception:
        parts.append("SunValleyBodyFont=absent")

    parts.append(f"FLEXTOOL_DPI={os.environ.get('FLEXTOOL_DPI', '<auto>')}")
    logger.warning("DPI-DIAG: %s", " ".join(parts), extra={"file_only": True})


def _xrandr_monitors() -> list[dict]:
    """Parse all connected monitors from xrandr.

    Returns a list of dicts with keys: name, primary, x, y, w, h,
    mm_w, mm_h, dpi.  Empty list if xrandr is unavailable.
    """
    import re
    try:
        out = subprocess.check_output(
            ["xrandr"], text=True, encoding="utf-8", errors="replace", timeout=2, stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    monitors: list[dict] = []
    # Match e.g. "DP-0 connected primary 3840x2160+1920+0 ... 700mm x 390mm"
    pattern = re.compile(
        r"^(\S+)\s+connected\s+(primary\s+)?(\d+)x(\d+)\+(\d+)\+(\d+)"
        r".*?(\d+)mm\s+x\s+(\d+)mm",
    )
    for line in out.splitlines():
        m = pattern.match(line)
        if not m:
            continue
        name = m.group(1)
        primary = bool(m.group(2))
        w, h, x, y = int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6))
        mm_w, mm_h = int(m.group(7)), int(m.group(8))
        dpi = (w / mm_w) * 25.4 if mm_w > 0 else 0.0
        monitors.append({
            "name": name, "primary": primary,
            "x": x, "y": y, "w": w, "h": h,
            "mm_w": mm_w, "mm_h": mm_h, "dpi": dpi,
        })
    return monitors


def _xrandr_dpi_for_window(x: int | None, y: int | None) -> float | None:
    """DPI for the monitor at (x, y); falls back to primary when sensible.

    A monitor is "suspect" when its physical-size readings are 0
    (virtual / mirrored / headless) or when its derived DPI is < 80
    (impossibly low — typically a virtual buffer claiming a real
    monitor's mm dimensions but at a fraction of the resolution).
    Suspect monitors are skipped in favour of the primary or the
    highest-DPI real monitor.
    """
    monitors = _xrandr_monitors()
    if not monitors:
        return None

    def is_real(m: dict) -> bool:
        return m["mm_w"] > 0 and m["dpi"] >= 80.0

    chosen = None
    if x is not None and y is not None:
        for m in monitors:
            if (m["x"] <= x < m["x"] + m["w"]
                    and m["y"] <= y < m["y"] + m["h"]):
                chosen = m
                break
    if chosen is not None and is_real(chosen):
        return chosen["dpi"]

    primary = next((m for m in monitors if m["primary"]), None)
    if primary is not None and is_real(primary):
        return primary["dpi"]

    real = [m for m in monitors if is_real(m)]
    if real:
        # Pick the highest-DPI real monitor as the safest default —
        # users on hi-DPI displays would rather have slightly oversized
        # widgets than unreadable ones.
        return max(real, key=lambda m: m["dpi"])["dpi"]

    return None


#: The sizes sv_ttk gave its SunValley* fonts (pixels at 96 DPI), by font name, and the DPI factor they were
#: scaled by: read once after ``sv_ttk.set_theme`` (:func:`scale_theme_fonts`), so that the font size setting can
#: rescale them later (:func:`set_theme_text_scale`).
_THEME_FONT_BASE: dict[str, int] = {}
_THEME_FACTOR = [1.0]


def scale_theme_fonts(root: tk.Tk, factor: float) -> None:
    """Rescale hardcoded theme fonts (e.g. sv_ttk's SunValley* fonts).

    sv_ttk defines its own fonts with absolute pixel sizes that do not
    respond to ``tk scaling``.  This function finds all ``SunValley*``
    fonts and multiplies their size by *factor* (``dpi / 96`` from
    :func:`apply_dpi_scaling`; below 1 when the desktop text scaling is).

    Must be called **after** ``sv_ttk.set_theme()`` (which creates the
    fonts).
    """
    import tkinter.font as tkfont

    _THEME_FONT_BASE.clear()
    _THEME_FACTOR[0] = factor
    for name in tkfont.names(root):
        if name.startswith("SunValley"):
            font = tkfont.Font(root=root, name=name, exists=True)
            _THEME_FONT_BASE[name] = int(font.cget("size"))
    set_theme_text_scale(root, 1.0)


def set_theme_text_scale(root: tk.Misc, text_scale: float) -> None:
    """Set the SunValley* fonts to their sv_ttk size x the DPI factor x *text_scale* (the font size setting over
    :data:`~flextool.gui.ui_metrics.THEME_FONT_BODY_PT`), so the theme's text follows the font size setting as the Tk fonts do."""
    import tkinter
    import tkinter.font as tkfont

    for name, base in _THEME_FONT_BASE.items():
        try:
            font = tkfont.Font(root=root, name=name, exists=True)
        except tkinter.TclError:
            continue
        # Negative size = pixels, positive = points; scale either way.
        size = round(base * _THEME_FACTOR[0] * text_scale)
        if size != int(font.cget("size")):
            font.configure(size=size)


def _os_light_theme() -> bool | None:
    """Whether the desktop asks applications for a light theme: Windows ``AppsUseLightTheme``, macOS
    ``AppleInterfaceStyle`` (unset: light), Linux the GNOME ``color-scheme`` (or a ``gtk-theme`` named ``…dark``);
    ``None`` when it cannot be read."""
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
                return bool(winreg.QueryValueEx(key, "AppsUseLightTheme")[0])
        if sys.platform == "darwin":
            done = subprocess.run(["defaults", "read", "-g", "AppleInterfaceStyle"], capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=2)
            return "dark" not in done.stdout.lower()
        scheme = subprocess.run(["gsettings", "get", "org.gnome.desktop.interface", "color-scheme"],
                                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=2)
        value = scheme.stdout.strip().strip("'").lower()
        if scheme.returncode == 0 and value in ("prefer-dark", "prefer-light"):
            return value == "prefer-light"
        gtk = subprocess.run(["gsettings", "get", "org.gnome.desktop.interface", "gtk-theme"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=2)
        if gtk.returncode == 0 and gtk.stdout.strip():
            return "dark" not in gtk.stdout.lower()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


_OS_THEME: list[str] = []  # the desktop's theme, read once per process (a theme change needs a restart)


def resolve_theme(setting: str) -> str:
    """The theme the window uses for the UI setting *setting*: ``"light"`` or ``"dark"`` as chosen; ``"os"`` the
    desktop's (:func:`_os_light_theme`, dark when it cannot be read)."""
    if setting in ("light", "dark"):
        return setting
    if not _OS_THEME:
        _OS_THEME.append("light" if _os_light_theme() else "dark")
    return _OS_THEME[0]
