"""Central font metrics + scaling helpers for the FlexTool GUI.

All windows and dialogs should read sizes through ``get_metrics()`` so a
single ``setup_fonts()`` call at startup controls the whole UI.
"""
from __future__ import annotations

from dataclasses import dataclass
import re as _re
import sys
import tkinter as tk
import tkinter.font as tkfont


_GEOMETRY_RE = _re.compile(
    r"^(?P<w>\d+)x(?P<h>\d+)"
    r"(?:(?P<xs>[+-])(?P<x>\d+)(?P<ys>[+-])(?P<y>\d+))?$"
)


def clamp_geometry(
    saved: str,
    screen_w: int,
    screen_h: int,
    *,
    min_w: int,
    min_h: int,
    margin: int = 40,
) -> str | None:
    """Sanitise a saved Tk geometry string against the current screen.

    Returns ``None`` if *saved* is empty or malformed. Otherwise:

    * Width/height are clamped to ``[min_w, screen_w - margin]`` and
      ``[min_h, screen_h - margin]``.
    * If an ``+X+Y`` offset is present, it is kept only when the window
      would fit fully on-screen; otherwise the offset is dropped and the
      window is placed at ``+0+0`` (the WM picks the position).

    The ``margin`` reserves space for taskbars / docks.
    """
    if not saved:
        return None
    m = _GEOMETRY_RE.match(saved.strip())
    if not m:
        return None
    orig_w = int(m["w"])
    orig_h = int(m["h"])
    w = max(min_w, min(orig_w, max(min_w, screen_w - margin)))
    h = max(min_h, min(orig_h, max(min_h, screen_h - margin)))
    clamped_size = (w != orig_w) or (h != orig_h)
    if m["x"] is None:
        return f"{w}x{h}"
    x = int(m["x"])
    y = int(m["y"])
    if m["xs"] == "-":
        x = -x
    if m["ys"] == "-":
        y = -y
    # Drop the offset if the width/height had to be clamped or the window
    # would run off-screen — saved offsets from a different resolution
    # are not trustworthy in those cases.
    if (
        clamped_size
        or x < 0
        or y < 0
        or x + w > screen_w
        or y + h > screen_h - margin
    ):
        return f"{w}x{h}"
    return f"{w}x{h}+{x}+{y}"


def clamp_sash(
    saved_px: int,
    pane_total: int,
    *,
    min_px: int,
    max_frac: float = 0.85,
) -> int:
    """Keep a saved sash position inside the current pane.

    Returns 0 when *saved_px* is 0 or ``pane_total`` is too small to honour
    ``min_px`` — callers should treat 0 as "leave default".
    """
    if saved_px <= 0 or pane_total <= 0:
        return 0
    upper = int(pane_total * max_frac)
    if upper <= min_px:
        return 0
    return max(min_px, min(saved_px, upper))


#: The share of the result viewer's width the Scenarios / Plots column gets by default; the plots get the rest.
VIEWER_LEFT_SHARE = 0.25


def default_left_pane_px(pane_total: int, char_width: int) -> int:
    """Default width of the result viewer's left column: :data:`VIEWER_LEFT_SHARE` of *pane_total*, but at least
    32 characters (plot names stay readable on a small screen) and at most half of it."""
    if pane_total <= 0:
        return 0
    return min(max(round(pane_total * VIEWER_LEFT_SHARE), char_width * 32), pane_total // 2)


def rescale_pixels(saved_px: int, saved_cw: int, current_cw: int) -> int:
    """Rescale a pixel value saved under one font metric to the current one.

    Returns ``saved_px`` unchanged when ``saved_cw`` is 0 (unknown), when
    the ratio is within 10%, or when either cw is non-positive. Otherwise
    returns ``round(saved_px * current_cw / saved_cw)``.

    Used to make saved sash positions survive a DPI change between
    sessions.  Window sizes are not rescaled: a saved size is a share of the
    monitor (often its full height), and ``resolve_saved_geometry`` already
    keys it by the monitor configuration.
    """
    if saved_px <= 0 or saved_cw <= 0 or current_cw <= 0:
        return saved_px
    ratio = current_cw / saved_cw
    if 0.90 <= ratio <= 1.10:
        return saved_px
    return round(saved_px * ratio)


def monitor_signature(window: tk.Misc | None = None) -> str:
    """Stable key identifying the current monitor *configuration*.

    Used to remember window placements per monitor layout: a window
    dragged onto the 4K while docked, then the laptop undocked, should not
    have its docked offset reused on the single internal panel. The
    signature changes whenever a monitor is added/removed/moved/resized, so
    each configuration keeps its own saved geometry.

    Built from the sorted ``WxH+X+Y`` rectangles reported by ``screeninfo``
    (order-independent). Falls back to ``virtual:<W>x<H>`` from the Tk
    virtual-desktop size when ``screeninfo`` is unavailable, and finally to
    ``"virtual:unknown"`` so callers always get a usable, hashable key.
    """
    try:
        from screeninfo import get_monitors
        monitors = list(get_monitors())
        if monitors:
            parts = sorted(
                f"{int(m.width)}x{int(m.height)}+{int(m.x)}+{int(m.y)}"
                for m in monitors
            )
            return "|".join(parts)
    except Exception:
        pass
    if window is not None:
        try:
            return f"virtual:{window.winfo_screenwidth()}x{window.winfo_screenheight()}"
        except tk.TclError:
            pass
    return "virtual:unknown"


def primary_monitor_bounds() -> tuple[int, int, int, int] | None:
    """Bounds ``(x, y, w, h)`` of the primary monitor, or ``None``.

    Used to place a window that has no prior position to detect a "current"
    monitor from (e.g. the main window at first launch). Prefers the monitor
    ``screeninfo`` flags ``is_primary``; otherwise the first enumerated one.
    Returns ``None`` when ``screeninfo`` is unavailable or enumerates none,
    so callers fall back to virtual-desktop sizing.
    """
    try:
        from screeninfo import get_monitors
        monitors = list(get_monitors())
    except Exception:
        return None
    if not monitors:
        return None
    chosen = next((m for m in monitors if getattr(m, "is_primary", False)), monitors[0])
    if chosen.width <= 1 or chosen.height <= 1:
        return None
    return (int(chosen.x), int(chosen.y), int(chosen.width), int(chosen.height))


def _monitor_bounds_screeninfo(
    window: tk.Misc,
) -> tuple[int, int, int, int] | None:
    """Per-monitor rectangle via the ``screeninfo`` package (flicker-free).

    Picks the monitor whose rectangle contains the centre of *window*; if
    no monitor claims the centre (e.g. the window straddles a gap), falls
    back to the primary monitor, then the first enumerated one. Returns
    ``None`` when ``screeninfo`` is missing or enumerates no monitors, so
    the caller can drop to the maximise-probe.
    """
    try:
        from screeninfo import get_monitors
    except Exception:
        return None
    try:
        monitors = list(get_monitors())
    except Exception:
        # screeninfo raises on headless / unusual display backends.
        return None
    if not monitors:
        return None
    try:
        window.update_idletasks()
        cx = window.winfo_x() + window.winfo_width() // 2
        cy = window.winfo_y() + window.winfo_height() // 2
    except tk.TclError:
        cx = cy = None
    chosen = None
    if cx is not None:
        for m in monitors:
            if m.x <= cx < m.x + m.width and m.y <= cy < m.y + m.height:
                chosen = m
                break
    if chosen is None:
        chosen = next((m for m in monitors if getattr(m, "is_primary", False)), None)
    if chosen is None:
        chosen = monitors[0]
    if chosen.width <= 1 or chosen.height <= 1:
        return None
    return (int(chosen.x), int(chosen.y), int(chosen.width), int(chosen.height))


def current_monitor_bounds(window: tk.Misc) -> tuple[int, int, int, int] | None:
    """Best-effort bounds ``(x, y, w, h)`` of the monitor showing *window*.

    Tk exposes no per-monitor geometry: ``winfo_screenwidth`` /
    ``winfo_screenheight`` report the FULL virtual desktop spanning *every*
    monitor, so sizing a window to those values stretches it across all
    screens (the dual-monitor "window covers both displays" bug).

    Prefers the ``screeninfo`` package (flicker-free, also yields the
    monitor's ``x``/``y`` origin). When it is unavailable or enumerates no
    monitors, falls back to momentarily maximising *window* — the window
    manager snaps a maximised window to the *current* monitor's usable area
    — then reading the resulting offset/size and restoring normal state.

    *window* should already be positioned (e.g. via ``geometry("+x+y")``) on
    the target monitor before calling, so both paths pick the right display.
    Returns ``None`` when every approach fails, so callers fall back to
    virtual-desktop sizing (no worse than before).

    Note: ``screeninfo`` reports the full monitor rectangle, not the WM work
    area, so callers should still reserve taskbar/dock space themselves; the
    maximise-probe path already excludes it.
    """
    bounds = _monitor_bounds_screeninfo(window)
    if bounds is not None:
        return bounds

    return _maximise_probe(window)


def _set_maximised(window: tk.Misc, on: bool) -> bool:
    # Windows / macOS use state('zoomed'); most Linux WMs honour the
    # '-zoomed' attribute. Try both; report whether either took.
    try:
        window.tk.call("wm", "state", window._w, "zoomed" if on else "normal")
        return True
    except tk.TclError:
        pass
    try:
        window.tk.call("wm", "attributes", window._w, "-zoomed", "1" if on else "0")
        return True
    except tk.TclError:
        return False


def _maximise_probe(
    window: tk.Misc, *, frame: bool = False
) -> tuple[int, int, int, int] | None:
    """Momentarily maximise *window* and read where the window manager put it.

    The window manager snaps a maximised window to the current monitor's
    usable area (taskbars excluded). Returns the client rectangle, or with
    *frame* the frame rectangle (the title bar and borders measured while
    maximised added back). ``None`` when the window cannot be maximised.
    """
    try:
        window.update_idletasks()
        if not _set_maximised(window, True):
            return None
        window.update_idletasks()
        x = window.winfo_x()
        y = window.winfo_y()
        w = window.winfo_width()
        h = window.winfo_height()
        top = border = 0
        if frame:
            m = _GEOMETRY_RE.match(window.wm_geometry())
            if m and m["x"] is not None and m["xs"] == "+" and m["ys"] == "+":
                border = max(0, window.winfo_rootx() - int(m["x"]))
                top = max(0, window.winfo_rooty() - int(m["y"]))
                x, y = int(m["x"]), int(m["y"])
        _set_maximised(window, False)
        window.update_idletasks()
        if w <= 1 or h <= 1:
            return None
        return (x, y, w + 2 * border, h + top + border)
    except tk.TclError:
        return None


def _intersect(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> tuple[int, int, int, int] | None:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2 = min(a[0] + a[2], b[0] + b[2])
    y2 = min(a[1] + a[3], b[1] + b[3])
    if x2 - x1 <= 1 or y2 - y1 <= 1:
        return None
    return (x1, y1, x2 - x1, y2 - y1)


def _work_area_windows(window: tk.Misc) -> tuple[int, int, int, int] | None:
    """``rcWork`` of the monitor nearest to *window* (Win32 ``GetMonitorInfoW``)."""
    try:
        import ctypes
        from ctypes import wintypes

        class _MonitorInfo(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
            ]

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        user32.MonitorFromWindow.restype = wintypes.HMONITOR
        user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MonitorInfo)]
        hwnd = int(window.winfo_toplevel().wm_frame(), 16)
        monitor = user32.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
        info = _MonitorInfo()
        info.cbSize = ctypes.sizeof(_MonitorInfo)
        if not monitor or not user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            return None
        r = info.rcWork
        return (int(r.left), int(r.top), int(r.right - r.left), int(r.bottom - r.top))
    except (AttributeError, OSError, ValueError, tk.TclError):
        return None


def _x11_cardinals(name: bytes) -> list[int] | None:
    """The CARDINAL values of the root window property *name* (``_NET_WORKAREA``), read with ``libX11``."""
    try:
        import ctypes
        import ctypes.util

        library = ctypes.util.find_library("X11")
        if not library:
            return None
        x11 = ctypes.CDLL(library)
    except OSError:
        return None
    c_ulong, c_long, c_int = ctypes.c_ulong, ctypes.c_long, ctypes.c_int
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XDefaultRootWindow.restype = c_ulong
    x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
    x11.XInternAtom.restype = c_ulong
    x11.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, c_int]
    x11.XGetWindowProperty.restype = c_int
    x11.XGetWindowProperty.argtypes = [
        ctypes.c_void_p, c_ulong, c_ulong, c_long, c_long, c_int, c_ulong,
        ctypes.POINTER(c_ulong), ctypes.POINTER(c_int), ctypes.POINTER(c_ulong),
        ctypes.POINTER(c_ulong), ctypes.POINTER(ctypes.c_void_p),
    ]
    x11.XFree.argtypes = [ctypes.c_void_p]
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    display = x11.XOpenDisplay(None)
    if not display:
        return None
    try:
        atom = x11.XInternAtom(display, name, 1)
        if not atom:
            return None
        actual_type = c_ulong()
        actual_format = c_int()
        count = c_ulong()
        remaining = c_ulong()
        data = ctypes.c_void_p()
        status = x11.XGetWindowProperty(
            display, x11.XDefaultRootWindow(display), atom, 0, 4096, 0, 6,  # XA_CARDINAL
            ctypes.byref(actual_type), ctypes.byref(actual_format), ctypes.byref(count),
            ctypes.byref(remaining), ctypes.byref(data),
        )
        if status != 0 or not data.value:
            return None
        try:
            if actual_format.value != 32:
                return None
            # Format-32 properties come back as an array of C longs.
            values = ctypes.cast(data, ctypes.POINTER(c_long))
            return [int(values[i]) for i in range(count.value)]
        finally:
            x11.XFree(data)
    finally:
        x11.XCloseDisplay(display)


def _work_area_x11(
    monitor: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int] | None:
    """``_NET_WORKAREA`` of the current desktop, cut to *monitor* (the work area spans all monitors)."""
    values = _x11_cardinals(b"_NET_WORKAREA")
    if not values or len(values) < 4:
        return None
    desktop = (_x11_cardinals(b"_NET_CURRENT_DESKTOP") or [0])[0]
    start = 4 * desktop if len(values) >= 4 * (desktop + 1) else 0
    area = tuple(values[start:start + 4])
    if area[2] <= 1 or area[3] <= 1:
        return None
    if monitor is None:
        return area  # type: ignore[return-value]
    return _intersect(area, monitor)  # type: ignore[arg-type]


def monitor_work_area(window: tk.Misc, *, probe: bool = True) -> tuple[int, int, int, int] | None:
    """The work area ``(x, y, w, h)`` of the monitor showing *window*: the
    rectangle a window's *frame* may cover, taskbars, panels and docks
    excluded.

    Windows reads ``rcWork`` of the nearest monitor; X11 reads
    ``_NET_WORKAREA`` from the root window (``libX11`` through ctypes, no
    ``xprop``) and cuts it to the ``screeninfo`` monitor; elsewhere (macOS)
    the maximise probe gives it, converted from the client to the frame
    rectangle; the last resort is the ``screeninfo`` monitor with the
    taskbar margin the Execution window uses (four lines) taken off the
    bottom. ``None`` when nothing is known.  *probe* False skips the
    maximise probe (it moves *window*), for callers that run while the
    user works in the window, such as a dropdown opening.
    """
    monitor = _monitor_bounds_screeninfo(window)
    if sys.platform.startswith("win"):
        area = _work_area_windows(window)
        if area is not None:
            return area
    else:
        try:
            system = window.tk.call("tk", "windowingsystem")
        except tk.TclError:
            system = ""
        if system == "x11":
            area = _work_area_x11(monitor)
            if area is not None:
                return area
        elif system == "aqua" and probe:
            area = _maximise_probe(window, frame=True)
            if area is not None:
                return area
    if monitor is not None:
        x, y, w, h = monitor
        try:
            margin = get_metrics(window).lh * 4
        except tk.TclError:
            margin = 80
        return (x, y, w, max(1, h - margin))
    return None


#: The room kept for a window's frame (title bar and borders) inside the work area, in text lines: the work area
#: bounds the frame, Tk's sizes are the window's inside.
_FRAME_LINES = 2


def work_area(window: tk.Misc) -> tuple[int, int, int, int]:
    """The work area ``(x, y, w, h)`` of the monitor showing *window* (:func:`monitor_work_area`, without the
    maximise probe), or the whole screen less four text lines for a taskbar when nothing is known."""
    area = monitor_work_area(window, probe=False)
    if area is not None:
        return area
    try:
        lines = get_metrics(window).lh * 4
    except tk.TclError:
        lines = 80
    return (0, 0, window.winfo_screenwidth(), max(1, window.winfo_screenheight() - lines))


def fit_to_screen(window: tk.Toplevel, wanted_w: int | None = None, wanted_h: int | None = None, *,
                  near: tk.Misc | None = None, beside: bool = False) -> str:
    """Size and place *window* on its first show so that all of it is inside the work area (:func:`work_area`) of
    the monitor of *near* (else of *window*); returns the geometry applied (``""`` when Tk refused).

    The size is *wanted_w* x *wanted_h* (``None``: the window's requested size), never more than the work area less
    the frame.  Only a size that was asked for or had to be cut is set: a dialog sized by its content keeps
    following it.  The place: with *near* and *beside*, right of *near* when the window fits there, else below it,
    else at the right edge of the work area (so the left part of *near*, its lists and run button, stays in
    view); with *near* only, centred on it; without *near*, where the window is.  Then moved inside the work area.
    Tk thread only.
    """
    try:
        window.update_idletasks()
        frame_h = get_metrics(window).lh * _FRAME_LINES
        frame_w = max(2, frame_h // 4)
        ax, ay, aw, ah = work_area(near if near is not None else window)
        max_w, max_h = max(1, aw - frame_w), max(1, ah - frame_h)
        req_w, req_h = window.winfo_reqwidth(), window.winfo_reqheight()
        w = min(wanted_w if wanted_w is not None else req_w, max_w)
        h = min(wanted_h if wanted_h is not None else req_h, max_h)
        sized = wanted_w is not None or wanted_h is not None or req_w > max_w or req_h > max_h
        if near is not None:
            top = near.winfo_toplevel()
            nx, ny, nw, nh = top.winfo_x(), top.winfo_y(), top.winfo_width(), top.winfo_height()
            if not beside:
                x, y = nx + (nw - w) // 2, ny + (nh - h) // 2
            elif nx + nw + frame_w + w <= ax + aw:
                x, y = nx + nw + frame_w, ny
            elif ny + nh + frame_h + h <= ay + ah:
                x, y = nx, ny + nh + frame_h
            else:
                x, y = ax + aw - w - frame_w, ay
        else:
            x, y = window.winfo_x(), window.winfo_y()
        x = max(ax, min(x, ax + aw - w - frame_w))
        y = max(ay, min(y, ay + ah - h - frame_h))
        geometry = f"{w}x{h}+{x}+{y}" if sized else f"+{x}+{y}"
        window.geometry(geometry)
        return geometry
    except tk.TclError:
        return ""


COMBOBOX_MIN_ROWS = 10
"""The fewest rows a fitted combobox dropdown asks for: Tk's default ``-height``, kept when the monitor is short."""


def dropdown_rows(n_values: int, room_px: int, row_px: int, minimum: int = COMBOBOX_MIN_ROWS) -> int:
    """The rows of a dropdown list of *n_values* items: as many as fit in *room_px* at *row_px* a row, never fewer
    than *minimum* and never more than *n_values* (at least one)."""
    fit = room_px // row_px if row_px > 0 else 0
    return max(1, min(n_values, max(minimum, fit)))


def fit_combobox_height(combo: tk.Misc, minimum: int = COMBOBOX_MIN_ROWS) -> int:
    """Set the dropdown height (``-height``) of the ttk combobox *combo* to as many rows of its values as fit on
    its monitor, and return it.

    The room is the larger of the space from the combobox's bottom to the work area's bottom and from the work
    area's top to the combobox's top: Tk posts the list upward when it does not fit below.  The row height and
    the list's frame are measured on the combobox's own popdown listbox, so the font, DPI and theme in use count.
    Meant as the combobox's ``postcommand``, which Tk runs before it sizes the list, so the height follows
    window moves, monitor changes, the number of values and the font size.  Without a known work area the
    height is *minimum*.
    """
    n_values = len(combo.tk.splitlist(combo.cget("values")))
    area = monitor_work_area(combo.winfo_toplevel(), probe=False)
    room = row = 0
    if area is not None:
        _ax, ay, _aw, ah = area
        top = combo.winfo_rooty()
        bottom = top + combo.winfo_height()
        popdown = str(combo.tk.call("ttk::combobox::PopdownWindow", combo))
        listbox = popdown + ".f.l"
        saved = combo.tk.call(listbox, "cget", "-height")
        try:
            # Ten rows: a shorter list would leave the popdown as tall as its scrollbar's minimum.
            combo.tk.call(listbox, "configure", "-height", 1)
            one = int(combo.tk.call("winfo", "reqheight", listbox))
            combo.tk.call(listbox, "configure", "-height", 10)
            ten = int(combo.tk.call("winfo", "reqheight", listbox))
            combo.tk.call("update", "idletasks")
            chrome = int(combo.tk.call("winfo", "reqheight", popdown)) - ten
        finally:
            combo.tk.call(listbox, "configure", "-height", saved)
        row = (ten - one) // 9
        frame = one - row + max(0, chrome)
        room = max(ay + ah - bottom, top - ay) - frame
    rows = dropdown_rows(n_values, room, row, minimum)
    combo.configure(height=rows)
    return rows


def resolve_saved_geometry(
    geom_map: dict[str, str],
    signature: str,
    screen_w: int,
    screen_h: int,
    *,
    min_w: int,
    min_h: int,
) -> str | None:
    """Pick the geometry saved for *signature* and make it safe to apply.

    Looks up *geom_map* by the current monitor *signature*, falling back to
    a ``"legacy"`` entry migrated from the old single-string format, and
    clamps it to the current screen and the window's minimum size
    (``clamp_geometry``).  The size is not rescaled for a font/DPI change:
    the user chose it against this monitor layout (a full-height window
    stays full height).  Returns ``None`` when nothing usable is saved, so
    callers keep the default placement.
    """
    if not geom_map:
        return None
    saved = geom_map.get(signature) or geom_map.get("legacy", "")
    if not saved:
        return None
    return clamp_geometry(saved, screen_w, screen_h, min_w=min_w, min_h=min_h)


def blend_rgb(base16: tuple[int, int, int], target_hex: str, frac: float) -> str:
    """Blend a 16-bit ``(r, g, b)`` base colour ``frac`` of the way toward
    ``target_hex`` (``#rrggbb``) and return an ``#rrggbb`` string.

    ``base16`` comes from ``winfo_rgb`` (each channel 0–65535), so the
    result tracks the widget's *actual* theme background/foreground:
    blending a near-black dark-mode base toward grey lightens it, while
    blending a near-white light-mode base toward grey darkens it — the
    same call gives the right "touch" of tint in either theme.
    """
    tr = int(target_hex[1:3], 16) * 257
    tg = int(target_hex[3:5], 16) * 257
    tb = int(target_hex[5:7], 16) * 257
    r = int(base16[0] + (tr - base16[0]) * frac)
    g = int(base16[1] + (tg - base16[1]) * frac)
    b = int(base16[2] + (tb - base16[2]) * frac)
    return f"#{r // 256:02x}{g // 256:02x}{b // 256:02x}"


def rgb_hex(base16: tuple[int, int, int]) -> str:
    """A 16-bit ``(r, g, b)`` from ``winfo_rgb`` as ``#rrggbb`` (the target of :func:`blend_rgb`)."""
    return f"#{base16[0] // 256:02x}{base16[1] // 256:02x}{base16[2] // 256:02x}"


@dataclass(frozen=True)
class FontMetrics:
    """Snapshot of derived font metrics. Cheap to recompute, immutable."""
    cw: int            # char width — TkDefaultFont.measure("0")
    lh: int            # line height — TkDefaultFont.metrics("linespace")
    em: int            # alias for cw, exposed for readability in spacing code
    row_height: int    # treeview row height (1.3 x the tree font's linespace, at least 18 px)
    plot_tree_row_height: int  # row height of the Result viewer's plot list (PLOT_TREE_ROW_FACTOR x row_height)


def is_x11(widget: tk.Misc) -> bool:
    """Whether Tk draws on X11 (Linux and the BSDs), where it renders fonts with Xft."""
    try:
        return str(widget.tk.call("tk", "windowingsystem")) == "x11"
    except tk.TclError:
        return False


def font_size(widget: tk.Misc, pt: float) -> int:
    """The Tk font size for *pt* points.

    Usually the points themselves: Tk turns them into pixels with ``tk scaling``.  But Tk's Xft (X11) draws a
    size in points at the desktop's ``Xft.dpi``; when that is not FlexTool's DPI (``apply_dpi_scaling`` capped it
    to fit the screen, or ``FLEXTOOL_DPI`` is set) the size is given in pixels at ``tk scaling`` (negative), so
    the text follows the rest of the GUI.
    """
    if not is_x11(widget):
        return round(pt)
    from flextool.gui.platform_utils import xft_point_dpi

    scaling = float(widget.tk.call("tk", "scaling"))
    point_dpi = xft_point_dpi()
    if point_dpi is None or abs(point_dpi - 72.0 * scaling) < 0.5:
        return round(pt)
    return -max(1, round(pt * scaling))


def derived_font(widget: tk.Misc | None, base: str, **changes: object) -> tkfont.Font:
    """A new font like the named font *base* with *changes* (``weight="bold"``, ``size=...``).

    Built from *base*'s configured options, not from ``Font.copy()`` / ``actual()``: those report a size in pixels
    as points, which Xft then draws at ``Xft.dpi``.  The caller keeps the returned object: a Font collected by
    the garbage collector deletes its font under the widgets that use it.
    """
    options = tkfont.nametofont(base, root=widget).configure()
    options.update(changes)
    return tkfont.Font(root=widget, **options)


#: Tk's standard named fonts that :func:`setup_fonts` does not size by role; on X11 they go through
#: :func:`font_size` as well.
_OTHER_TK_FONTS = ("TkCaptionFont", "TkSmallCaptionFont", "TkIconFont")

#: The body font size, in points, at which the theme's SunValley* fonts keep their sv_ttk size (x the DPI
#: factor); a body size of 9 pt draws them at 90 %.
THEME_FONT_BODY_PT = 10.0


def setup_fonts(root: tk.Misc, *, body_pt: int, code_pt: int) -> None:
    """Configure the six standard Tk named fonts with role-aware sizes.

    Sets:
      TkDefaultFont / TkTextFont / TkMenuFont = body_pt
      TkHeadingFont                          = body_pt + 1, bold
      TkTooltipFont                          = body_pt - 1
      TkFixedFont                            = code_pt

    Sizes are points, given to Tk through :func:`font_size` (points, or on
    X11 the pixels at ``tk scaling`` when Xft would draw points at another
    DPI), so they follow FlexTool's DPI.  On X11 the
    theme's SunValley* fonts also follow *body_pt* (scaled by body_pt /
    :data:`THEME_FONT_BODY_PT`,
    :func:`~flextool.gui.platform_utils.set_theme_text_scale`), so the font
    size setting changes all text; elsewhere they keep their DPI-scaled size.

    Idempotent: safe to call again to restyle the whole UI at runtime.
    """
    roles = {
        "TkDefaultFont": (body_pt, "normal"),
        "TkTextFont": (body_pt, "normal"),
        "TkMenuFont": (body_pt, "normal"),
        # heading — one point larger, bold. Bold weight already reads as a
        # heading next to the regular body; +2 looked oversized on Windows
        # (esp. the "Input sources" / "File outputs" section labels), so +1 is
        # enough lift without dominating the surrounding sv_ttk widgets.
        "TkHeadingFont": (body_pt + 1, "bold"),
        "TkTooltipFont": (max(body_pt - 1, 6), "normal"),
        # monospace / code: keep the platform-default family; only the size
        "TkFixedFont": (code_pt, None),
    }
    for name, (pt, weight) in roles.items():
        try:
            font = tkfont.nametofont(name, root=root)
            options: dict[str, object] = {"size": font_size(root, pt)}
            if weight is not None:
                options["weight"] = weight
            font.configure(**options)
        except tk.TclError:
            pass
    if is_x11(root):
        for name in _OTHER_TK_FONTS:
            try:
                font = tkfont.nametofont(name, root=root)
                size = int(font.cget("size"))
                if size > 0:
                    font.configure(size=font_size(root, size))
            except tk.TclError:
                pass
        from flextool.gui.platform_utils import set_theme_text_scale
        set_theme_text_scale(root, body_pt / THEME_FONT_BODY_PT)
    _sync_italic_fonts(root)


#: The suffix of the italic twin of a named font (:func:`italic_font`).
_ITALIC_SUFFIX = ".Italic"


def italic_font(widget: tk.Misc, base: str) -> str:
    """The name of the italic twin of the named font *base* (made on first use): *base*'s options, slanted.
    :func:`setup_fonts` brings every twin to its base again, so a changed font size reaches it."""
    name = base + _ITALIC_SUFFIX
    options = tkfont.nametofont(base, root=widget).configure()
    options["slant"] = "italic"
    flat = [item for key, value in options.items() for item in (f"-{key}", value)]
    # Made with Tk's own command: a tkinter Font object would delete the font when it is collected.
    widget.tk.call("font", "configure" if name in tkfont.names(root=widget) else "create", name, *flat)
    return name


def _sync_italic_fonts(root: tk.Misc) -> None:
    for name in tkfont.names(root=root):
        if name.endswith(_ITALIC_SUFFIX):
            try:
                italic_font(root, name.removesuffix(_ITALIC_SUFFIX))
            except tk.TclError:
                pass


def monitor_dpi(widget: tk.Misc) -> float:
    """Return the current monitor's effective DPI as Tk sees it.

    ``winfo_fpixels('1i')`` returns the pixels-per-inch Tk uses for sizing
    fonts and ttk widgets; it reflects the current value of ``tk scaling``,
    not the OS DPI on the monitor the window happens to be on. Wrapping it
    keeps callers from sprinkling magic strings.

    Note: for a true per-monitor DPI on Windows, the code path would be
    Win32 ``MonitorFromWindow`` + ``GetDpiForMonitor``; that is out of
    scope here. Users can set ``FLEXTOOL_DPI=...`` at startup as an
    override when auto-detection picks the wrong monitor.
    """
    try:
        return float(widget.tk.call("winfo", "fpixels", widget._w, "1i"))
    except (tk.TclError, AttributeError):
        return 96.0


def scaled_px(widget: tk.Misc, px: int) -> int:
    """*px*, a size in pixels chosen at 96 DPI, at the DPI Tk uses now
    (:func:`monitor_dpi`): twice as many at 192 DPI.  Never below *px*
    (macOS's logical 72 DPI and a lowered ``tk scaling`` keep the 96-DPI
    size)."""
    return max(px, round(px * monitor_dpi(widget) / 96.0))


PLOT_TREE_STYLE = "PlotTree.Treeview"
"""The ttk style of the Result viewer's Plots [P] list (single and comparison modes)."""

PLOT_TREE_ROW_FACTOR = 0.8
"""The plot list's rows are this fraction of the standard tree row height: the list is long, so it packs its rows
tighter than the other trees (still at least the tree font's linespace at 8-14 pt, so text is not clipped)."""


def get_metrics(root: tk.Misc | None = None) -> FontMetrics:
    """Compute current font metrics from TkDefaultFont. Safe to call any time."""
    default = tkfont.nametofont("TkDefaultFont")
    cw = default.measure("0")
    lh = default.metrics("linespace")
    # Treeview row height must track the font the tree ACTUALLY renders cell
    # text with — under sv_ttk that's SunValleyBodyFont, whose linespace runs
    # ~20% tighter than TkDefaultFont's at the same visual size. Deriving the
    # row height from TkDefaultFont (the old code) over-padded every row, so
    # rows looked sparse at all DPIs. A flat 1.3× of the real linespace gives
    # a comfortable click target without the gaps; the old max(24, …) px floor
    # is dropped because a fixed pixel doesn't scale and only inflated rows at
    # 96 DPI.
    tree_lh = lh
    try:
        import tkinter.ttk as ttk
        # lookup() returns a Tcl_Obj, not a str; str() yields the clean font
        # name ("SunValleyBodyFont"), whereas passing the Tcl_Obj straight to
        # nametofont raises "named font … does not already exist".
        tree_font_name = str(ttk.Style().lookup("Treeview", "font") or "")
        if tree_font_name:
            tree_lh = tkfont.nametofont(tree_font_name).metrics("linespace")
    except (tk.TclError, RuntimeError):
        pass
    row_height = max(18, round(tree_lh * 1.3))
    return FontMetrics(
        cw=cw,
        lh=lh,
        em=cw,
        row_height=row_height,
        plot_tree_row_height=round(row_height * PLOT_TREE_ROW_FACTOR),
    )


def apply_tree_row_heights(metrics: FontMetrics) -> None:
    """Set the Treeview row heights from *metrics*: the standard height on every tree, the plot list's tighter one
    on :data:`PLOT_TREE_STYLE`.  Called at startup and whenever the font size or DPI changes."""
    import tkinter.ttk as ttk
    style = ttk.Style()
    style.configure("Treeview", rowheight=metrics.row_height)
    style.configure(PLOT_TREE_STYLE, rowheight=metrics.plot_tree_row_height)
