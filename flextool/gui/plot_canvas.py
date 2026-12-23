"""PlotCanvas — embeds a matplotlib FigureCanvasTkAgg with navigation toolbar."""

from __future__ import annotations

import logging
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import ttk

import numpy as np

from flextool.gui.downsampling import downsample_for_display
from flextool.gui.dialogs._modal_base import release_all_bindings
from flextool.gui.plot_cache import PlotCache

try:
    import matplotlib
    if matplotlib.get_backend().lower() != "tkagg":
        matplotlib.use("TkAgg")
except Exception:
    pass

import matplotlib.image as mpimage
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)

# Background color used to fill unused canvas area
_BG = "#f0f0f0"


def _windowing_system(widget: tk.Misc) -> str:
    try:
        return str(widget.tk.call("tk", "windowingsystem"))
    except tk.TclError:
        return ""


def wheel_units(num: int, delta: int, windowing_system: str) -> int:
    """The units one wheel event scrolls (positive: down).

    X11 sends Button-4 (up) / Button-5 (down); Windows ``<MouseWheel>`` with ``delta`` in multiples of 120 per
    notch (touchpads send less); macOS (aqua) ``delta`` in small steps.  Every event scrolls at least one unit.
    """
    if num == 4:
        return -3
    if num == 5:
        return 3
    if not delta:
        return 0
    if windowing_system == "aqua":
        return -delta
    notches = abs(delta) // 120 or 1
    return -notches if delta > 0 else notches


class PlotCanvas(ttk.Frame):
    """Embeds a matplotlib FigureCanvasTkAgg with navigation toolbar.

    Matplotlib's own ``<Configure>`` handler is permanently disconnected.
    Instead, this class manages figure sizing itself via a ``<Configure>``
    binding on the *PlotCanvas frame*, which only fires on real window
    resizes — not on internal button/style changes.  This eliminates
    jitter from the resize → draw → resize feedback loop.
    """

    def __init__(self, master: tk.Widget, **kwargs: object) -> None:
        super().__init__(master, **kwargs)

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self._raw_line_data: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._n_out: int = 3000
        self._cache = PlotCache()
        self._last_widget_size: tuple[int, int] = (0, 0)
        self._resize_pending: str | None = None
        #: Called (no arguments) after a resize changed the plot area's width or height; the result viewer uses it
        #: to re-fit the figure to the area (``fit_area.fit_to_area``).
        self.on_size_changed: Callable[[], None] | None = None
        self._natural_size_inches: tuple[float, float] = (6.0, 4.0)

        # Render figures at a DPI that sizes the plot text to the plot
        # tree's font (see _detect_system_dpi); recomputed on every new
        # figure and resize, so a font, theme or screen change follows.
        self._system_dpi: float = self._detect_system_dpi()

        # ── Scrollable container ──────────────────────────────────
        # A tk.Canvas with scrollbars wraps the matplotlib widget so
        # that figures larger than the window can be scrolled.
        self._scroll_canvas = tk.Canvas(self, background=_BG, highlightthickness=0)
        self._vscroll = ttk.Scrollbar(self, orient="vertical",
                                       command=self._scroll_canvas.yview)
        self._hscroll = ttk.Scrollbar(self, orient="horizontal",
                                       command=self._scroll_canvas.xview)
        self._scroll_canvas.configure(
            yscrollcommand=self._vscroll.set,
            xscrollcommand=self._hscroll.set,
        )
        self._scroll_canvas.grid(row=0, column=0, sticky="nsew")
        self._vscroll.grid(row=0, column=1, sticky="ns")
        self._hscroll.grid(row=1, column=0, sticky="ew")
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=0)
        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=0)

        # Create a blank figure that fills the canvas with a solid bg
        self._figure = Figure(facecolor=_BG)
        self._canvas = FigureCanvasTkAgg(self._figure, master=self._scroll_canvas)
        self._canvas_widget = self._canvas.get_tk_widget()
        self._canvas_widget.configure(background=_BG)
        # Place the matplotlib widget as a window on the scroll canvas
        self._inner_window = self._scroll_canvas.create_window(
            0, 0, window=self._canvas_widget, anchor="nw",
        )

        # ── Permanently disconnect matplotlib's resize handling ──
        # This prevents the <Configure> → resize() → draw_idle() →
        # <Configure> feedback loop that causes jitter.
        self._canvas_widget.unbind("<Configure>")
        self._canvas_widget.unbind("<Map>")

        # Instead, handle resizes ourselves on the PlotCanvas frame.
        # This only fires on real geometry changes (window resize,
        # paned-window sash), not on internal button style changes.
        self.bind("<Configure>", self._on_frame_configure)
        # A theme change can change the reference font: re-render.
        self.bind("<<ThemeChanged>>", self._on_frame_configure, add="+")

        # Monkey-patch the canvas widget's configure to silently ignore
        # width/height changes from matplotlib internals (draw/blit).
        self._orig_tk_configure = self._canvas_widget.configure

        def _no_resize_configure(**kw):
            kw.pop("width", None)
            kw.pop("height", None)
            if kw:
                self._orig_tk_configure(**kw)

        self._canvas_widget.configure = _no_resize_configure  # type: ignore[assignment]

        # Mouse-wheel scrolling: bound to ``all`` while the pointer is over the plot.  The commands ``bind_all``
        # registers are not deleted with the widget, so their names are kept and deleted at <Leave> and at
        # destroy (each holds this canvas, and through it the window).
        self._wheel_bindings: list[tuple[str, str]] = []
        self._scroll_canvas.bind("<Enter>", self._bind_mousewheel)
        self._scroll_canvas.bind("<Leave>", self._unbind_mousewheel)
        self.bind("<Destroy>", self._on_destroy_release_wheel, add="+")

        # NavigationToolbar2Tk calls pack() in its __init__, so it needs
        # a dedicated container frame managed by grid in the outer layout.
        toolbar_frame = ttk.Frame(self)
        toolbar_frame.grid(row=2, column=0, columnspan=2, sticky="ew")
        self._toolbar = NavigationToolbar2Tk(self._canvas, toolbar_frame)
        # The toolbar's x/y readout font is a 10-pt Font of matplotlib's own, set back to 10 pt at every
        # _rescale: give it the GUI's size for 10 pt (pixels where Xft would draw points at another DPI).
        self._fit_toolbar_font()
        rescale = self._toolbar._rescale

        def _rescale_keep_font() -> None:
            rescale()
            self._fit_toolbar_font()

        self._toolbar._rescale = _rescale_keep_font
        self._toolbar.update()

        # ── Hover tooltip for middle-truncated bar tick labels ──────
        # plot_bars.py middle-ellipsises long category labels and stashes the
        # full text on each axes (_flextool_bar_labels_full); reveal it when
        # the cursor is over a truncated tick label.
        self._tooltip_win: tk.Toplevel | None = None
        self._tooltip_label: tk.Label | None = None
        # Cached [(bbox, full_text)] for truncated tick labels, rebuilt lazily
        # after each draw (None = needs rebuild).
        self._label_hitmap: list[tuple[object, str]] | None = None
        self._canvas.mpl_connect("motion_notify_event", self._on_motion_tooltip)
        self._canvas.mpl_connect(
            "figure_leave_event", lambda _e: self._hide_label_tooltip()
        )

    def _bind_mousewheel(self, event: tk.Event | None = None) -> None:
        self._unbind_mousewheel()
        self._wheel_bindings = [
            (seq, self._scroll_canvas.bind_all(seq, self._on_mousewheel))
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>")
        ]

    def _unbind_mousewheel(self, event: tk.Event | None = None) -> None:
        bindings, self._wheel_bindings = self._wheel_bindings, []
        release_all_bindings(self, bindings)

    def _on_destroy_release_wheel(self, event: tk.Event) -> None:
        if event.widget is self:
            self._unbind_mousewheel()

    # Plot text is drawn this size relative to the plot tree's text: the same size.  (1.1 made the plots a tenth
    # larger when the GUI text on Linux stayed at its 96-DPI size; now it follows the desktop's text scaling.)
    _TEXT_TO_TREE_RATIO = 1.0
    # The plot tree's style; its font is the reference the plot text is sized to.
    _REFERENCE_STYLE = "PlotTree.Treeview"

    def _reference_font_em_px(self) -> float | None:
        """The pixel em of the plot tree's font (``PlotTree.Treeview``, falling back to ``TkDefaultFont``).

        A negative Tk font size is already in pixels; a positive one is in points and is converted with
        ``tk scaling`` (pixels per point)."""
        try:
            font = str(ttk.Style(self).lookup(self._REFERENCE_STYLE, "font")) or "TkDefaultFont"
        except tk.TclError:
            font = "TkDefaultFont"
        try:
            if font in self.tk.splitlist(self.tk.call("font", "names")):
                size = float(self.tk.call("font", "configure", font, "-size"))
            else:
                size = float(self.tk.call("font", "actual", font, "-displayof", self._w, "-size"))
            if size < 0:
                return -size
            if size > 0:
                return size * float(self.tk.call("tk", "scaling", "-displayof", self._w))
        except (tk.TclError, ValueError):
            pass
        return None

    def _detect_system_dpi(self) -> float:
        """Return the DPI to render figures at, so the plot text is sized to the GUI text next to it.

        The figure bitmap is blitted 1:1 into the Tk canvas, so a figure text of ``font.size`` points is
        ``font.size * dpi / 72`` pixels.  The DPI is chosen so that this is ``_TEXT_TO_TREE_RATIO`` times the
        pixel em of the plot tree's font: the figure layout is calibrated in inches at fixed point sizes, so
        only the DPI changes and the whole figure scales with the GUI text.

        Neither ``winfo_fpixels('1i')`` nor the OS system DPI is a reliable reference: the X server can report
        a DPI (e.g. 208 on a 4K panel) different from the desktop's ``Xft.dpi``, the user's font size setting
        changes the point fonts but not the theme's pixel fonts, and on macOS Tk's logical 72 DPI is not the
        screen's.  The font the user actually reads is the reference that holds on every platform.
        """
        default = float(matplotlib.rcParams.get("figure.dpi", 100))
        em_px = self._reference_font_em_px()
        font_pt = float(matplotlib.rcParams.get("font.size", 10.0) or 10.0)
        if not em_px or em_px <= 0 or font_pt <= 0:
            return default
        return 72.0 * em_px * self._TEXT_TO_TREE_RATIO / font_pt

    def _refresh_system_dpi(self) -> bool:
        """Recompute the figure DPI (the font, theme or screen may have changed); True when it changed."""
        dpi = self._detect_system_dpi()
        if abs(dpi - self._system_dpi) < 1e-6:
            return False
        self._system_dpi = dpi
        return True

    # X11 pixmaps are limited to 32767 px per side (signed 16-bit). At
    # high DPI on tall figures (many subplots × long timeline) we can
    # easily blow past that, causing a BadValue on X_CreatePixmap.
    # Stay safely under the limit.
    _MAX_PIXMAP_PX = 32000

    def _apply_system_dpi(self, fig: Figure) -> None:
        """Set the figure DPI to the system DPI, capped to keep the
        rendered pixmap under X11's 32767-px-per-side limit.

        Rescales rendering so point-sized fonts appear at correct
        physical size on high-DPI screens. For oversized figures
        (typically many-subplot single-scenario plots with a long
        timeline) the DPI is reduced just enough to avoid the X
        server's BadValue on CreatePixmap.
        """
        if not self._system_dpi or getattr(fig, "_flextool_native_pixels", False):
            # A PNG figure keeps the DPI it was built with: it shows the image 1:1.
            return
        target_dpi = float(self._system_dpi)
        try:
            w_in, h_in = fig.get_size_inches()
        except Exception:
            w_in = h_in = 0.0
        # Floor first for legibility, then cap by the pixmap limit — the
        # cap must win, since exceeding it crashes the X server with
        # BadValue on X_CreatePixmap, while sub-50-DPI is merely fuzzy.
        target_dpi = max(50.0, target_dpi)
        if w_in and w_in * target_dpi > self._MAX_PIXMAP_PX:
            target_dpi = self._MAX_PIXMAP_PX / w_in
        if h_in and h_in * target_dpi > self._MAX_PIXMAP_PX:
            target_dpi = self._MAX_PIXMAP_PX / h_in
        if fig.get_dpi() != target_dpi:
            fig.set_dpi(target_dpi)

    def _pointer_inside(self, event: tk.Event) -> bool:
        """Whether the wheel event happened over the plot: the ``bind_all``
        handlers see every wheel event of the application while they are
        installed (a missed ``<Leave>`` leaves them on), so a scroll in
        another window (the AI chat's transcript) must not move the plot."""
        try:
            under = self.winfo_containing(event.x_root, event.y_root)
        except (tk.TclError, KeyError):
            return False
        if under is None:
            return False
        own = str(self._scroll_canvas)
        path = str(under)
        return path == own or path.startswith(own + ".")

    def _on_mousewheel(self, event: tk.Event) -> None:
        # Linux uses Button-4/5, Windows/Mac uses MouseWheel.
        # Skip scrolling when the content already fits the viewport —
        # otherwise the figure visibly drifts under the wheel even
        # though no scrollbar is shown.
        if not self._pointer_inside(event):
            return
        try:
            top, bottom = self._scroll_canvas.yview()
        except tk.TclError:
            return
        if top <= 0.0 and bottom >= 1.0:
            return
        num = event.num if isinstance(event.num, int) else 0
        delta = event.delta if isinstance(event.delta, int) else 0
        units = wheel_units(num, delta, _windowing_system(self))
        if units:
            self._scroll_canvas.yview_scroll(units, "units")

    # ------------------------------------------------------------------
    # Resize handling (replaces matplotlib's <Configure> handler)
    # ------------------------------------------------------------------

    def _on_frame_configure(self, event: tk.Event) -> None:
        """Handle real geometry changes with debouncing.

        Schedules a single redraw after 50ms of no further resize events,
        so dragging a window edge doesn't trigger dozens of redraws.
        """
        if self._resize_pending is not None:
            self.after_cancel(self._resize_pending)
        self._resize_pending = self.after(50, self._do_resize)

    def _do_resize(self) -> None:
        """Re-render figure at natural size and update scrollbars."""
        self._resize_pending = None
        w = self._scroll_canvas.winfo_width()
        h = self._scroll_canvas.winfo_height()
        if w < 2 or h < 2:
            return
        self._refresh_system_dpi()
        self._apply_system_dpi(self._figure)
        self._size_and_draw()
        # Invalidate PNG cache if the size changed significantly
        old_w, old_h = self._last_widget_size
        if abs(w - old_w) > 4 or abs(h - old_h) > 4:
            self._cache.clear()
            self._last_widget_size = (w, h)
            if self.on_size_changed is not None:
                self.on_size_changed()

    def _fit_toolbar_font(self) -> None:
        from flextool.gui.ui_metrics import font_size

        font = getattr(self._toolbar, "_label_font", None)
        if font is not None:
            try:
                font.configure(size=font_size(self, 10))
            except tk.TclError:
                pass

    def available_size_in(self) -> tuple[float, float] | None:
        """The ``(width, height)`` of the plot area in inches at the DPI the next figure is drawn at (what it may
        take without scroll bars), or ``None`` before the area is laid out.  Measured as if both scroll bars showed:
        a figure larger than the area in one direction gets one, which narrows the area in the other without a
        resize event."""
        w = self._scroll_canvas.winfo_width()
        h = self._scroll_canvas.winfo_height()
        if w < 2 or h < 2:
            return None
        if not self._vscroll.winfo_ismapped():
            w -= self._vscroll.winfo_reqwidth()
        if not self._hscroll.winfo_ismapped():
            h -= self._hscroll.winfo_reqheight()
        dpi = self._detect_system_dpi()
        if dpi <= 0:
            return None
        return max(w, 1) / dpi, max(h, 1) / dpi

    def _size_and_draw(self) -> None:
        """Set the figure to its natural pixel size, update scroll region, draw."""
        self._label_hitmap = None  # tick-label geometry changes on redraw
        self._hide_label_tooltip()
        dpi = self._figure.get_dpi() or 100
        nat_w, nat_h = self._natural_size_inches
        self._figure.set_size_inches(nat_w, nat_h, forward=False)
        fig_w = int(nat_w * dpi)
        fig_h = int(nat_h * dpi)

        try:
            # Resize the matplotlib widget and its internal PhotoImage
            self._orig_tk_configure(width=fig_w, height=fig_h)
            self._canvas._tkcanvas.delete(self._canvas._tkcanvas_image_region)
            self._canvas._tkphoto.configure(width=fig_w, height=fig_h)
            self._canvas._tkcanvas_image_region = (
                self._canvas._tkcanvas.create_image(
                    0, 0, anchor="nw", image=self._canvas._tkphoto,
                )
            )
            self._scroll_canvas.configure(scrollregion=(0, 0, fig_w, fig_h))
        except (AttributeError, tk.TclError):
            pass

        # Reset the toolbar's nav stack for the new figure
        self._toolbar.update()
        self._cancel_pending_draws()
        self._canvas.draw()
        self._cancel_pending_draws()

        # Show/hide scrollbars based on whether content exceeds viewport
        w = self._scroll_canvas.winfo_width()
        h = self._scroll_canvas.winfo_height()
        self._vscroll.grid() if fig_h > h else self._vscroll.grid_remove()
        self._hscroll.grid() if fig_w > w else self._hscroll.grid_remove()

        # Scroll to top-left
        self._scroll_canvas.xview_moveto(0)
        self._scroll_canvas.yview_moveto(0)

    # ------------------------------------------------------------------
    # Figure display
    # ------------------------------------------------------------------

    def display_figure(self, fig: Figure) -> None:
        """Display a matplotlib Figure at its natural size.

        Scrollbars appear when the figure exceeds the visible area.
        Only one ``draw()`` call is made — no jitter, no redundant renders.
        """
        if fig is self._figure:
            self._canvas.draw()
            return

        fig.set_facecolor(_BG)
        # Remember the figure's designed size for resize handling
        self._natural_size_inches = tuple(fig.get_size_inches())
        # Render at the DPI that sizes the plot text to the GUI text
        self._refresh_system_dpi()
        self._apply_system_dpi(fig)

        self._figure = fig
        self._canvas.figure = fig
        fig.set_canvas(self._canvas)

        self._size_and_draw()

    def _cancel_pending_draws(self) -> None:
        """Cancel any ``after_idle(draw)`` scheduled by ``draw_idle()``."""
        idle_id = getattr(self._canvas, "_idle_draw_id", None)
        if idle_id is not None:
            self._canvas_widget.after_cancel(idle_id)
            self._canvas._idle_draw_id = None

    def display_png(self, png_path: Path) -> None:
        """Load and display a PNG file at its natural resolution.

        Uses the cache — switching back to a previously viewed PNG is
        instant.  If the image is larger than the canvas it is scaled
        down (keeping aspect ratio); otherwise shown at 1:1 pixels.
        """
        cache_key = ("png", str(png_path))

        cached = self._cache.get(cache_key)
        if cached is not None:
            self.display_figure(cached)
            return

        try:
            img = mpimage.imread(str(png_path))
        except Exception:
            logger.exception("Failed to load PNG: %s", png_path)
            self.show_message(f"Failed to load image:\n{png_path.name}")
            return

        img_h, img_w = img.shape[:2]

        w_px = self._scroll_canvas.winfo_width()
        h_px = self._scroll_canvas.winfo_height()
        widget_w = max(w_px, 100)
        widget_h = max(h_px, 100)
        self._last_widget_size = (widget_w, widget_h)

        # Display at natural size — scrollbars appear if needed
        disp_w = img_w
        disp_h = img_h

        # Place the image at top-left inside a figure sized to the image:
        # the same DPI for the size and the rendering shows it 1:1, and
        # the figure is marked so a later DPI change leaves it alone.
        dpi = float(self._system_dpi or 100)
        fig = Figure(figsize=(disp_w / dpi, disp_h / dpi), dpi=dpi)
        fig._flextool_native_pixels = True  # type: ignore[attr-defined]
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img, interpolation="nearest")
        ax.set_axis_off()

        self._cache.put(cache_key, fig)
        self.display_figure(fig)

    def show_message(self, text: str) -> None:
        """Display a text message (e.g., 'No data available'), as wide as the plot area and wrapped to it, so a long
        sentence is read whole."""
        area = self.available_size_in()
        fig = Figure(figsize=area) if area is not None else Figure()
        ax = fig.add_axes((0, 0, 1, 1))
        ax.text(
            0.5, 0.5, text,
            transform=ax.transAxes,
            ha="center", va="center", multialignment="center",
            fontsize=14, color="grey", wrap=True,
        )
        ax.set_axis_off()
        self.display_figure(fig)

    # ------------------------------------------------------------------
    # Downsampling for time series
    # ------------------------------------------------------------------

    def display_timeseries_figure(
        self, fig: Figure, n_out: int = 3000
    ) -> None:
        """Display a time-series Figure with downsampling support."""
        self._raw_line_data = {}
        self._n_out = n_out

        for ax_idx, ax in enumerate(fig.axes):
            for line_idx, line in enumerate(ax.get_lines()):
                x_full = np.asarray(line.get_xdata(), dtype=np.float64)
                y_full = np.asarray(line.get_ydata(), dtype=np.float64)
                self._raw_line_data[(ax_idx, line_idx)] = (x_full, y_full)

                x_ds, y_ds = downsample_for_display(x_full, y_full, n_out)
                line.set_xdata(x_ds)
                line.set_ydata(y_ds)

            ax.callbacks.connect("xlim_changed", self._on_xlim_changed)

        self.display_figure(fig)

    def _on_xlim_changed(self, ax) -> None:  # type: ignore[override]
        """Re-downsample visible data when the user zooms or pans."""
        if not self._raw_line_data:
            return

        try:
            ax_idx = list(self._figure.axes).index(ax)
        except ValueError:
            return

        lo, hi = ax.get_xlim()

        for line_idx, line in enumerate(ax.get_lines()):
            key = (ax_idx, line_idx)
            if key not in self._raw_line_data:
                continue
            x_full, y_full = self._raw_line_data[key]

            mask = (x_full >= lo) & (x_full <= hi)
            x_vis = x_full[mask]
            y_vis = y_full[mask]

            if len(x_vis) == 0:
                continue

            x_ds, y_ds = downsample_for_display(x_vis, y_vis, self._n_out)
            line.set_xdata(x_ds)
            line.set_ydata(y_ds)

        self._canvas.draw_idle()

    # ------------------------------------------------------------------
    # Full-name hover tooltip for middle-truncated bar tick labels
    # ------------------------------------------------------------------

    def _build_label_hitmap(self) -> list[tuple[object, str]]:
        """Collect display-space bboxes of *truncated* tick labels + full text.

        Only labels whose drawn text differs from the stashed full text are
        included, so plots without truncation produce an empty hitmap (and
        never show a tooltip).
        """
        hitmap: list[tuple[object, str]] = []
        try:
            renderer = self._canvas.get_renderer()
        except Exception:
            return hitmap
        for ax in self._figure.axes:
            full = getattr(ax, "_flextool_bar_labels_full", None)
            if not full:
                continue
            orient = getattr(ax, "_flextool_bar_orientation", "horizontal")
            ticklabels = (ax.get_yticklabels() if orient == "horizontal"
                          else ax.get_xticklabels())
            for i, artist in enumerate(ticklabels):
                if i >= len(full):
                    break
                if artist.get_text() == full[i]:
                    continue  # not truncated → nothing to reveal
                try:
                    bbox = artist.get_window_extent(renderer)
                except Exception:
                    continue
                hitmap.append((bbox, full[i]))
        return hitmap

    def _on_motion_tooltip(self, event) -> None:
        """Show the full label while hovering a truncated tick label."""
        if event is None or event.x is None or event.y is None:
            self._hide_label_tooltip()
            return
        if self._label_hitmap is None:
            self._label_hitmap = self._build_label_hitmap()
        for bbox, full_text in self._label_hitmap:
            try:
                hit = bool(bbox.contains(event.x, event.y))
            except Exception:
                hit = False
            if hit:
                self._show_label_tooltip(full_text)
                return
        self._hide_label_tooltip()

    def _show_label_tooltip(self, text: str) -> None:
        if self._tooltip_win is None:
            self._tooltip_win = tk.Toplevel(self)
            self._tooltip_win.wm_overrideredirect(True)
            try:
                self._tooltip_win.attributes("-topmost", True)
            except tk.TclError:
                pass
            self._tooltip_label = tk.Label(
                self._tooltip_win, justify="left", background="#ffffe0",
                relief="solid", borderwidth=1, font="TkTooltipFont",
            )
            self._tooltip_label.pack()
        if self._tooltip_label.cget("text") != text:
            self._tooltip_label.configure(text=text)
        x = self.winfo_pointerx() + 14
        y = self.winfo_pointery() + 12
        self._tooltip_win.wm_geometry(f"+{x}+{y}")
        self._tooltip_win.deiconify()

    def _hide_label_tooltip(self) -> None:
        if self._tooltip_win is not None:
            try:
                self._tooltip_win.withdraw()
            except tk.TclError:
                pass

    def cleanup(self) -> None:
        """Release matplotlib resources held by this canvas."""
        self._raw_line_data.clear()
        self._cache.clear()
        self._label_hitmap = None
        if self._tooltip_win is not None:
            try:
                self._tooltip_win.destroy()
            except tk.TclError:
                pass
            self._tooltip_win = None
            self._tooltip_label = None

    def clear(self) -> None:
        """Clear the display."""
        self._raw_line_data = {}
        self._figure.clear()
        self._canvas.draw_idle()
