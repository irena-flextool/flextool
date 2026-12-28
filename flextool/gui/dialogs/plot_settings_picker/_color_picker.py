"""The embedded colour editor of the plot settings picker: colour value helpers, the HSV chooser
(:class:`_ColorChooser`) and the modal per-row dialog (:class:`ColorPickerDialog`)."""

from __future__ import annotations

import base64
import colorsys
import struct
import tkinter as tk
import zlib
from collections.abc import Callable
from tkinter import ttk

import numpy as np

from flextool.gui.dialogs._modal_base import ModalGrab, retire_on_destroy


def _to_rgb255(value) -> tuple[int, int, int]:
    """Best-effort parse of a YAML color value to an ``(r, g, b)`` 0..255 tuple.

    Accepts ``#RRGGBB`` hex strings, ``[r, g, b]`` lists (0..1 floats or
    0..255 ints), and matplotlib named colors (e.g. ``crimson``, ``aqua``
    used by the dispatch defaults).  Falls back to a neutral mid-gray for
    anything unparseable so a row always shows a swatch.
    """
    # Hex / list path reuses the canonical plot-side parser (0..1 floats).
    from flextool.plot_outputs.color_template import _parse_color_value

    rgb = _parse_color_value(value)
    if rgb is None and isinstance(value, str):
        # Named colors (matplotlib) — only the dispatch defaults use these.
        try:
            import matplotlib.colors as mcolors

            rgb = mcolors.to_rgb(value.strip())
        except (ValueError, ImportError):
            rgb = None
    if rgb is None:
        return (0x99, 0x99, 0x99)
    return (
        max(0, min(255, round(rgb[0] * 255))),
        max(0, min(255, round(rgb[1] * 255))),
        max(0, min(255, round(rgb[2] * 255))),
    )


def _to_hex(value) -> str:
    """Normalize any YAML color value to a lowercase ``#RRGGBB`` hex string.

    Reuses the same best-effort parser as the swatches so a named color
    (e.g. ``lime``) or an ``[r, g, b]`` list becomes a concrete hex the
    color chooser can seed its initial swatch from.
    """
    return "#%02x%02x%02x" % _to_rgb255(value)


def _photo_from_rgb(arr: np.ndarray) -> tk.PhotoImage:
    """Build a Tk ``PhotoImage`` from an ``(H, W, 3)`` uint8 RGB array.

    Encodes a minimal truecolor PNG (numpy + stdlib ``zlib``/``struct``,
    no Pillow) and hands the base64 to Tk, which reads PNG natively from
    8.6 on.  ~2 ms for a 168x168 square, fast enough for live hue drags.
    """
    h, w, _ = arr.shape
    rows = np.empty((h, 1 + w * 3), "uint8")
    rows[:, 0] = 0  # PNG filter type 0 (none) per scanline
    rows[:, 1:] = np.ascontiguousarray(arr).reshape(h, w * 3)

    def _chunk(typ: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + typ + data
            + struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
        + _chunk(b"IEND", b"")
    )
    return tk.PhotoImage(data=base64.b64encode(png))


def _sv_square_photo(hue: float, size: int) -> tk.PhotoImage:
    """Saturation (x, 0→1) × Value (y, top 1 → bottom 0) square at *hue*."""
    ss = np.linspace(0.0, 1.0, size)[None, :].repeat(size, 0)
    vv = np.linspace(1.0, 0.0, size)[:, None].repeat(size, 1)
    i = int(hue * 6.0) % 6
    f = hue * 6.0 - int(hue * 6.0)
    p = vv * (1.0 - ss)
    q = vv * (1.0 - f * ss)
    t = vv * (1.0 - (1.0 - f) * ss)
    rgb = [
        (vv, t, p), (q, vv, p), (p, vv, t),
        (p, q, vv), (t, p, vv), (vv, p, q),
    ][i]
    arr = (np.stack(rgb, -1) * 255.0 + 0.5).astype("uint8")
    return _photo_from_rgb(arr)


def _hue_bar_photo(width: int, height: int) -> tk.PhotoImage:
    """Vertical full-saturation/value hue ramp (top 0 → bottom 1)."""
    hues = np.linspace(0.0, 1.0, height)
    rgb = np.array([colorsys.hsv_to_rgb(h, 1.0, 1.0) for h in hues])
    arr = (np.repeat(rgb[:, None, :], width, 1) * 255.0 + 0.5).astype("uint8")
    return _photo_from_rgb(arr)


class _ColorChooser(ttk.Frame):
    """An embedded HSV color picker (no OS dialog, no Pillow).

    A saturation/value square + a vertical hue slider (both drag-pickable)
    with a live "new" preview and editable Hex / R,G,B / H,S,V fields.  The
    canonical state is ``(h, s, v)`` floats in ``0..1``; RGB/Hex are derived.

    Callbacks:

    * ``on_change(hex)`` — fired on EVERY change (user or programmatic);
      used by the dialog to mirror a linked negative and update previews.
    * ``on_user_edit()`` — fired only on USER-initiated changes (square /
      slider / entry commit); used by the dialog to break the link when the
      user edits the negative.
    """

    SQ = 168          # square edge (px)
    HUE_W = 18        # hue-bar width (px)

    def __init__(
        self,
        parent: tk.Misc,
        initial_hex: str,
        on_change: Callable[[str], None] | None = None,
        on_user_edit: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_change = on_change
        self._on_user_edit = on_user_edit
        self._sq_img: tk.PhotoImage | None = None
        self._hue_img: tk.PhotoImage | None = None

        r, g, b = (c / 255.0 for c in _to_rgb255(initial_hex))
        self._h, self._s, self._v = colorsys.rgb_to_hsv(r, g, b)

        # ── Square + hue canvases ─────────────────────────────────
        self._sq = tk.Canvas(
            self, width=self.SQ, height=self.SQ, highlightthickness=1,
            highlightbackground="#808080", cursor="crosshair",
        )
        self._sq.grid(row=0, column=0, rowspan=8, sticky="nw")
        self._hue = tk.Canvas(
            self, width=self.HUE_W, height=self.SQ, highlightthickness=1,
            highlightbackground="#808080", cursor="sb_v_double_arrow",
        )
        self._hue.grid(row=0, column=1, rowspan=8, sticky="nw", padx=(6, 10))

        self._sq.bind("<ButtonPress-1>", self._on_square_drag)
        self._sq.bind("<B1-Motion>", self._on_square_drag)
        self._hue.bind("<ButtonPress-1>", self._on_hue_drag)
        self._hue.bind("<B1-Motion>", self._on_hue_drag)

        # ── Fields column ─────────────────────────────────────────
        fields = ttk.Frame(self)
        fields.grid(row=0, column=2, sticky="nw")

        self._preview = tk.Label(
            fields, width=10, height=2, relief="solid", borderwidth=1,
        )
        self._preview.grid(row=0, column=0, columnspan=2, sticky="w",
                           pady=(0, 8))

        self._entries: dict[str, ttk.Entry] = {}

        def _row(rownum: int, label: str, key: str, commit) -> None:
            ttk.Label(fields, text=label).grid(
                row=rownum, column=0, sticky="e", padx=(0, 4), pady=1,
            )
            ent = ttk.Entry(fields, width=10)
            ent.grid(row=rownum, column=1, sticky="w", pady=1)
            ent.bind("<Return>", commit)
            ent.bind("<FocusOut>", commit)
            self._entries[key] = ent

        _row(1, "Hex", "hex", self._commit_hex)
        _row(2, "R", "r", self._commit_rgb)
        _row(3, "G", "g", self._commit_rgb)
        _row(4, "B", "b", self._commit_rgb)
        _row(5, "H°", "h", self._commit_hsv)
        _row(6, "S%", "s", self._commit_hsv)
        _row(7, "V%", "v", self._commit_hsv)

        self._render_hue_bar()
        self._render_square()
        self._sync_all()

    # ── Public API ────────────────────────────────────────────────
    def get_hex(self) -> str:
        r, g, b = colorsys.hsv_to_rgb(self._h, self._s, self._v)
        return "#%02x%02x%02x" % (
            round(r * 255), round(g * 255), round(b * 255),
        )

    def set_hex(self, hex_str: str, *, user: bool = False) -> None:
        """Set the color from a hex string (programmatic mirror by default)."""
        r, g, b = (c / 255.0 for c in _to_rgb255(hex_str))
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        self._apply_hsv(h, s, v, user=user, redraw_square=True)

    # ── Rendering ─────────────────────────────────────────────────
    def _render_square(self) -> None:
        self._sq_img = _sv_square_photo(self._h, self.SQ)
        self._sq.delete("img")
        self._sq.create_image(0, 0, anchor="nw", image=self._sq_img, tags="img")
        self._sq.tag_lower("img")
        self._draw_square_marker()

    def _render_hue_bar(self) -> None:
        self._hue_img = _hue_bar_photo(self.HUE_W, self.SQ)
        self._hue.delete("img")
        self._hue.create_image(0, 0, anchor="nw", image=self._hue_img, tags="img")
        self._hue.tag_lower("img")
        self._draw_hue_marker()

    def _draw_square_marker(self) -> None:
        x = self._s * (self.SQ - 1)
        y = (1.0 - self._v) * (self.SQ - 1)
        self._sq.delete("marker")
        for col, rad in (("#000000", 6), ("#ffffff", 5)):
            self._sq.create_oval(
                x - rad, y - rad, x + rad, y + rad,
                outline=col, width=1, tags="marker",
            )

    def _draw_hue_marker(self) -> None:
        y = self._h * (self.SQ - 1)
        self._hue.delete("marker")
        self._hue.create_rectangle(
            0, y - 2, self.HUE_W, y + 2,
            outline="#000000", width=1, tags="marker",
        )
        self._hue.create_rectangle(
            1, y - 1, self.HUE_W - 1, y + 1,
            outline="#ffffff", width=1, tags="marker",
        )

    def _update_preview(self) -> None:
        self._preview.configure(background=self.get_hex())

    # ── Entry sync (no recursion: set via delete/insert) ──────────
    def _set_entry(self, key: str, text: str) -> None:
        ent = self._entries[key]
        had = str(ent.cget("state"))
        ent.configure(state="normal")
        ent.delete(0, "end")
        ent.insert(0, text)
        ent.configure(state=had)

    def _sync_entries(self) -> None:
        r, g, b = colorsys.hsv_to_rgb(self._h, self._s, self._v)
        self._set_entry("hex", self.get_hex())
        self._set_entry("r", str(round(r * 255)))
        self._set_entry("g", str(round(g * 255)))
        self._set_entry("b", str(round(b * 255)))
        self._set_entry("h", str(round(self._h * 360)))
        self._set_entry("s", str(round(self._s * 100)))
        self._set_entry("v", str(round(self._v * 100)))

    def _sync_all(self) -> None:
        self._draw_square_marker()
        self._draw_hue_marker()
        self._update_preview()
        self._sync_entries()

    # ── Central update ────────────────────────────────────────────
    def _apply_hsv(
        self, h: float, s: float, v: float, *,
        user: bool, redraw_square: bool,
    ) -> None:
        self._h = min(1.0, max(0.0, h))
        self._s = min(1.0, max(0.0, s))
        self._v = min(1.0, max(0.0, v))
        if redraw_square:
            self._render_square()
        self._sync_all()
        if self._on_change is not None:
            self._on_change(self.get_hex())
        if user and self._on_user_edit is not None:
            self._on_user_edit()

    # ── Canvas interaction ────────────────────────────────────────
    def _on_square_drag(self, event: tk.Event) -> None:
        s = min(1.0, max(0.0, event.x / (self.SQ - 1)))
        v = 1.0 - min(1.0, max(0.0, event.y / (self.SQ - 1)))
        self._apply_hsv(self._h, s, v, user=True, redraw_square=False)

    def _on_hue_drag(self, event: tk.Event) -> None:
        h = min(1.0, max(0.0, event.y / (self.SQ - 1)))
        self._apply_hsv(h, self._s, self._v, user=True, redraw_square=True)

    # ── Entry commits ─────────────────────────────────────────────
    def _commit_hex(self, _event=None) -> None:
        raw = self._entries["hex"].get().strip()
        rgb = _parse_hex_or_none(raw)
        if rgb is None:
            self._sync_entries()  # revert invalid text
            return
        h, s, v = colorsys.rgb_to_hsv(*(c / 255.0 for c in rgb))
        self._apply_hsv(h, s, v, user=True, redraw_square=True)

    def _commit_rgb(self, _event=None) -> None:
        try:
            r = _clamp_int(self._entries["r"].get(), 0, 255)
            g = _clamp_int(self._entries["g"].get(), 0, 255)
            b = _clamp_int(self._entries["b"].get(), 0, 255)
        except ValueError:
            self._sync_entries()
            return
        h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        self._apply_hsv(h, s, v, user=True, redraw_square=True)

    def _commit_hsv(self, _event=None) -> None:
        try:
            h = _clamp_int(self._entries["h"].get(), 0, 360) / 360.0
            s = _clamp_int(self._entries["s"].get(), 0, 100) / 100.0
            v = _clamp_int(self._entries["v"].get(), 0, 100) / 100.0
        except ValueError:
            self._sync_entries()
            return
        self._apply_hsv(h, s, v, user=True, redraw_square=True)


def _parse_hex_or_none(text: str) -> tuple[int, int, int] | None:
    """Parse ``#rrggbb`` / ``rrggbb`` to an ``(r, g, b)`` tuple, else None."""
    s = text.strip().lstrip("#")
    if len(s) != 6:
        return None
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        return None


def _clamp_int(text: str, lo: int, hi: int) -> int:
    """Parse *text* to an int clamped to ``[lo, hi]`` (raises on non-int)."""
    return min(hi, max(lo, int(float(text.strip()))))


class ColorPickerDialog(tk.Toplevel):
    """Modal embedded color editor for one row.

    Hosts an embedded :class:`_ColorChooser` (saturation/value square + hue
    slider + numeric fields).  With ``single=False`` (the default, for entity
    rows) it shows TWO choosers side by side — left **positive**, right
    **negative** — under a **"Link negative to positive"** checkbox:

    * **linked** (checked): the negative mirrors the positive (and its value
      is ignored on OK).  Default for a bare ``"#color"`` entry.  The panel
      stays interactive — see below.
    * **unlinked** (unchecked): positive and negative are independent.
      Default for a ``{color, neg_color}`` entry.

    The negative panel is never greyed out: while linked its value has no
    meaning, but the moment the user edits it that is taken as intent to
    separate, so it **auto-breaks the link** (unchecks the box).  Re-checking
    RE-LINKS (``neg := pos``).

    With ``single=True`` (categories / scenarios — one color, no negative)
    only the positive chooser is shown; the negative panel and the link
    checkbox are hidden.

    The result is read from :pyattr:`result` after ``wait_window``:
    ``(pos_hex, neg_hex_or_None)`` on OK (``neg_hex`` is ``None`` when single
    or linked, else the explicit negative), or ``None`` on Cancel.
    """

    def __init__(
        self,
        parent: tk.Misc,
        name: str,
        pos_hex: str,
        neg_hex: str,
        linked: bool,
        *,
        single: bool = False,
    ) -> None:
        super().__init__(parent)
        retire_on_destroy(self)  # its Tk variables, on the Tk thread
        self.title(f"Color — {name}")
        self.transient(parent)
        self.resizable(False, False)

        self._single = single
        self._linked = tk.BooleanVar(value=True if single else linked)
        self.result: tuple[str, str | None] | None = None

        body = ttk.Frame(self, padding=12)
        body.grid(row=0, column=0, sticky="nsew")

        if not single:
            ttk.Checkbutton(
                body,
                text="Link negative to positive",
                variable=self._linked,
                command=self._on_link_toggle,
            ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

        panels = ttk.Frame(body)
        panels.grid(row=1, column=0, columnspan=2, sticky="nw")

        pos_panel = ttk.Frame(panels)
        pos_panel.grid(row=0, column=0, sticky="nw")
        if not single:
            ttk.Label(pos_panel, text="Positive").grid(
                row=0, column=0, sticky="w", pady=(0, 2),
            )
        self._pos_chooser = _ColorChooser(
            pos_panel, _to_hex(pos_hex), on_change=self._on_pos_change,
        )
        self._pos_chooser.grid(row=1, column=0, sticky="nw")

        self._neg_chooser: _ColorChooser | None = None
        if not single:
            neg_panel = ttk.Frame(panels)
            neg_panel.grid(row=0, column=1, sticky="nw", padx=(16, 0))
            ttk.Label(neg_panel, text="Negative").grid(
                row=0, column=0, sticky="w", pady=(0, 2),
            )
            self._neg_chooser = _ColorChooser(
                neg_panel, _to_hex(neg_hex),
                on_user_edit=self._on_neg_user_edit,
            )
            self._neg_chooser.grid(row=1, column=0, sticky="nw")

        # OK / Cancel.
        btns = ttk.Frame(self, padding=(12, 0, 12, 12))
        btns.grid(row=1, column=0, sticky="ew")
        ttk.Button(btns, text="Cancel", command=self._on_cancel).pack(
            side="right", padx=(5, 0),
        )
        self._ok_button = ttk.Button(
            btns, text="OK", command=self._on_ok, default="active",
        )
        self._ok_button.pack(side="right")

        if not single:
            self._apply_link_state()

        self.bind("<Return>", lambda _e: self._on_ok())
        self.bind("<Escape>", lambda _e: self._on_cancel())
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)
        from flextool.gui.ui_metrics import fit_to_screen
        fit_to_screen(self, near=parent)    # centred on the parent, inside the screen
        # The modal grab once the window is mapped, then the keyboard focus on OK (the Enter target).
        self._grab = ModalGrab(self, focus=lambda: self._ok_button)
        self._grab.start()

    # ── Link logic ────────────────────────────────────────────────
    def _on_pos_change(self, hex_str: str) -> None:
        """Mirror the positive onto a linked negative (programmatic)."""
        if (
            not self._single
            and self._linked.get()
            and self._neg_chooser is not None
        ):
            self._neg_chooser.set_hex(hex_str, user=False)

    def _on_neg_user_edit(self) -> None:
        """A user edit to the negative separates the two colors → unlink."""
        if self._linked.get():
            self._linked.set(False)
            self._apply_link_state()

    def _on_link_toggle(self) -> None:
        """Checkbox toggled: re-check mirrors neg:=pos; uncheck frees neg."""
        self._apply_link_state()

    def _apply_link_state(self) -> None:
        """When linked, mirror the negative onto the positive.

        The negative panel stays interactive even while linked: its value
        is simply ignored on OK (linked → neg is None), and the moment the
        user touches it the link auto-breaks (see ``_on_neg_user_edit``).
        """
        if self._neg_chooser is None:
            return
        if self._linked.get():
            self._neg_chooser.set_hex(
                self._pos_chooser.get_hex(), user=False,
            )

    # ── Result ────────────────────────────────────────────────────
    def _on_ok(self) -> None:
        pos = self._pos_chooser.get_hex()
        if self._single or self._linked.get() or self._neg_chooser is None:
            self.result = (pos, None)
        else:
            self.result = (pos, self._neg_chooser.get_hex())
        self.destroy()

    def _on_cancel(self) -> None:
        self.result = None
        self.destroy()
