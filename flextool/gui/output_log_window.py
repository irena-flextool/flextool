"""Non-modal window that shows a run's log (the Executed scenarios list's run log)."""

from __future__ import annotations

import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

from flextool._safe_text import printable


class OutputLogWindow(tk.Toplevel):
    """Non-modal window that displays lines of text (read only: copy with Ctrl+C) and a **Close** button."""

    def __init__(self, parent: tk.Misc, title: str) -> None:
        super().__init__(parent)
        self.title(title)
        self.transient(parent)

        # ── Font metrics ─────────────────────────────────────────
        mono_font = tkfont.nametofont("TkFixedFont")
        default_font = tkfont.nametofont("TkDefaultFont")
        cw = default_font.measure("0")
        lh = default_font.metrics("linespace")

        # ── Window sizing: 140 characters wide and the work area's height, beside the main window when it fits
        # there, else at the right edge; never larger than the screen.
        from flextool.gui.ui_metrics import fit_to_screen, work_area
        fit_to_screen(self, cw * 140, work_area(parent)[3], near=parent, beside=True)
        self.minsize(cw * 50, lh * 10)

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        # ── Text widget ─────────────────────────────────────────
        text_frame = ttk.Frame(self)
        text_frame.grid(row=0, column=0, sticky="nsew", padx=8, pady=(8, 4))
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)

        self._text = tk.Text(text_frame, wrap="word", font=mono_font)
        self._text.grid(row=0, column=0, sticky="nsew")
        self._text.bind("<Key>", self._on_key_press)

        vscroll = ttk.Scrollbar(text_frame, orient="vertical", command=self._text.yview)
        self._text.configure(yscrollcommand=vscroll.set)
        vscroll.grid(row=0, column=1, sticky="ns")

        # ── Buttons ──────────────────────────────────────────────
        btn_frame = ttk.Frame(self, padding=(8, 4, 8, 8))
        btn_frame.grid(row=1, column=0, sticky="ew")

        self._close_btn = ttk.Button(
            btn_frame, text="Close", command=self._on_close,
        )
        self._close_btn.pack(side="right")

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── Public API ───────────────────────────────────────────────

    def append_line(self, line: str) -> None:
        """Append a line of text. Must be called from the main thread."""
        if not self.winfo_exists():
            return
        at_bottom = self._text.yview()[1] >= 0.99
        self._text.insert("end", printable(line, keep_newlines=True) + "\n")
        if at_bottom:
            self._text.see("end")

    # ── Event handlers ───────────────────────────────────────────

    def _on_key_press(self, event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Allow Ctrl+C/A but block other input."""
        if event.state & 0x4 and event.keysym in ("c", "C", "a", "A"):
            return None
        return "break"

    def _on_close(self) -> None:
        self.destroy()
