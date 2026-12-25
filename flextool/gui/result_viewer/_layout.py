"""Layout: the left column (scenario list, comparison tree, plot tree, variant grid), the right column (control bar,
plot area) and the saved sash positions.

A mixin of :class:`flextool.gui.result_viewer.ResultViewer`.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from flextool.gui.check_tree import CheckTreeController
from flextool.gui.plot_canvas import PlotCanvas
from flextool.gui.row_colours import style_font
from flextool.gui.ui_metrics import PLOT_TREE_STYLE, italic_font
from flextool.gui.result_viewer._helpers import _DISPATCH_VIEWS


class LayoutMixin:
    """The result viewer's widget layout."""

    # ------------------------------------------------------------------
    # Layout builders
    # ------------------------------------------------------------------

    def _build_left_column(self) -> None:
        """Build the left column: scenario listbox + plot tree."""
        left = ttk.Frame(self._paned, padding=5)
        # The default width is set once the window is laid out
        # (_restore_sash_position: a share of the window, not this request).
        left.configure(width=self._char_width * 40)
        self._paned.add(left, weight=0)

        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)

        # Vertical PanedWindow so user can resize Scenarios vs Plots
        self._left_paned = ttk.PanedWindow(left, orient="vertical")
        self._left_paned.grid(row=0, column=0, sticky="nsew")

        # ── Scenario listbox ─────────────────────────────────────────
        from flextool.gui.hover_tooltip import attach_tooltip
        # Use the named-font string so size changes via _set_font_size
        # reach the label live.
        _lf_font = "TkDefaultFont"
        scen_label = ttk.Label(left, text=" Scenarios [S] ", font=_lf_font)
        scen_frame = ttk.LabelFrame(self._left_paned, labelwidget=scen_label, padding=5)
        attach_tooltip(scen_label, (
            "Scenarios available in the chosen results.\n"
            "\n"
            "  \u2022 S \u2014 focus this list\n"
            "  \u2022 \u2191\u2193 \u2014 navigate scenarios"
        ))
        self._left_paned.add(scen_frame, weight=0)
        scen_frame.columnconfigure(0, weight=1)
        scen_frame.rowconfigure(0, weight=1)

        self._scenario_listbox = tk.Listbox(
            scen_frame,
            selectmode="browse",
            height=8,
            exportselection=False,
        )
        self._scenario_listbox.grid(row=0, column=0, sticky="nsew")

        scen_scroll = ttk.Scrollbar(
            scen_frame, orient="vertical", command=self._scenario_listbox.yview
        )
        scen_scroll.grid(row=0, column=1, sticky="ns")
        self._scenario_listbox.configure(yscrollcommand=scen_scroll.set)

        self._scenario_listbox.bind("<<ListboxSelect>>", self._on_scenario_selected)

        # The note under the list: the shown result's input file changed after its run (``_update_run_note``), in
        # italic as that run's row in Executed scenarios.
        self._run_note = ttk.Label(scen_frame, text="", justify="left",
                                   font=italic_font(scen_frame, style_font(scen_frame, "TLabel")))
        self._run_note.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self._run_note.grid_remove()
        scen_frame.bind("<Configure>", lambda e: self._run_note.configure(wraplength=max(e.width - 12, 50)),
                        add="+")

        # ── Comparison scenarios tree (hidden by default) ────────────
        # A ttk.Treeview with a check column + name column replaces the
        # former list of ttk.Checkbuttons so the user gets the familiar
        # multi-select pattern: click / Shift+Click / Ctrl+Click select
        # rows, Space smart-toggles check on the whole selection,
        # Ctrl-A selects every row.
        comp_outer = ttk.Frame(scen_frame)
        comp_outer.grid(row=0, column=0, columnspan=2, sticky="nsew")
        comp_outer.columnconfigure(0, weight=1)
        comp_outer.rowconfigure(0, weight=1)
        comp_outer.grid_remove()  # hidden initially
        self._comp_outer_frame = comp_outer

        self._comp_tree = ttk.Treeview(
            comp_outer,
            columns=("check", "name"),
            show="headings",
            selectmode="extended",
        )
        self._comp_tree.heading("check", text="")
        self._comp_tree.heading("name", text="Scenario")
        _cw = self._char_width
        self._comp_tree.column("check", width=int(_cw * 3.45), minwidth=int(_cw * 3.45), stretch=False)
        self._comp_tree.column("name", width=_cw * 20, minwidth=_cw * 12, stretch=True)
        self._comp_tree.grid(row=0, column=0, sticky="nsew")

        comp_scroll = ttk.Scrollbar(
            comp_outer, orient="vertical", command=self._comp_tree.yview,
        )
        comp_scroll.grid(row=0, column=1, sticky="ns")
        self._comp_tree.configure(yscrollcommand=comp_scroll.set)

        self._comp_tree.bind("<Control-a>", self._on_comp_tree_ctrl_a)
        self._comp_tree.bind("<Control-A>", self._on_comp_tree_ctrl_a)
        self._comp_tree.bind("<Alt-Up>", self._on_comp_tree_alt_up)
        self._comp_tree.bind("<Alt-Down>", self._on_comp_tree_alt_down)
        self._comp_check_ctrl = CheckTreeController(
            self._comp_tree,
            check_column="check",
            on_toggle=self._on_comp_tree_toggled,
        )
        from flextool.gui.tree_reorder import DragReorderController
        self._comp_drag = DragReorderController(
            self._comp_tree,
            check_column="check",
            on_reorder=self._on_comp_tree_reordered,
        )
        attach_tooltip(
            self._comp_tree, "Drag to reorder, or Alt+Up/Down",
        )

        # ── Plot tree + variant canvas ───────────────────────────────
        plots_label = ttk.Label(left, text=" Plots [P] ", font=_lf_font)
        tree_frame = ttk.LabelFrame(self._left_paned, labelwidget=plots_label, padding=5)
        attach_tooltip(plots_label, (
            "Available plots (plots without data greyed out).\n"
            "\n"
            "  \u2022 P \u2014 focus this list\n"
            "  \u2022 \u2191\u2193\u2190\u2192 \u2014 navigate plots\n"
            "  \u2022 PgUp/PgDn \u2014 prev/next file"
        ))
        self._left_paned.add(tree_frame, weight=1)
        tree_frame.columnconfigure(0, weight=1)
        # column 1 = variant canvas (fixed width, set later)
        # column 2 = scrollbar (fixed width)
        tree_frame.rowconfigure(0, weight=1)

        # Use a per-widget style so the variant-canvas focus dance below
        # (which hides this tree's selection while the canvas has focus)
        # doesn't bleed into the global "Treeview" style and disturb the
        # main window's input_sources / available / executed / jobs
        # selection rendering.
        self._plot_tree = ttk.Treeview(
            tree_frame,
            show="tree",
            selectmode="browse",
            style=PLOT_TREE_STYLE,
        )
        self._plot_tree.grid(row=0, column=0, sticky="nsew")

        # Variant canvas — sits to the right of the tree, shares the scrollbar
        self._variant_canvas = tk.Canvas(
            tree_frame, width=0, highlightthickness=0,
        )
        self._variant_canvas.grid(row=0, column=1, sticky="ns")
        self._variant_canvas.configure(takefocus=True)

        # Shared vertical scrollbar
        tree_scroll = ttk.Scrollbar(tree_frame, orient="vertical")
        tree_scroll.grid(row=0, column=2, sticky="ns")

        def _tree_yscroll(*args):
            tree_scroll.set(*args)
            self._schedule_variant_redraw()

        tree_scroll.configure(command=self._plot_tree.yview)
        self._plot_tree.configure(yscrollcommand=_tree_yscroll)

        # Pending redraw id (to coalesce rapid scroll events)
        self._variant_redraw_id: str | None = None

        self._plot_tree.bind("<<TreeviewSelect>>", self._on_tree_selected)
        self._plot_tree.bind("<Motion>", self._on_tree_motion)
        self._plot_tree.bind("<Leave>", self._hide_tooltip)
        self._plot_tree.bind("<Up>", self._on_tree_key_up)
        self._plot_tree.bind("<Down>", self._on_tree_key_down)
        self._plot_tree.bind("<<TreeviewOpen>>", lambda e: self._schedule_variant_redraw())
        self._plot_tree.bind("<<TreeviewClose>>", lambda e: self._schedule_variant_redraw())
        self._plot_tree.bind("<Configure>", lambda e: self._schedule_variant_redraw())

        # Canvas click and keyboard bindings
        self._variant_canvas.bind("<Button-1>", self._on_variant_canvas_click)
        self._variant_canvas.bind("<Motion>", self._on_variant_grid_motion)
        self._variant_canvas.bind("<Leave>", self._hide_tooltip)
        self._variant_canvas.bind("<FocusIn>", self._on_canvas_focus_in)
        self._variant_canvas.bind("<FocusOut>", lambda e: self._redraw_variant_grid())
        self._variant_canvas.bind("<Left>", self._on_variant_left)
        self._variant_canvas.bind("<Right>", self._on_variant_right)
        self._variant_canvas.bind("<Up>", self._on_variant_key_up)
        self._variant_canvas.bind("<Down>", self._on_variant_key_down)
        self._variant_canvas.bind("<Tab>", self._focus_scenario_listbox)

        # Tree focus management
        self._plot_tree.bind("<FocusIn>", self._on_tree_focus_in)

        # Tree Right arrow → move focus to variant canvas
        self._plot_tree.bind("<Right>", self._on_tree_key_right)
        self._plot_tree.bind("<Left>", self._on_tree_key_left)

    def _build_right_column(self) -> None:
        """Build the right column: compact control bar + plot area."""
        right = ttk.Frame(self._paned, padding=5)
        self._paned.add(right, weight=1)

        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)  # plot area gets all extra space

        # ── Combined control frame ───────────────────────────────────
        self._control_frame = ttk.Frame(right, padding=(5, 2))
        self._control_frame.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        self._control_frame.columnconfigure(2, weight=1)  # time frame fills remaining

        # Col 0: File navigation (Prev on top, Next on bottom)
        file_nav_frame = ttk.Frame(self._control_frame)
        file_nav_frame.grid(row=0, column=0, rowspan=2, sticky="ns", padx=(0, 5))

        self._prev_file_btn = ttk.Button(
            file_nav_frame, text="\u25c0 Prev", width=6,
            command=self._on_prev_file,
        )
        self._prev_file_btn.pack(side="top", pady=(0, 1))

        self._file_label = ttk.Label(file_nav_frame, text="File 1/1", anchor="center")
        self._file_label.pack(side="top", pady=1)

        self._next_file_btn = ttk.Button(
            file_nav_frame, text="Next \u25b6", width=6,
            command=self._on_next_file,
        )
        self._next_file_btn.pack(side="top", pady=(1, 0))

        self._update_file_nav()

        # Col 1: Mode radio buttons (stacked vertically)
        mode_frame = ttk.Frame(self._control_frame)
        mode_frame.grid(row=0, column=1, rowspan=2, sticky="ns", padx=(0, 10))

        for text, value in [("Single", "single"), ("Comparison", "comparison"), ("Dispatch", "dispatch"), ("Network", "network")]:
            rb = ttk.Radiobutton(
                mode_frame, text=text, variable=self._mode, value=value,
                command=self._on_mode_changed,
            )
            rb.pack(side="top", anchor="w")

        # Col 2: Start slider + Duration spinbox (stacked, slider fills width)
        time_frame = ttk.Frame(self._control_frame)
        time_frame.grid(row=0, column=2, rowspan=2, sticky="nsew", padx=(0, 10))
        time_frame.columnconfigure(1, weight=1)

        ttk.Label(time_frame, text="Start").grid(row=0, column=0, sticky="w", padx=(0, 5))
        self._start_var = tk.IntVar(value=self._settings.single_plot_settings.start_time)
        self._start_scale = ttk.Scale(
            time_frame, from_=0, to=8760, orient="horizontal",
            variable=self._start_var,
        )
        self._start_scale.grid(row=0, column=1, sticky="ew")

        ttk.Label(time_frame, text="Duration").grid(row=1, column=0, sticky="w", padx=(0, 5))
        self._duration_steps = (1, 2, 3, 4, 6, 12, 24, 72, 168, 240, 336, 504, 672, 1344, 2688, 5376, 8760)
        self._duration_var = tk.IntVar(value=self._settings.single_plot_settings.duration or 168)
        self._duration_spin = ttk.Spinbox(
            time_frame, values=self._duration_steps,
            textvariable=self._duration_var, width=6,
        )
        self._duration_spin.grid(row=1, column=1, sticky="w")
        # Enter ends the edit: the focus goes back to the Plots list, so the next arrow key or S is the viewer's.
        for widget in (self._duration_spin, self._start_scale):
            for sequence in ("<Return>", "<KP_Enter>"):
                widget.bind(sequence, self._focus_plot_tree)

        button_row = self._build_colors_and_view_row(time_frame)
        button_row.grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))
        if self._mode.get() != "dispatch":
            self._dispatch_view_combo.grid_remove()

        # Bind changes to trigger replot
        self._start_var.trace_add("write", self._on_time_range_changed)
        self._duration_var.trace_add("write", self._on_time_range_changed)

        # ── Plot canvas ──────────────────────────────────────────────
        self._plot_canvas = PlotCanvas(right)
        self._plot_canvas.on_size_changed = self._on_plot_size_changed
        #: How the figure on screen fits the plot area: ``(plan, paged plan, page, fit_area.AreaFit)`` of a plan figure,
        #: ``("step", configured size, dispatch_plots.StepPlotLayout)`` of a dispatch / ramp-envelope figure,
        #: ``("histogram", periods, pages, page, figure size)`` of a ramp frequency figure.  A resize that changes what
        #: fits replots it (fit_area.page_to_area / fit_to_area, dispatch_plots.step_plot_layout,
        #: ramp_plots.ramp_histogram_pages / ramp_histogram_size).
        self._fit_state: tuple | None = None
        #: The left column's default width when no position was saved (_restore_sash_position), else None.
        self._default_left_px: int | None = None
        self._plot_canvas._cache.max_gb = self._viewer_settings.cache_gb
        self._plot_canvas.grid(row=1, column=0, sticky="nsew")
        self._plot_canvas.show_message("Select a plot to display")

    def _build_colors_and_view_row(self, parent) -> ttk.Frame:
        """The row of the "Colors, order..." button and the dispatch view selector (Dispatch mode only), side
        by side in their own frame and grid columns so they never overlap; the caller places the frame."""
        row = ttk.Frame(parent)
        self._change_colors_btn = ttk.Button(
            row, text="Colors, order...", command=self._on_change_colors,
        )
        self._change_colors_btn.grid(row=0, column=0, sticky="w")
        # Dispatch mode only: what the selected node / nodeGroup shows.
        self._dispatch_view = tk.StringVar(row, value=_DISPATCH_VIEWS[0])
        self._dispatch_view_combo = ttk.Combobox(
            row, textvariable=self._dispatch_view, values=_DISPATCH_VIEWS,
            state="readonly", width=15,
        )
        self._dispatch_view_combo.grid(row=0, column=1, sticky="w", padx=(8, 0))
        self._dispatch_view_combo.bind("<<ComboboxSelected>>", self._on_dispatch_view_changed)
        return row

    def _restore_sash_position(self) -> None:
        """Restore saved sash positions after the window is laid out.

        Without a saved position the left column gets
        :func:`~flextool.gui.ui_metrics.default_left_pane_px` of the width.
        Clamps each saved pixel value to the current pane so a position
        captured at a different DPI / screen size cannot collapse one
        side to zero.
        """
        from flextool.gui.ui_metrics import clamp_sash, default_left_pane_px, rescale_pixels
        try:
            self.update_idletasks()
            paned_total = self._paned.winfo_width()
            target = clamp_sash(
                rescale_pixels(
                    self._viewer_settings.left_pane_width,
                    self._viewer_settings.layout_cw,
                    self._char_width,
                ),
                paned_total,
                min_px=self._char_width * 20,
            )
            if target <= 0:
                # Nothing saved: a share of the width, not what the trees ask for.
                target = default_left_pane_px(paned_total, self._char_width)
                self._default_left_px = target
            if target > 0:
                self._paned.sashpos(0, target)
        except (tk.TclError, IndexError):
            pass
        try:
            left_paned_total = self._left_paned.winfo_height()
            target = clamp_sash(
                rescale_pixels(
                    self._viewer_settings.scenario_pane_height,
                    self._viewer_settings.layout_cw,
                    self._char_width,
                ),
                left_paned_total,
                min_px=self._line_height * 4,
            )
            if target > 0:
                self._left_paned.sashpos(0, target)
        except (tk.TclError, IndexError):
            pass
