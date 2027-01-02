"""Settings: the UI-settings menu, font sizes, theme, the auto-generate and solver options of the project (with their
dialog), saving the project settings.

A mixin of :class:`flextool.gui.main_window.MainWindow`.
"""
from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk, simpledialog

from flextool import project_paths
from flextool.gui.dialogs._modal_base import ModalGrab
from flextool.gui.project_utils import get_projects_dir
from flextool.gui.settings_io import (
    PRESOLVE_CHOICES,
    SCALING_CHOICES,
    SCALING_GUARD_CHOICES,
    save_global_settings,
    save_project_settings,
)
from flextool.gui.data_models import DEFAULT_FONT_SIZE_PT, FONT_SIZE_CHOICES_PT
from flextool.gui.scenario_lists import prune_dangling_scenario_state
from flextool.gui.dialogs import message_box
from flextool.gui.text_fields import accept_numbers
from flextool.gui.main_window._helpers import _SOLVER_DEFAULT, logger


def _choice_to_var(value: str | None) -> str:
    return _SOLVER_DEFAULT if value is None else value


def _var_to_choice(value: str, choices: tuple[str, ...]) -> str | None:
    return value if value in choices else None


class SettingsMixin:
    """The main window's UI and project settings."""

    # ── UI settings button ───────────────────────────────────────────

    def _styled_popup_menu(self, parent: tk.Misc) -> tk.Menu:
        """Return a ``tk.Menu`` themed to match the current ttk theme.

        Native ``tk.Menu`` ignores ttk styling, so on the sv_ttk dark
        theme the radio bullet renders as a dark dot on a dark background
        and the default menu font does not track ``TkDefaultFont``.  We
        pull bg/fg from the ttk style and bind the body-font name so the
        popup matches the rest of the UI.
        """
        style = ttk.Style()
        bg = style.lookup("TFrame", "background") or self.cget("background")
        fg = style.lookup("TLabel", "foreground") or "#ffffff"
        return tk.Menu(
            parent,
            tearoff=0,
            background=bg,
            foreground=fg,
            activebackground=fg,
            activeforeground=bg,
            selectcolor=fg,
            font="TkDefaultFont",
            # A 1px border in the menu's own colour (flat: looks as borderless as before) keeps
            # entry 0 off the posting point: a quick right-click's release must not run it.
            borderwidth=1,
            relief="flat",
        )

    def _on_ui_settings_btn(self) -> None:
        """Show the UI-settings popup menu under the button.

        Holds a "UI font size" cascade (presets plus Custom…; hidden on
        Windows, where sv_ttk's pixel fonts ignore it), a "Theme" cascade,
        and "Reset window layout".  These were previously part of the
        Project popup menu but moved here so the Project button can be a
        direct action that opens Manage projects.
        """
        menu = self._styled_popup_menu(self)

        # UI font size cascade — radio for presets + Custom...
        # Hidden on Windows: there almost the entire UI is painted with
        # sv_ttk's pixel-sized fonts (SunValleyBodyFont &c.), which are immune
        # to the point-size changes this control makes — so it would only
        # resize the log/mono font and look broken (body text unchanged). The
        # one knob that matters on Windows (overall scale) is the OS display
        # scaling, picked up automatically via apply_dpi_scaling.
        size_menu = None
        if sys.platform != "win32":
            size_menu = self._styled_popup_menu(menu)
            current = self.global_settings.font_size_pt
            self._font_size_var = getattr(self, "_font_size_var", None) or tk.IntVar(
                value=current
            )
            self._font_size_var.set(current)
            for sz in FONT_SIZE_CHOICES_PT:
                size_menu.add_radiobutton(
                    label=f"{sz} pt",
                    variable=self._font_size_var,
                    value=sz,
                    command=lambda s=sz: self._set_font_size(s),
                )
            size_menu.add_separator()
            size_menu.add_command(
                label="Custom...", command=self._on_font_size_custom
            )
            menu.add_cascade(label="UI font size", menu=size_menu)

        # Code/log font size — the monospace TkFixedFont used by the
        # execution progress log and other code/log views. Shown on ALL
        # platforms (unlike "UI font size"): TkFixedFont honours point-size
        # changes everywhere, including Windows where the sv_ttk body fonts
        # do not. "Auto" (value 0) tracks the UI body size.
        code_menu = self._styled_popup_menu(menu)
        code_current = self.global_settings.code_font_size_pt
        self._code_font_size_var = getattr(
            self, "_code_font_size_var", None
        ) or tk.IntVar(value=code_current)
        self._code_font_size_var.set(code_current)
        code_menu.add_radiobutton(
            label="Auto (match UI)",
            variable=self._code_font_size_var,
            value=0,
            command=lambda: self._set_code_font_size(0),
        )
        code_menu.add_separator()
        for sz in FONT_SIZE_CHOICES_PT:
            code_menu.add_radiobutton(
                label=f"{sz} pt",
                variable=self._code_font_size_var,
                value=sz,
                command=lambda s=sz: self._set_code_font_size(s),
            )
        code_menu.add_separator()
        code_menu.add_command(
            label="Custom...", command=self._on_code_font_size_custom
        )
        menu.add_cascade(label="Code/log font size", menu=code_menu)

        theme_menu = self._styled_popup_menu(menu)
        for label, value in (("OS theme", "os"), ("Dark", "dark"), ("Light", "light")):
            theme_menu.add_radiobutton(
                label=label,
                variable=self._theme_var,
                value=value,
                command=self._on_theme_change,
            )
        menu.add_cascade(label="Theme", menu=theme_menu)

        self._open_exec_on_run_var = getattr(self, "_open_exec_on_run_var", None) or tk.BooleanVar()
        self._open_exec_on_run_var.set(self.global_settings.open_execution_window_on_run)
        menu.add_checkbutton(
            label="Open the execution window when a run starts",
            variable=self._open_exec_on_run_var,
            command=self._on_open_exec_on_run_toggled,
        )

        menu.add_command(
            label="Reset window layout",
            command=self._on_reset_window_layout,
        )

        # Post the menu just under the button, right-aligned so the
        # menu's right edge lines up with the button's right edge.
        btn = self.ui_settings_btn
        menu.update_idletasks()
        x = btn.winfo_rootx() + btn.winfo_width() - menu.winfo_reqwidth()
        y = btn.winfo_rooty() + btn.winfo_height()
        # No grab_release after tk_popup: on X11 the menu's global grab is
        # what closes it on a click elsewhere or Escape (a release there
        # kept it open until an entry was chosen).
        menu.tk_popup(x, y)

    def _on_open_exec_on_run_toggled(self) -> None:
        """Save "Open the execution window when a run starts" (off: the progress beside the run button only)."""
        self.global_settings.open_execution_window_on_run = bool(self._open_exec_on_run_var.get())
        try:
            save_global_settings(get_projects_dir(), self.global_settings)
        except OSError:
            logger.warning("Could not save the execution window setting", exc_info=True)

    def _resolve_code_pt(self, body_pt: int) -> int:
        """Effective monospace/code font size in points.

        ``code_font_size_pt == 0`` means "auto" → match the body size.
        Any positive value is an explicit override the user set via the
        UI-settings menu.
        """
        return self.global_settings.code_font_size_pt or body_pt

    def _set_font_size(self, size_pt: int) -> None:
        """Apply *size_pt* as the UI body/menu/heading font size and persist."""
        size_pt = max(6, min(int(size_pt), 32))
        self.global_settings.font_size_pt = size_pt
        # Keep the radio variable in sync in case this was called via
        # _on_font_size_custom (the variable only auto-updates for the
        # radio-button command path).
        if getattr(self, "_font_size_var", None) is not None:
            try:
                self._font_size_var.set(size_pt)
            except tk.TclError:
                pass

        try:
            save_global_settings(get_projects_dir(), self.global_settings)
        except Exception:
            logger.warning("Failed to save font size", exc_info=True)

        from flextool.gui.ui_metrics import apply_tree_row_heights, setup_fonts, get_metrics
        _code_pt = self._resolve_code_pt(size_pt)
        setup_fonts(self, body_pt=size_pt, code_pt=_code_pt)
        # Treeview rowheight depends on line-height — recompute & re-apply.
        _m = get_metrics(self)
        apply_tree_row_heights(_m)
        self._char_width = _m.cw
        self._line_height = _m.lh
        # Section headers use _bold_font = SunValleyBodyStrongFont (an sv_ttk
        # pixel font). On X11 setup_fonts rescales the SunValley fonts with
        # the body size too; elsewhere they keep the startup DPI scaling and
        # the slider only grows/shrinks the Tk fonts.
        self._grow_to_fit()

    def _grow_to_fit(self) -> None:
        """After a font size change: grow the window to the size its widgets now need, never past the screen
        (:func:`~flextool.gui.ui_metrics.fit_to_screen`, which also moves it back inside), so no button or name is
        cut; a smaller font leaves the size the user has.  The minimum size follows the new layout."""
        from flextool.gui.ui_metrics import fit_to_screen, work_area
        self.update_idletasks()
        self._place_project_combo()
        self.update_idletasks()
        need_w, need_h = self.winfo_reqwidth(), self.winfo_reqheight()
        _x, _y, area_w, area_h = work_area(self)
        self.minsize(min(need_w, area_w), min(need_h, area_h))
        fit_to_screen(self, max(self.winfo_width(), need_w), max(self.winfo_height(), need_h))

    def _on_font_size_custom(self) -> None:
        """Prompt for a custom font size in points."""
        current = self.global_settings.font_size_pt
        new = simpledialog.askinteger(
            "UI font size",
            "Body font size (points, 6–32):",
            parent=self,
            initialvalue=current,
            minvalue=6,
            maxvalue=32,
        )
        if new is not None:
            self._set_font_size(new)

    def _set_code_font_size(self, size_pt: int) -> None:
        """Apply *size_pt* as the monospace/code (TkFixedFont) size and persist.

        ``size_pt == 0`` means "auto" → the code font tracks the UI body
        size. Any positive value is an explicit override; it is clamped to
        the same 6–32 pt range as the body size.
        """
        size_pt = 0 if size_pt == 0 else max(6, min(int(size_pt), 32))
        self.global_settings.code_font_size_pt = size_pt
        # Keep the radio variable in sync for the Custom... path (the
        # radio-button command path updates it automatically).
        if getattr(self, "_code_font_size_var", None) is not None:
            try:
                self._code_font_size_var.set(size_pt)
            except tk.TclError:
                pass

        try:
            save_global_settings(get_projects_dir(), self.global_settings)
        except Exception:
            logger.warning("Failed to save code font size", exc_info=True)

        from flextool.gui.ui_metrics import setup_fonts
        body_pt = self.global_settings.font_size_pt or DEFAULT_FONT_SIZE_PT
        # Reconfigures the shared TkFixedFont named font in place, so every
        # open log/code view (incl. the execution progress window) restyles
        # live — they reference the named font, not a private copy.
        setup_fonts(self, body_pt=body_pt, code_pt=self._resolve_code_pt(body_pt))

    def _on_code_font_size_custom(self) -> None:
        """Prompt for a custom code/log font size in points (0 = auto)."""
        current = self.global_settings.code_font_size_pt
        new = simpledialog.askinteger(
            "Code/log font size",
            "Monospace font size (points, 6–32; 0 = match UI):",
            parent=self,
            initialvalue=current,
            minvalue=0,
            maxvalue=32,
        )
        if new is not None:
            self._set_code_font_size(new)

    # ── Theme toggle ──────────────────────────────────────────────

    def _on_theme_change(self) -> None:
        """Handle theme radio button change: save setting and inform user."""
        new_theme = self._theme_var.get()
        self.global_settings.theme = new_theme
        save_global_settings(get_projects_dir(), self.global_settings)
        message_box.tell(self, "Restart FlexTool to change the theme", "The new theme is used after a restart.")

    def _on_main_configure(self, _event: tk.Event) -> None:  # type: ignore[type-arg]
        """Refresh font sizes if Tk's effective DPI changed.

        Called on every <Configure> (resize, move). Only acts when the
        measured DPI differs from the last-checked value by more than 10%,
        which roughly corresponds to crossing into a monitor with a
        different scaling factor.

        Note: this rescales fonts only. Already-placed widgets retain
        their pixel positions until the user resizes or re-opens them.
        """
        from flextool.gui.ui_metrics import monitor_dpi
        new_dpi = monitor_dpi(self)
        if self._last_dpi <= 0:
            self._last_dpi = new_dpi
            return
        ratio = new_dpi / self._last_dpi
        if 0.90 <= ratio <= 1.10:
            return
        self._last_dpi = new_dpi
        # Re-apply font sizes so points render at the new DPI.
        from flextool.gui.ui_metrics import apply_tree_row_heights, setup_fonts, get_metrics
        body_pt = self.global_settings.font_size_pt or DEFAULT_FONT_SIZE_PT
        code_pt = self._resolve_code_pt(body_pt)
        setup_fonts(self, body_pt=body_pt, code_pt=code_pt)
        _m = get_metrics(self)
        apply_tree_row_heights(_m)
        self._char_width = _m.cw
        self._line_height = _m.lh
        # _bold_font (SunValleyBodyStrongFont) is an sv_ttk pixel font:
        # setup_fonts rescales it with the body size on X11 only.

    # ── Auto-generate checkbox management ─────────────────────────

    def _load_auto_gen_vars(self) -> None:
        """Set auto-generate BooleanVars from the loaded project settings."""
        s = self.project_settings
        self._suppress_auto_gen_save = True
        try:
            self.auto_scen_plots_var.set(s.auto_generate_scen_plots)
            self.auto_scen_excels_var.set(s.auto_generate_scen_excels)
            self.auto_scen_csvs_var.set(s.auto_generate_scen_csvs)
            self.auto_comp_plots_var.set(s.auto_generate_comp_plots)
            self.auto_comp_spinedb_var.set(s.auto_generate_comp_spinedb)
            self.auto_comp_excel_var.set(s.auto_generate_comp_excel)
            self.debug_var.set(s.debug_level)
            self.save_memory_var.set(s.save_memory)
            # Solver options.
            self.solver_log_level_var.set(s.solver_log_level)
            self.solver_time_limit_var.set(s.solver_time_limit)
            self.scaling_var.set(_choice_to_var(s.scaling))
            self.scaling_guard_var.set(_choice_to_var(s.scaling_guard))
            self.presolve_var.set(_choice_to_var(s.presolve))
        finally:
            self._suppress_auto_gen_save = False

    def _on_auto_gen_toggled(self, *_args: object) -> None:
        """Save auto-generate settings when any checkbox is toggled."""
        if getattr(self, "_suppress_auto_gen_save", False):
            return
        self.project_settings.auto_generate_scen_plots = self.auto_scen_plots_var.get()
        self.project_settings.auto_generate_scen_excels = self.auto_scen_excels_var.get()
        self.project_settings.auto_generate_scen_csvs = self.auto_scen_csvs_var.get()
        self.project_settings.auto_generate_comp_plots = self.auto_comp_plots_var.get()
        self.project_settings.auto_generate_comp_spinedb = self.auto_comp_spinedb_var.get()
        self.project_settings.auto_generate_comp_excel = self.auto_comp_excel_var.get()
        self.project_settings.debug_level = self.debug_var.get()
        self.project_settings.save_memory = self.save_memory_var.get()

        # Solver options.  Spinbox / IntVar may surface ValueError when
        # the user is mid-edit (empty text field); skip the write in
        # that transient state — the trace fires again on the next
        # keystroke.  These vars back the modal Solver options dialog
        # launched from the side menu; the trace also fires when the
        # dialog's OK handler copies dialog-local values back into
        # these vars.
        _sll = self.solver_log_level_var.get()
        if _sll in ("silent", "normal", "verbose"):
            self.project_settings.solver_log_level = _sll
        try:
            self.project_settings.solver_time_limit = max(0, int(self.solver_time_limit_var.get()))
        except (TypeError, ValueError, tk.TclError):
            pass
        self.project_settings.scaling = _var_to_choice(self.scaling_var.get(), SCALING_CHOICES)
        self.project_settings.scaling_guard = _var_to_choice(
            self.scaling_guard_var.get(), SCALING_GUARD_CHOICES,
        )
        self.project_settings.presolve = _var_to_choice(self.presolve_var.get(), PRESOLVE_CHOICES)

        if self.current_project:
            project_path = get_projects_dir() / self.current_project
            save_project_settings(project_path, self.project_settings)

    def _open_solver_options_dialog(self) -> None:
        """Open the modal Solver options dialog.

        Builds a ``tk.Toplevel`` parented to the main window with five
        controls (Log level, Time limit, Scaling, Scaling guard, Presolve),
        and a button
        to this computer's solver settings
        (:mod:`flextool.gui.dialogs.local_solver_settings_dialog`).  Each control is bound to a *dialog-local* Tk var
        seeded from the corresponding main-window var so Cancel can
        discard pending edits without touching the persisted settings.
        OK copies the dialog-local values back into the main-window
        vars, whose write-trace (``_on_auto_gen_toggled``) saves the
        project settings.
        """
        from flextool.gui.hover_tooltip import attach_tooltip as _attach_tip

        dlg = tk.Toplevel(self)
        dlg.title("Solver options")
        dlg.transient(self)
        dlg.resizable(False, False)

        # Seed dialog-local vars from the main-window vars so Cancel
        # discards cleanly.
        d_sll = tk.StringVar(value=self.solver_log_level_var.get())
        d_stl = tk.IntVar(value=self.solver_time_limit_var.get())
        d_scl = tk.StringVar(value=self.scaling_var.get())
        d_sg = tk.StringVar(value=self.scaling_guard_var.get())
        d_ps = tk.StringVar(value=self.presolve_var.get())

        body = ttk.Frame(dlg, padding=12)
        body.grid(row=0, column=0, sticky="nsew")
        body.columnconfigure(1, weight=1)

        row = 0
        # Log level
        ttk.Label(body, text="Log level:").grid(
            row=row, column=0, sticky="w", padx=(0, 8), pady=4,
        )
        log_row = ttk.Frame(body)
        log_row.grid(row=row, column=1, sticky="w", pady=4)
        for _t, _v in (("Silent", "silent"), ("Normal", "normal"), ("Verbose", "verbose")):
            ttk.Radiobutton(
                log_row, text=_t, variable=d_sll, value=_v,
            ).pack(side="left", padx=(0, 6))
        _attach_tip(log_row, (
            "Solver log in the run output (--solver-log-level).\n"
            "  • silent   — no solver log: HiGHS output_flag=false; a\n"
            "              commercial solver's log is hidden but still\n"
            "              saved as solve_data/subprocess/<solve>.log.\n"
            "  • normal   — the solver's log is shown (default).\n"
            "  • verbose  — HiGHS only: also log_dev_level=2 for\n"
            "              per-iteration solver telemetry."
        ))
        row += 1

        # Time limit
        ttk.Label(body, text="Time limit (s):").grid(
            row=row, column=0, sticky="w", padx=(0, 8), pady=4,
        )
        # A plain Entry, not a Spinbox: it spans too wide a range (1 s … 10^9 s) for spin arrows to be useful.
        # Whole seconds only (the field's variable holds an integer).
        tl_entry = ttk.Entry(body, width=14, textvariable=d_stl)
        accept_numbers(tl_entry)
        tl_entry.grid(row=row, column=1, sticky="w", pady=4)
        _attach_tip(tl_entry, (
            "Time limit of each solve in whole seconds, on every\n"
            "solver: HiGHS, Gurobi, CPLEX, Xpress and COPT\n"
            "(--solver-time-limit SECONDS). 0 means no limit.\n"
            "It overrides a time limit in the solver's option file\n"
            "and in a solve's solver_arguments. A MIP solve that\n"
            "stops at the limit keeps its best solution, with a\n"
            "warning; a linear solve, or one without a solution,\n"
            "stops the run."
        ))
        row += 1

        # Scaling
        ttk.Label(body, text="Scaling:").grid(
            row=row, column=0, sticky="nw", padx=(0, 8), pady=4,
        )
        scl_row = ttk.Frame(body)
        scl_row.grid(row=row, column=1, sticky="w", pady=4)
        _scl_opts = (
            ("Default (solve's scaling)", _SOLVER_DEFAULT), ("Off", "off"),
            ("Solver only", "solver_only"), ("Basic", "basic"),
            ("Full", "full"),
        )
        ttk.Radiobutton(
            scl_row, text=_scl_opts[0][0], variable=d_scl, value=_scl_opts[0][1],
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=(0, 6))
        for _i, (_t, _v) in enumerate(_scl_opts[1:]):
            ttk.Radiobutton(
                scl_row, text=_t, variable=d_scl, value=_v,
            ).grid(row=1 + _i // 2, column=_i % 2, sticky="w", padx=(0, 6))
        _attach_tip(scl_row, (
            "FlexTool autoscaler strategy (--scaling).\n"
            "  • Default      Nothing is sent: each solve uses its\n"
            "                  'scaling' in the database, else full.\n"
            "                  The other entries apply to every solve.\n"
            "  • off          Disable ALL scaling (incl. HiGHS internal\n"
            "                  matrix equilibration). Raw numerics.\n"
            "  • solver_only  Disable FlexTool autoscaler; HiGHS still\n"
            "                  scales the matrix internally.\n"
            "  • basic        Compute LP ranges (Layer 1) and\n"
            "                  recommend user_*_scale (Layer 3). No\n"
            "                  LP-array mutation; MPS exports unscaled.\n"
            "  • full         Full autoscaler: range detection,\n"
            "                  semantic per-type LP scaling (Layer 2),\n"
            "                  and HiGHS user_*_scale recommendation\n"
            "                  (Layer 3)."
        ))
        row += 1

        # Scaling guard
        ttk.Label(body, text="Scaling guard:").grid(
            row=row, column=0, sticky="w", padx=(0, 8), pady=4,
        )
        sg_row = ttk.Frame(body)
        sg_row.grid(row=row, column=1, sticky="w", pady=4)
        for _t, _v in (
            ("Default (error)", _SOLVER_DEFAULT), ("Error", "error"), ("Warn", "warn"),
            ("Off", "off"),
        ):
            ttk.Radiobutton(
                sg_row, text=_t, variable=d_sg, value=_v,
            ).pack(side="left", padx=(0, 6))
        _attach_tip(sg_row, (
            "What a solve does when its limits and bounds are too far\n"
            "apart for the solver to enforce accurately, even after\n"
            "FlexTool's scaling (--scaling-guard).\n"
            "  • Default  — nothing is sent: error, the same as a\n"
            "                terminal or Spine Toolbox run.\n"
            "  • error    — stop before the solve, naming the largest\n"
            "                and smallest values.\n"
            "  • warn     — print the same message and solve anyway.\n"
            "  • off      — do not check.\n"
            "Milder spreads, cost and coefficient problems, and any\n"
            "problem with a commercial solver only warn."
        ))
        row += 1

        # Presolve
        ttk.Label(body, text="Presolve:").grid(
            row=row, column=0, sticky="w", padx=(0, 8), pady=4,
        )
        ps_row = ttk.Frame(body)
        ps_row.grid(row=row, column=1, sticky="w", pady=4)
        for _t, _v in (
            ("Default (on)", _SOLVER_DEFAULT), ("On", "on"), ("Off", "off"),
            ("Choose", "choose"),
        ):
            ttk.Radiobutton(
                ps_row, text=_t, variable=d_ps, value=_v,
            ).pack(side="left", padx=(0, 6))
        _attach_tip(ps_row, (
            "HiGHS presolve (--presolve).\n"
            "  • Default  — nothing is sent: presolve on, the same as a\n"
            "                terminal or Spine Toolbox run.\n"
            "  • on       — presolve on.\n"
            "  • off      — disable presolve entirely (much slower but\n"
            "                useful for memory or numerical diagnostics).\n"
            "  • choose   — let HiGHS decide per problem."
        ))
        row += 1

        # This computer's solver settings (never the project's): solver wrapper, unlisted parameter names, trust
        # of this workspace's option files (item 240 B1-B3).
        ttk.Label(body, text="On this computer:").grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        from flextool.gui.dialogs.local_solver_settings_dialog import open_local_solver_settings
        def _open_project() -> Path | None:
            name = getattr(self, "current_project", None)
            return get_projects_dir() / name if name else None

        local_btn = ttk.Button(body, text="On this computer…",
                               command=lambda: open_local_solver_settings(dlg, project=_open_project()))
        local_btn.grid(row=row, column=1, sticky="w", pady=4)
        _attach_tip(local_btn, (
            "Settings of this computer, not saved in the project:\n"
            "  • a solver wrapper for Gurobi, CPLEX, Xpress or COPT\n"
            "    (a program that starts in front of the solver,\n"
            "    for example to hold a floating licence);\n"
            "  • whether input databases may name solver parameters\n"
            "    that are not in FlexTool's list;\n"
            "  • whether this workspace's and this project's solver\n"
            "    option files are trusted (file paths, server settings)."
        ))
        row += 1

        # Footnote: the full HiGHS/solver option set lives in .opt files.
        ttk.Separator(body, orient="horizontal").grid(
            row=row, column=0, columnspan=2, sticky="ew", pady=(10, 6),
        )
        row += 1
        foot = ttk.Label(
            body,
            text=(
                "These are the common knobs. The full set of solver "
                "options can be set\nthrough the .opt files (e.g. "
                "highs.opt) in the solver_config folder of the project,\n"
                "then of the FlexTool workspace (or $FLEXTOOL_SOLVER_CONFIG_DIR),\n"
                "file by file;\n"
                "the MIP gap is set per solve (solver_mip_gap) or in "
                "highs.opt."
            ),
            justify="left",
            foreground="#666666",
        )
        foot.grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1

        # OK / Cancel buttons
        btn_row = ttk.Frame(body)
        btn_row.grid(row=row, column=0, columnspan=2, sticky="e", pady=(12, 0))

        def _on_cancel() -> None:
            dlg.destroy()

        def _on_ok() -> None:
            # Validate each before commit; bad values stay on the
            # current main-window value silently (the dialog already
            # gates radio buttons to the allowed set).
            _v_sll = d_sll.get()
            if _v_sll in ("silent", "normal", "verbose"):
                self.solver_log_level_var.set(_v_sll)
            try:
                self.solver_time_limit_var.set(max(0, int(d_stl.get())))
            except (TypeError, ValueError, tk.TclError):
                self.solver_time_limit_var.set(0)  # an emptied field: no limit, as the tooltip says for 0
            _v_scl = d_scl.get()
            if _v_scl == _SOLVER_DEFAULT or _v_scl in SCALING_CHOICES:
                self.scaling_var.set(_v_scl)
            _v_sg = d_sg.get()
            if _v_sg == _SOLVER_DEFAULT or _v_sg in SCALING_GUARD_CHOICES:
                self.scaling_guard_var.set(_v_sg)
            _v_ps = d_ps.get()
            if _v_ps == _SOLVER_DEFAULT or _v_ps in PRESOLVE_CHOICES:
                self.presolve_var.set(_v_ps)
            dlg.destroy()

        ttk.Button(btn_row, text="Cancel", command=_on_cancel).pack(
            side="right", padx=(6, 0),
        )
        ttk.Button(btn_row, text="OK", command=_on_ok).pack(
            side="right",
        )

        dlg.bind("<Escape>", lambda _e: _on_cancel())
        dlg.protocol("WM_DELETE_WINDOW", _on_cancel)

        # Show, then make modal.  ``grab_set`` after geometry settles
        # avoids a Linux/X11 race where the grab fires before the
        # window is mapped.
        # Centre on the main window, inside the screen.
        from flextool.gui.ui_metrics import fit_to_screen
        fit_to_screen(dlg, near=self)
        # The grab once the dialog is viewable (a window manager maps it later than update_idletasks returns).
        ModalGrab(dlg, focus=lambda: dlg).start()

    def _save_current_settings(self) -> None:
        """Persist the current project settings to disk."""
        if self.current_project:
            project_path = get_projects_dir() / self.current_project
            save_project_settings(project_path, self.project_settings)

    def _prune_dangling_scenario_state(self) -> bool:
        """Drop scenario references from settings that no longer have a backing.

        A scenario stays in settings.yaml as long as it is EITHER an
        available scenario in some loaded input source OR has on-disk
        results under ``output_parquet/``. This method computes those two
        sets and delegates to :func:`prune_dangling_scenario_state`.

        Returns True if anything was pruned (the caller should then
        persist settings).
        """
        if not self.current_project:
            return False

        from flextool.scenario_key import folder_key, format_key, parse_key

        # available_keys: (source_number, scenario_name) for every
        # scenario surfaced by any loaded input source, and the saved ones that are not listed only for now.
        saved = [*self.project_settings.scenario_order, *self.project_settings.checked_available_scenarios,
                 *(format_key(number, name) for name, number in self.project_settings.bare_output_owners.items())]
        available_keys: set[tuple[int, str]] = {parse_key(key) for key in self._keys_not_listed_now(saved)}
        if self.input_source_mgr is not None:
            for source in self.input_source_mgr._sources:
                if source.status != "ok":
                    continue
                for scen_name in source.scenarios:
                    available_keys.add((source.number, scen_name))

        # folder_keys: each direct child of output_parquet/ (underscore-prefixed manifest entries left out) and its
        # settings key, read with its run record.
        folder_keys: dict[str, str] = {}
        project_path = get_projects_dir() / self.current_project
        parquet_root = project_paths.parquet_dir(project_path)
        if parquet_root.is_dir():
            owners = self.project_settings.bare_output_owners
            for entry in parquet_root.iterdir():
                if entry.is_dir() and not entry.name.startswith("_"):
                    folder_keys[entry.name] = folder_key(entry, owners)

        return prune_dangling_scenario_state(
            self.project_settings, available_keys, folder_keys
        )
