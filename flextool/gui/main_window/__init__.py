"""The FlexTool main window (:class:`MainWindow`): its widgets, built in ``__init__``, and the worker-to-main-thread
queue.

The window's behaviour is in the mixins of this package, one topic each (``_startup``, ``_project``, ``_settings``,
``_trees``, ``_source_tree``, ``_source_actions``, ``_conversion``, ``_scenario_lists``, ``_execution``,
``_outputs``); ``_helpers`` holds the module-level constants and helpers they share.
"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import TYPE_CHECKING, Any

from flextool._resources import package_data_path
from flextool.gui.project_utils import get_projects_dir
from flextool.gui.settings_io import load_global_settings
from flextool.gui.assistant.entry import AssistantEntry
from flextool.gui.check_tree import CHECK_OFF, CHECK_ON, CheckTreeController
from flextool.gui.row_colours import configure_row_tags, style_font
from flextool.gui.ui_metrics import italic_font
from flextool.gui.data_models import DEFAULT_FONT_SIZE_PT, GlobalSettings, ProjectSettings, ScenarioInfo
from flextool.gui.input_sources import InputSourceManager
from flextool.gui.scenario_lists import AvailableScenarioManager, ExecutedScenarioManager
from flextool.gui.execution_manager import ExecutionManager
from flextool.gui.execution_window import ExecutionWindow
from flextool.gui.output_actions import OutputActionManager
from flextool.gui.db_editor_integration import DbEditorManager
from flextool.gui.main_window._helpers import (
    AVAILABLE_HINT,
    EDITING_SOURCE_TAG,
    UNREADABLE_RESCANS,
    _GEN_PENDING,
    _SOLVER_DEFAULT,
    _is_ghost_iid,
    logger,
)
from flextool.gui.main_window._startup import StartupMixin
from flextool.gui.main_window._project import ProjectMixin
from flextool.gui.main_window._settings import SettingsMixin
from flextool.gui.main_window._trees import TreesMixin
from flextool.gui.main_window._source_tree import SourceTreeMixin
from flextool.gui.main_window._source_actions import SourceActionsMixin, upgrade_one
from flextool.gui.main_window._conversion import ConversionMixin
from flextool.gui.main_window._scenario_lists import ScenarioListsMixin
from flextool.gui.main_window._execution import ExecutionMixin, run_button_text
from flextool.gui.main_window._outputs import OutputsMixin
from flextool.source_kinds import listed_kinds, suffixes_text

if TYPE_CHECKING:  # imported when first opened: the viewer brings matplotlib, Calibrate the engine
    from flextool.gui.dialogs.calibrate_dialog import CalibrateDialog
    from flextool.gui.result_viewer import ResultViewer
    from flextool.gui.hover_tooltip import HoverTooltip


__all__ = ["CHECK_OFF", "CHECK_ON", "UNREADABLE_RESCANS", "MainWindow", "upgrade_one", "GlobalSettings"]


class MainWindow(
    StartupMixin,
    ProjectMixin,
    SettingsMixin,
    TreesMixin,
    SourceTreeMixin,
    SourceActionsMixin,
    ConversionMixin,
    ScenarioListsMixin,
    ExecutionMixin,
    OutputsMixin,
    tk.Tk,
):
    """Main application window for FlexTool GUI.

    All widgets are created and placed via the grid geometry manager.
    """

    def __init__(self, initial_theme: str = "dark") -> None:
        # Mark the process DPI-aware BEFORE the Tk root window is created.
        # Windows only honours this while the process has no HWND; doing it
        # here makes Tk render at native pixels and report the true DPI, which
        # apply_dpi_scaling converts into the matching tk scaling so fonts and
        # row heights track the OS scale factor. No-op off Windows.
        from flextool.gui.platform_utils import set_process_dpi_awareness
        set_process_dpi_awareness()

        super().__init__()

        # Marshal worker-thread → main-thread GUI work through a queue pumped
        # by the Tk event loop (which also runs during modal ``wait_window``
        # loops). tkinter is not thread-safe: even ``self.after()`` registers a
        # Tcl command and raises "main thread is not in main loop" when called
        # off the main thread on some platforms (notably macOS), so worker
        # threads must never touch Tk directly — they call ``post_to_main``.
        self._main_thread_queue: queue.Queue = queue.Queue()
        self.after(50, self._pump_main_thread_queue)

        # Last known "is a newer version available?" result (None = unknown).
        self._update_available: bool | None = None
        self._newest_addons: dict[str, str] = {}   # what the Update dialog's Check found on PyPI

        # ── DPI scaling — must come before any widget/font access ─
        from flextool.gui.platform_utils import (
            apply_dpi_scaling, resolve_theme, scale_theme_fonts,
        )

        dpi_factor = apply_dpi_scaling(self)

        # ── Apply sv_ttk theme before any widgets are created ─────
        import sv_ttk

        sv_ttk.set_theme(resolve_theme(initial_theme))  # "os": the desktop's light or dark

        # Rescale sv_ttk's hardcoded pixel-size fonts for high-DPI displays
        scale_theme_fonts(self, dpi_factor)

        # Load global settings early so the user's saved font size drives
        # setup_fonts on the very first call — avoids a default → saved-size
        # flash that would otherwise be visible at every startup. The
        # YAML loader is pure file IO (no Tk dependency), so it's safe to
        # call here before any widgets exist.
        self.global_settings = load_global_settings(get_projects_dir())

        # Configure role-aware named fonts (body/heading/tooltip/code).
        # code_font_size_pt = 0 means "auto" → match the body size so logs
        # render at the same size as body text (monospace already runs a
        # touch shorter than the proportional body font at equal points).
        from flextool.gui.ui_metrics import setup_fonts
        _body_pt = self.global_settings.font_size_pt or DEFAULT_FONT_SIZE_PT
        _code_pt = self._resolve_code_pt(_body_pt)
        setup_fonts(self, body_pt=_body_pt, code_pt=_code_pt)

        # One-line startup diagnostic (WARNING → flextool_gui.log): real DPI,
        # process awareness, effective tk scaling, and which fonts actually
        # scale. Lets us tune Windows sizing from ground truth, not guesses.
        try:
            from flextool.gui.platform_utils import log_dpi_diagnostics
            log_dpi_diagnostics(self)
        except Exception:
            logger.warning("DPI diagnostics failed", exc_info=True)

        self.title("FlexTool")

        # ── Window icon (works on Windows, macOS, Linux) ──────────
        # Shipped as package data (gui/flextool_icon.png, a copy of the docs favicon).
        icon_path = package_data_path("gui/flextool_icon.png")
        if icon_path.exists():
            try:
                self._icon_image = tk.PhotoImage(file=str(icon_path))
                self.iconphoto(True, self._icon_image)
            except Exception:
                pass  # Non-fatal: skip if image can't be loaded

        # ── Font metrics for DPI-aware sizing ─────────────────────
        from flextool.gui.ui_metrics import get_metrics
        _metrics = get_metrics(self)
        self._char_width: int = _metrics.cw
        self._line_height: int = _metrics.lh
        # Section headers ("Input sources", "Available scenarios" …) use
        # sv_ttk's BodyStrong font: the WinUI idiom for a section label is
        # *body-size, semibold* rather than a larger font, and because it's
        # one of the SunValley pixel fonts it DPI-scales in lockstep with the
        # surrounding body text (scale_theme_fonts already ran). Fall back to
        # the standard Tk heading font if the theme didn't load (e.g. tests).
        # Passing the string name (not a Font copy) keeps widgets bound to
        # the named font.
        import tkinter.font as _tkfont
        self._bold_font = (
            "SunValleyBodyStrongFont"
            if "SunValleyBodyStrongFont" in _tkfont.names(self)
            else "TkHeadingFont"
        )

        # ── Treeview row height and selection visibility ──────────
        # Row heights follow the tree font (get_metrics); the Result
        # viewer's plot list has its own, tighter style.
        from flextool.gui.ui_metrics import apply_tree_row_heights
        apply_tree_row_heights(_metrics)
        style = ttk.Style()

        # Make LabelFrame titles track the body font live (named-font
        # string reference, not a snapshot Font object).
        style.configure("TLabelframe.Label", font="TkDefaultFont")

        # Selected rows stay blue regardless of which tree currently
        # holds focus. The "selected !focus" mapping is listed first so
        # it shadows sv_ttk's dark-grey unfocused-selection default.
        style.map(
            "Treeview",
            background=[
                ("selected !focus", "#3874c8"),
                ("selected", "#3874c8"),
            ],
            foreground=[
                ("selected !focus", "#ffffff"),
                ("selected", "#ffffff"),
            ],
        )

        # ── Custom button styles for visual highlighting ──────────
        # Note: Accent.TButton is built into sv_ttk and reliably renders
        # as a visually prominent button.  The old Green.TButton approach
        # did not work because sv_ttk ignores ttk background overrides.
        style.configure("Grey.TButton", foreground="#888888")
        style.map(
            "Grey.TButton",
            foreground=[("active", "#888888"), ("disabled", "#888888")],
        )

        # Compact buttons for the File-outputs table — small vertical
        # padding so the rows sit tightly together. (horizontal, vertical)
        style.configure("Output.TButton", padding=(5, 0))
        style.configure("Output.Grey.TButton", foreground="#888888", padding=(5, 0))
        style.map(
            "Output.Grey.TButton",
            foreground=[("active", "#888888"), ("disabled", "#888888")],
        )
        # The Gen. button text is LEFT-anchored so the ↻ ring sits at a fixed x
        # in every row.  Combined with the always-filled status slot
        # (↻ –/✓/✗) the trailing mark also stays put; centred text would shift
        # the ring whenever a row's mark is absent or a different width.
        style.configure("Gen.TButton", padding=(5, 0), anchor="w")
        # A comparison's ✓ when a member was run again after it was made: italic, as the executed rows whose input
        # changed after their run.
        style.configure("Gen.Stale.TButton", padding=(5, 0), anchor="w",
                        font=italic_font(self, style_font(self, "TButton")))

        # ── State ──────────────────────────────────────────────────
        self.current_project: str | None = None
        self.project_settings = ProjectSettings()
        self.input_source_mgr: InputSourceManager | None = None
        self.avail_scenario_mgr: AvailableScenarioManager | None = None
        self.exec_scenario_mgr: ExecutedScenarioManager | None = None
        self.execution_mgr: ExecutionManager | None = None
        self.execution_window: ExecutionWindow | None = None
        self._calibrate_dialog: CalibrateDialog | None = None
        self._result_viewer: ResultViewer | None = None
        self.output_action_mgr: OutputActionManager | None = None
        self._output_action_failed: set[str] = set()
        self._output_actions_opening = 0        # counts the projects left (_forget_output_actions)
        self._lock_check_timer_id: str | None = None
        self.db_editor_mgr = DbEditorManager()
        # The AI assistant: side-menu entry, chat window and runtime context file (flextool/gui/assistant/entry.py).
        self._assistant = AssistantEntry(self)

        # Pre-conversion state for xlsx→sqlite before execution
        self._xlsx_converting_sources: set[Path] = set()  # the workbook sources (files) being converted
        self._xlsx_pending_scenarios: list[ScenarioInfo] = []
        self._xlsx_conversion_queue: list[tuple[str, Path]] = []

        # Tooltip for input source status column, and of the Available scenarios rows
        self._input_status_tip: tk.Toplevel | None = None
        self._available_row_tip: tk.Toplevel | None = None
        # The databases newer than this FlexTool already warned about, as (resolved path, data version): one
        # warning per database in a session, project switches included.
        self._newer_warned: set[tuple[Path, int]] = set()
        # Executed-tree rows by item id (their run record decides whether they can be checked), the tooltip of a
        # row that cannot, and the jobs whose start (run record written) already refreshed the executed list.
        self._executed_row_info: dict[str, Any] = {}
        self._executed_state_tip: tk.Toplevel | None = None
        self._executed_refreshed_jobs: set[int] = set()
        # A rescan of the executed list scheduled because a row's run record could not be read (see
        # ``_rescan_unreadable_rows``), and how many more such rescans this episode may have.
        self._unreadable_rescan_id: str | None = None
        self._unreadable_rescans_left = UNREADABLE_RESCANS

        # Sort mode for each treeview: "alpha" (by name) or "number" (by # column)
        self._input_sort_mode: str = "alpha"
        self._available_sort_mode: str = "alpha"
        self._executed_sort_mode: str = "alpha"

        # ── Font-metric locals used throughout widget construction ──
        cw = self._char_width
        lh = self._line_height

        # Allow the window content to stretch
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        # ── Outer frame ──────────────────────────────────────────────
        outer = ttk.Frame(self, padding=10)
        outer.grid(row=0, column=0, sticky="nsew")
        # The status line (``_show_status``): the start-up line of a slow first-start seeding
        # (``_start_runtime_files``), "Refreshed hh:mm:ss".  Hidden until it has something to say.
        self._runtime_files_done = threading.Event()
        self._status_line = ttk.Label(self, anchor="w", padding=(10, 0, 10, 6))
        self._status_line.grid(row=1, column=0, sticky="ew")
        self._status_line.grid_remove()

        # We'll use a high-level grid inside `outer`.
        # Top-section column layout:
        #   col 0  input sources tree           (stretch)
        #   col 1  input source buttons         (narrow)
        #   col 2  side menu: Debug / themes / Png / Exec / Results
        #   col 3  spacer
        #   col 4  spacer (weight=1, eats slack so col 5 is pushed right)
        #   col 5  File outputs box             (fixed width, sticky="ne")
        # The lower section reuses the same columns: executed_tree
        # spans cols 2-5 with sticky="nsew" and stretches via col 4's
        # weight; available_tree at cols 0-1 stretches via col 0.
        outer.columnconfigure(0, weight=1)   # input / available scenarios
        outer.columnconfigure(1, weight=0)   # source buttons
        outer.columnconfigure(2, weight=0)   # side menu
        outer.columnconfigure(3, weight=0)   # spacer
        outer.columnconfigure(4, weight=1)   # spacer (push col 5 right)
        outer.columnconfigure(5, weight=0)   # File outputs (right-aligned)

        # ── Row 0: Project selector ──────────────────────────────────
        row = 0
        project_label = self._project_label = ttk.Label(outer, text="Project:")
        project_label.grid(row=row, column=0, sticky="w", padx=(0, 5))

        # The combo shares column 0 with the label, so it starts after the label's text at any DPI and font size.
        # The list shows as many projects as fit on the monitor (at least ten), sized each time it opens.
        self.project_combo = ttk.Combobox(outer, state="readonly", width=30)
        self.project_combo.configure(postcommand=self._fit_project_combo_height)
        self.project_combo.grid(row=row, column=0, sticky="w")
        self._place_project_combo()
        self.project_combo.bind("<<ComboboxSelected>>", self._on_project_combo_selected)
        self.project_combo.bind("<F2>", self._on_combo_rename)
        self.project_combo.bind("<Double-Button-1>", self._on_combo_rename)

        self.project_menu_btn = ttk.Button(
            outer, text="Projects…", command=self._open_project_dialog
        )
        self.project_menu_btn.grid(row=row, column=1, sticky="w", padx=5)

        # Top-right corner of row 0: UI settings (font size cascade + reset
        # window layout) with Update FlexTool to its right.
        top_right = ttk.Frame(outer)
        top_right.grid(row=row, column=5, sticky="e", padx=5)

        # The message list's indicator, "Messages (N)" (dialogs/message_list_window.py).
        from flextool.gui.dialogs.message_list_window import MessageListController

        self.messages_btn = ttk.Button(top_right, text="Messages")
        self.messages_btn.pack(side="left", padx=(0, 5))
        self._messages = MessageListController(self, self.messages_btn)

        self.ui_settings_btn = ttk.Button(
            top_right, text="UI settings…", command=self._on_ui_settings_btn
        )
        self.ui_settings_btn.pack(side="left", padx=(0, 5))

        self.update_btn = ttk.Button(
            top_right, text="Update FlexTool…", command=self._on_update_flextool
        )
        self.update_btn.pack(side="left")

        # Debug / themes / Png settings / Execution jobs / Results viewer
        # used to occupy row 0 and a separate bottom-of-section row; both
        # now live in the side menu column to the left of the Outputs
        # table (built further below). _theme_var is created here so the
        # Project popup can refer to it, but the radio buttons themselves
        # are placed inside the side menu.
        self._theme_var = tk.StringVar(value=initial_theme)
        # Tri-state debug verbosity: "off" | "basic" | "full".  Legacy
        # boolean settings.yaml entries are normalised to one of these
        # by ``settings_io.load_project_settings``.
        self.debug_var = tk.StringVar(value="off")
        self.debug_var.trace_add("write", self._on_auto_gen_toggled)
        self.save_memory_var = tk.BooleanVar(value=False)
        self.save_memory_var.trace_add("write", self._on_auto_gen_toggled)

        # ── Solver options vars ────────────────────────────────────
        # Persisted into ProjectSettings; ExecutionManager._build_run_command
        # appends the matching CLI flag only for a setting the user
        # changed.  See ProjectSettings docstrings for the allowed value
        # sets.  The vars below back the Solver options dialog (launched
        # from the "Solver options…" button in the side menu, above the
        # Debug radio group).  Scaling and presolve hold
        # ``_SOLVER_DEFAULT`` for the dialog's "Default" entry (stored as
        # ``None``: nothing is sent).
        self.solver_log_level_var = tk.StringVar(value="normal")
        self.solver_time_limit_var = tk.IntVar(value=0)
        self.scaling_var = tk.StringVar(value=_SOLVER_DEFAULT)
        self.scaling_guard_var = tk.StringVar(value=_SOLVER_DEFAULT)
        self.presolve_var = tk.StringVar(value=_SOLVER_DEFAULT)

        for _v in (
            self.solver_log_level_var, self.solver_time_limit_var,
            self.scaling_var, self.scaling_guard_var, self.presolve_var,
        ):
            _v.trace_add("write", self._on_auto_gen_toggled)

        # ── Row 1: Section headers ───────────────────────────────────
        from flextool.gui.hover_tooltip import attach_tooltip

        row = 1
        input_lbl = ttk.Label(outer, text="Input sources", font=self._bold_font)
        input_lbl.grid(row=row, column=0, sticky="sw", pady=(10, 2))
        attach_tooltip(input_lbl, (
            f"Input files ({suffixes_text(listed_kinds())}) for FlexTool scenarios.\n"
            "\n"
            "  \u2022 Double-click to edit a source\n"
            "  \u2022 Right-click for actions (Edit, Convert, Delete)\n"
            "  \u2022 Click column headers to sort"
        ))

        # "File outputs" header sits above the bordered LabelFrame
        # below — placed in col 5 with sticky="sw" and the same left
        # padding as the box so its left edge lines up with the box.
        outputs_lbl = ttk.Label(outer, text="File outputs", font=self._bold_font)
        outputs_lbl.grid(
            row=row, column=5, sticky="sw", padx=(20, 0), pady=(4, 0)
        )
        attach_tooltip(outputs_lbl, (
            "Per-checked-executed-scenario output artefacts on disk.\n"
            "\n"
            "  • Auto-gen: produce this output automatically after\n"
            "    every scenario run.\n"
            "  • Gen.: click the ↻ to (re-)generate. ↻ = not produced\n"
            "    yet, ↻ ✓ = exists, ↻ ✗ = last run failed.\n"
            "  • Show: open the folder (or the file, for Comparison\n"
            "    SpineDB / Excel) in the system file manager.\n"
            "\n"
            "Full results are always stored as parquet files; these\n"
            "exports are derived artefacts. The result viewer does\n"
            "not depend on any of them — it reads the parquets\n"
            "directly."
        ))

        # ── Rows 2-8: Input sources tree + buttons + auto-gen + output status ──
        # --- Input sources Treeview (rows 2-8, col 0) ---
        input_frame = ttk.Frame(outer)
        input_frame.grid(row=2, column=0, rowspan=7, sticky="nsew", padx=(0, 5))
        self._list_frames = [input_frame]
        input_frame.columnconfigure(0, weight=1)
        input_frame.rowconfigure(0, weight=1)

        self.input_sources_tree = ttk.Treeview(
            input_frame,
            columns=("check", "name", "number", "status"),
            show="headings",
            selectmode="extended",
            height=8,
        )
        self.input_sources_tree.heading("check", text="▽")
        self.input_sources_tree.heading(
            "name", text="Name \u25b2",
            command=self._sort_input_by_name,
        )
        self.input_sources_tree.heading(
            "number", text="#",
            command=self._sort_input_by_number,
        )
        self.input_sources_tree.heading("status", text="")
        self.input_sources_tree.column("check", width=int(cw * 4.6), minwidth=int(cw * 4.6), stretch=False)
        self.input_sources_tree.column("name", width=cw * 25, minwidth=cw * 12)
        self.input_sources_tree.column("number", width=cw * 4, minwidth=cw * 4, stretch=False)
        self.input_sources_tree.column("status", width=cw * 3, minwidth=cw * 3, stretch=False)
        self.input_sources_tree.grid(row=0, column=0, sticky="nsew")
        # A file FlexTool cannot use (or at another data version), one without scenarios, a retired or frozen-old row, the
        # flash of a refused open, and a file outside the project (untinted).
        configure_row_tags(self.input_sources_tree, ("error", "empty", "retired", "flash_open", "external"))

        input_scroll = ttk.Scrollbar(input_frame, orient="vertical", command=self.input_sources_tree.yview)
        input_scroll.grid(row=0, column=1, sticky="ns")
        self._setup_autohide_scrollbar(self.input_sources_tree, input_scroll)

        # Checkbox click + space handled by shared CheckTreeController.
        self._input_sources_check_ctrl = CheckTreeController(
            self.input_sources_tree,
            check_column="check",
            on_toggle=self._on_input_sources_toggled,
            can_check=lambda iid: not _is_ghost_iid(iid),
        )
        self.input_sources_tree.bind("<Double-1>", self._on_input_source_dblclick)
        self.input_sources_tree.bind("<Return>", self._on_input_source_return)
        self.input_sources_tree.bind("<B1-Motion>", self._on_tree_drag_select)
        self.input_sources_tree.bind("<<TreeviewSelect>>", lambda _e: self._update_input_button_states())
        self.input_sources_tree.bind("<Button-3>", self._on_input_source_right_click)
        self.input_sources_tree.bind("<Motion>", self._on_input_source_motion)
        self.input_sources_tree.bind("<Leave>", lambda e: self._hide_input_status_tip())
        self.input_sources_tree.bind("<Shift-Up>", self._on_shift_arrow_up)
        self.input_sources_tree.bind("<Shift-Down>", self._on_shift_arrow_down)
        self.input_sources_tree.bind("<FocusIn>", self._on_tree_focus_in)

        # --- Input source buttons (col 1, rows 2-8) ---
        btn_col = 1
        self.add_source_btn = ttk.Button(
            outer, text="Add…", width=8, command=self._on_add_source
        )
        self.add_source_btn.grid(row=2, column=btn_col, sticky="nw", padx=5, pady=2)

        self.edit_source_btn = ttk.Button(
            outer, text="Edit", width=8, command=self._on_edit_source, state="disabled"
        )
        self.edit_source_btn.grid(row=4, column=btn_col, sticky="nw", padx=5, pady=2)
        self._edit_tip = attach_tooltip(self.edit_source_btn, "")

        self.convert_source_btn = ttk.Button(
            outer, text="Convert", width=8, command=self._on_convert_source, state="disabled"
        )
        self.convert_source_btn.grid(row=5, column=btn_col, sticky="nw", padx=5, pady=2)

        self.delete_source_btn = ttk.Button(
            outer, text="Delete", width=8, command=self._on_delete_source, state="disabled"
        )
        self.delete_source_btn.grid(row=6, column=btn_col, sticky="nw", padx=5, pady=2)

        self.refresh_btn = ttk.Button(
            outer, text="Refresh", width=8, command=self._on_refresh_sources
        )
        self.refresh_btn.grid(row=8, column=btn_col, sticky="nw", padx=5, pady=2)

        # --- Unified Outputs table (col 2-4, rows 2-7) ----------------
        # Columns: Output name | Auto-gen | Status | Show
        # Auto-gen is the same boolean that previously lived in the
        # separate "Auto-generate" checkbox group; the status column
        # doubles as the manual generate trigger (click to regenerate).
        self.auto_scen_plots_var = tk.BooleanVar(value=True)
        self.auto_scen_excels_var = tk.BooleanVar(value=False)
        self.auto_scen_csvs_var = tk.BooleanVar(value=True)
        self.auto_comp_plots_var = tk.BooleanVar(value=True)
        self.auto_comp_excel_var = tk.BooleanVar(value=False)
        self.auto_comp_spinedb_var = tk.BooleanVar(value=False)

        # The legacy green-tint affordance is dropped (it didn't survive the
        # move to ttk and the per-row \u21bb \u2713/\u2717 state makes it redundant).
        # sv_ttk's Card.TFrame: a themed bordered panel WITHOUT the empty-title
        # top reservation that ttk.LabelFrame imposes (~21 px), which was the
        # stubborn gap between the "File outputs" header and the first row.
        self.output_frame = ttk.Frame(outer, style="Card.TFrame", padding=(8, 2))
        self.output_frame.grid(
            row=2, column=5, rowspan=7,
            sticky="ne", padx=(20, 0), pady=0,
        )

        # Column header row uses ttk.Label so it inherits the theme.
        ttk.Label(self.output_frame, text="Output", anchor="w").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=(0, 2),
        )
        ttk.Label(self.output_frame, text="Auto-gen").grid(
            row=0, column=1, padx=(0, 8), pady=(0, 2),
        )
        # "Gen." (not "Status"): the cell is a button that (re-)generates
        # the output; the ↻ ring makes that evident. The action column header
        # is left blank — the Show/Open button labels are self-explanatory.
        ttk.Label(self.output_frame, text="Gen.").grid(
            row=0, column=2, padx=(0, 8), pady=(0, 2),
        )
        ttk.Label(self.output_frame, text="").grid(
            row=0, column=3, padx=(0, 0), pady=(0, 2),
        )

        # (display_name, key, auto_var, show_label) for each row.
        # ``show_label`` is "Show" for folder targets, "Open" for the
        # single-file Comparison Excel.
        output_info: list[tuple[str, str, tk.BooleanVar, str]] = [
            ("Scenario pngs",    "scen_plots", self.auto_scen_plots_var,  "Show"),
            ("Scenario Excels",  "scen_excel", self.auto_scen_excels_var, "Show"),
            ("Scenario csvs",    "scen_csvs",  self.auto_scen_csvs_var,   "Show"),
            ("Comparison pngs",   "comp_plots",   self.auto_comp_plots_var,   "Show"),
            ("Comparison SpineDB", "comp_spinedb", self.auto_comp_spinedb_var, "Open"),
            ("Comparison Excel",  "comp_excel",   self.auto_comp_excel_var,   "Open"),
        ]

        self.output_status_labels: dict[str, ttk.Button] = {}
        # The tooltips of the Gen. buttons (empty unless the ✓ is italic: a member ran again after the output).
        self._output_status_tips: dict[str, HoverTooltip] = {}
        self.output_action_btns: dict[str, ttk.Button] = {}
        self._spinner_timer_ids: dict[str, str] = {}

        # Display names used by status updaters; kept in sync with the
        # output_info table so renames only need to happen in one place.
        self._output_display_names: dict[str, str] = {
            key: name for name, key, _v, _s in output_info
        }

        _gen_commands: dict[str, str] = {
            "scen_plots": "_on_gen_scen_plots",
            "scen_excel": "_on_gen_scen_excel",
            "scen_csvs":  "_on_gen_scen_csvs",
            "comp_plots": "_on_gen_comp_plots",
            "comp_spinedb": "_on_gen_comp_spinedb",
            "comp_excel": "_on_gen_comp_excel",
        }
        _show_commands: dict[str, str] = {
            "scen_plots": "_on_show_scen_plots",
            "scen_excel": "_on_show_scen_excel",
            "scen_csvs":  "_on_show_scen_csvs",
            "comp_plots": "_on_show_comp_plots",
            "comp_spinedb": "_on_show_comp_spinedb",
            "comp_excel": "_on_show_comp_excel",
        }

        _row_tooltips: dict[str, str] = {
            "scen_plots": (
                "Per-scenario PNG plots written under\n"
                "output_plots/<scenario>_<source #>/.\n"
                "Layout and time ranges follow Png settings;\n"
                "the result viewer is independent of these files."
            ),
            "scen_excel": (
                "Per-scenario Excel workbook with the main result\n"
                "tables (flows, capacities, costs, …) written as\n"
                "output_excel/output_<scenario>_<source #>.xlsx."
            ),
            "scen_csvs": (
                "Per-scenario CSV exports of the result tables\n"
                "under output_csv/<scenario>_<source #>/.\n"
                "Handy for piping into other tools."
            ),
            "comp_plots": (
                "PNG plots overlaying the checked executed scenarios,\n"
                "written under output_plot_comparisons/.\n"
                "Regenerated whenever the set of checked scenarios\n"
                "changes."
            ),
            "comp_spinedb": (
                "Single SpineDB (results.sqlite) in the project root,\n"
                "holding the processed results of all executed scenarios\n"
                "as separate alternatives.\n"
                "\n"
                "Produced only during the solve — tick Auto-gen and\n"
                "(re-)run the scenarios. It cannot be regenerated from\n"
                "the stored parquet files, so the Gen. button only\n"
                "reports whether the file exists."
            ),
            "comp_excel": (
                "Single Excel workbook comparing the checked executed\n"
                "scenarios side by side, written to the project\n"
                "folder as compare_<N>_scens.xlsx."
            ),
        }

        for i, (display_name, key, auto_var, show_label) in enumerate(output_info):
            row_i = i + 1  # header is row 0
            name_lbl = ttk.Label(
                self.output_frame, text=display_name, anchor="w",
            )
            name_lbl.grid(row=row_i, column=0, sticky="w", padx=(0, 8), pady=0)
            attach_tooltip(name_lbl, _row_tooltips[key])

            cb = ttk.Checkbutton(self.output_frame, variable=auto_var)
            cb.grid(row=row_i, column=1, padx=(0, 8), pady=0)

            # "Gen." button: the recycle ring (↻) is the persistent
            # click-to-(re)generate affordance; a trailing ✓/✗ reports
            # state. Compact style keeps the row short.
            status_btn = ttk.Button(
                self.output_frame, text=_GEN_PENDING, width=4,
                style="Gen.TButton",
                command=getattr(self, _gen_commands[key]),
            )
            status_btn.grid(row=row_i, column=2, padx=(0, 8), pady=0)
            self.output_status_labels[key] = status_btn
            self._output_status_tips[key] = attach_tooltip(status_btn, "", wraplength=cw * 40)

            action_btn = ttk.Button(
                self.output_frame, text=show_label, width=5,
                style="Output.TButton",
                command=getattr(self, _show_commands[key]),
            )
            action_btn.grid(row=row_i, column=3, sticky="w", padx=(0, 0), pady=0)
            self.output_action_btns[key] = action_btn

        # Trace auto-generate vars to save settings on toggle.
        self.auto_scen_plots_var.trace_add("write", self._on_auto_gen_toggled)
        self.auto_scen_excels_var.trace_add("write", self._on_auto_gen_toggled)
        self.auto_scen_csvs_var.trace_add("write", self._on_auto_gen_toggled)
        self.auto_comp_plots_var.trace_add("write", self._on_auto_gen_toggled)
        self.auto_comp_spinedb_var.trace_add("write", self._on_auto_gen_toggled)
        self.auto_comp_excel_var.trace_add("write", self._on_auto_gen_toggled)

        # --- Side menu column (col 2): two vertical groups -------------
        # Top:    Save memory · Solver options · Debug · Png settings (rows 0-3)
        # Bottom: AI assistant · Execution jobs · Results viewer (rows 5-7,
        #         anchored to the bottom of the section, touching the divider)
        # The weighted-1 spacer row 4 in the middle absorbs the slack so the
        # two groups separate cleanly; it is never lower than one row.
        from flextool.gui.hover_tooltip import attach_tooltip as _attach_tip
        side_menu = ttk.Frame(outer)
        side_menu.grid(
            row=2, column=2, rowspan=7, sticky="nsew", padx=(20, 0), pady=2,
        )
        side_menu.rowconfigure(4, weight=1)  # stretch spacer

        self.save_memory_cb = ttk.Checkbutton(
            side_menu, text="Save memory", variable=self.save_memory_var,
        )
        self.save_memory_cb.grid(row=0, column=0, sticky="w", pady=(0, 4))
        _attach_tip(self.save_memory_cb, (
            "Run scenarios with --save-memory.\n"
            "\n"
            "Builds the LP, writes it to a temp MPS file, drops\n"
            "everything Python-side, then spawns a separate HiGHS\n"
            "subprocess to actually solve. The parent (FlexTool +\n"
            "polars data) sits idle while the child does its active-\n"
            "solve work, so the two never compound in the same process.\n"
            "\n"
            "Solve takes more time (file operations) - depends on model.\n"
            "Disables warm-LP reuse across cascade iterations\n"
            "(each sub-solve rebuilds fully).\n"
            "Try when models run out of memory."
        ))

        # ── Solver options launcher (modal dialog) ─────────────────
        # Bundles the v56 CLI knobs that don't influence results — only
        # "ways to solve".  Clicking the button opens a ``Toplevel`` modal
        # populated with four controls (Log level, Time limit, Scaling,
        # Presolve).  See ProjectSettings for the per-control defaults
        # and the dialog factory below for the control layout /
        # tooltips; ExecutionManager appends each flag only for a
        # setting the user changed.  Placed above the Debug
        # radio group so it sits with the other run-time knobs.
        self.solver_opts_btn = ttk.Button(
            side_menu, width=22,
            text="Solver options…",
            command=self._open_solver_options_dialog,
        )
        self.solver_opts_btn.grid(row=1, column=0, sticky="w", pady=(0, 4))
        _attach_tip(self.solver_opts_btn, (
            "Open the Solver options dialog.\n"
            "\n"
            "Controls how scenarios reach the solver (log verbosity,\n"
            "wall-clock limit, FlexTool autoscaler strategy,\n"
            "HiGHS presolve).\n"
            "\n"
            "These are 'ways to solve' knobs — they do not change\n"
            "the optimisation results (usually).  The thread count\n"
            "(FlexTool's processing and the solver) is set separately\n"
            "by 'Threads per run' in the Execution jobs window."
        ))

        # Debug: tri-state radio group (Off / Basic / Full).  The
        # values map 1:1 to the ``--debug={off,basic,full}`` CLI flag in
        # ``cmd_run_flextool``; ExecutionManager appends ``--csv-dump``
        # only when "Full" is selected so the heavy intermediate-CSV
        # I/O stays opt-in.
        debug_frame = ttk.Frame(side_menu)
        debug_frame.grid(row=2, column=0, sticky="w", pady=(0, 4))
        debug_label = ttk.Label(debug_frame, text="Debug:")
        debug_label.pack(side="left", padx=(0, 4))
        debug_radios: list[ttk.Radiobutton] = []
        for _text, _value in (("Off", "off"), ("Basic", "basic"), ("Full", "full")):
            rb = ttk.Radiobutton(
                debug_frame, text=_text, variable=self.debug_var,
                value=_value,
            )
            rb.pack(side="left", padx=(0, 4))
            debug_radios.append(rb)
        _attach_tip(debug_frame, (
            "Diagnostic verbosity for scenario execution.\n"
            "\n"
            "  • Off    — no extra flags.\n"
            "  • Basic  — --debug=basic: verbose memory checkpoints\n"
            "             and DEBUG-level engine logging. No tracemalloc;\n"
            "             negligible runtime overhead.\n"
            "  • Full   — --debug=full + --csv-dump: Basic plus\n"
            "             tracemalloc-backed memory diagnostics CSV\n"
            "             and retained intermediate input CSVs and\n"
            "             the results of every solve.\n"
            "             Tracemalloc instruments every Python\n"
            "             allocation and typically slows allocation-\n"
            "             heavy phases by 2-5×. Use only for\n"
            "             allocation-regression investigations."
        ))

        self.plot_menu_btn = ttk.Button(
            side_menu, text="Png settings…", width=22,
            command=self._on_plot_menu,
        )
        self.plot_menu_btn.grid(row=3, column=0, sticky="w", pady=(0, 2))
        # The spacer is at least one row high, so the two groups never touch
        # when the column has no slack (owner feedback 2026-11-08).
        side_menu.rowconfigure(
            4, weight=1, minsize=self.plot_menu_btn.winfo_reqheight() + 4,
        )

        # Row 4 is the stretch spacer; the bottom group lives in rows 5-7:
        # the AI assistant entry (row 5, built below), Execution jobs and
        # Results viewer.
        self.execution_menu_btn = ttk.Button(
            side_menu, text="Execution jobs…", width=22,
            command=self._on_execution_menu,
        )
        self.execution_menu_btn.grid(row=6, column=0, sticky="sw", pady=2)

        # Width 22 to fit the alternate label "Update view scenarios"
        # when the viewer is already open.
        self.view_results_btn = ttk.Button(
            side_menu, text="Results viewer…", width=22,
            command=self._on_view_results,
        )
        self.view_results_btn.grid(row=7, column=0, sticky="sw", pady=(2, 0))

        # "AI assistant…" with its settings button, as wide as the width-22
        # buttons below it (the Debug row makes the column itself wider).
        self._assistant.build(side_menu, row=5, align_with=self.execution_menu_btn)

        # ── Separator ────────────────────────────────────────────────
        sep = ttk.Separator(outer, orient="horizontal")
        sep.grid(row=9, column=0, columnspan=6, sticky="ew", pady=10)

        # ── Row 10: Scenario section headers ─────────────────────────
        row = 10
        avail_lbl = ttk.Label(outer, text="Available scenarios [V]", font=self._bold_font)
        avail_lbl.grid(row=row, column=0, columnspan=2, sticky="sw", pady=(0, 2))
        attach_tooltip(avail_lbl, (
            "Scenarios found in checked input sources.\n"
            "\n"
            "  \u2022 V \u2014 focus this list\n"
            "  \u2022 A \u2014 select all rows\n"
            "  \u2022 Space \u2014 check/uncheck selected\n"
            "  \u2022 Right-click for actions\n"
            "  \u2022 Click column headers to sort"
        ))

        exec_lbl = ttk.Label(outer, text="Executed scenarios [X]", font=self._bold_font)
        exec_lbl.grid(
            row=row, column=2, columnspan=4, sticky="sw", padx=(20, 0), pady=(0, 2)
        )
        attach_tooltip(exec_lbl, (
            "Scenarios with results in output_parquet/.\n"
            "\n"
            "  \u2022 X \u2014 focus this list\n"
            "  \u2022 E \u2014 check/uncheck all\n"
            "  \u2022 Space \u2014 check/uncheck selected\n"
            "  \u2022 Right-click for actions\n"
            "  \u2022 Click column headers to sort\n"
            "\n"
            "Orange: the run has warnings that change what the model did.\n"
            "Italic: the input file changed after the run.\n"
            "Hover a row for the details."
        ))

        # ── Row 11: Available scenarios Treeview ─────────────────────
        row = 11
        # Make the scenario rows expand vertically
        outer.rowconfigure(row, weight=1)

        avail_frame = ttk.Frame(outer)
        avail_frame.grid(row=row, column=0, columnspan=2, sticky="nsew", padx=(0, 5))
        self._list_frames.append(avail_frame)
        avail_frame.columnconfigure(0, weight=1)
        avail_frame.rowconfigure(0, weight=1)

        self.available_tree = ttk.Treeview(
            avail_frame,
            columns=("check", "source_num", "scenario_name"),
            show="headings",
            selectmode="extended",
            height=8,
        )
        self.available_tree.heading("check", text="▽")
        self.available_tree.heading(
            "source_num", text="#",
            command=self._sort_available_by_number,
        )
        self.available_tree.heading(
            "scenario_name", text="Scenario \u25b2",
            command=self._sort_available_by_name,
        )
        self.available_tree.column("check", width=int(cw * 3.45), minwidth=int(cw * 3.45), stretch=False)
        self.available_tree.column("source_num", width=cw * 3, minwidth=cw * 3, stretch=False)
        self.available_tree.column("scenario_name", width=cw * 25, minwidth=cw * 12, stretch=True)
        self.available_tree.grid(row=0, column=0, sticky="nsew")
        # Over the empty list while the project has input sources and none is ticked (_update_available_scenarios).
        self.available_hint = ttk.Label(avail_frame, text=AVAILABLE_HINT)

        avail_scroll = ttk.Scrollbar(avail_frame, orient="vertical", command=self.available_tree.yview)
        avail_scroll.grid(row=0, column=1, sticky="ns")
        self._setup_autohide_scrollbar(self.available_tree, avail_scroll)

        self._available_check_ctrl = CheckTreeController(
            self.available_tree,
            check_column="check",
            on_toggle=self._on_available_toggled,
        )
        configure_row_tags(self.available_tree, (EDITING_SOURCE_TAG,))
        self.available_tree.bind("<Motion>", self._on_available_motion, add="+")
        self.available_tree.bind("<Leave>", lambda _e: self._hide_available_row_tip(), add="+")
        self.available_tree.bind("<B1-Motion>", self._on_tree_drag_select)
        self.available_tree.bind("<Button-3>", self._on_available_right_click)
        self.available_tree.bind("<Shift-Up>", self._on_shift_arrow_up)
        self.available_tree.bind("<Shift-Down>", self._on_shift_arrow_down)
        self.available_tree.bind("<FocusIn>", self._on_tree_focus_in)

        # ── Row 11: Executed scenarios Treeview ──────────────────────
        exec_frame = ttk.Frame(outer)
        exec_frame.grid(row=row, column=2, columnspan=4, sticky="nsew", padx=(20, 0))
        self._list_frames.append(exec_frame)
        exec_frame.columnconfigure(0, weight=1)
        exec_frame.rowconfigure(0, weight=1)

        self.executed_tree = ttk.Treeview(
            exec_frame,
            columns=("check", "source_num", "scenario_name", "view", "timestamp"),
            show="headings",
            selectmode="extended",
            height=8,
        )
        self.executed_tree.heading("check", text="▽")
        self.executed_tree.heading(
            "source_num", text="#",
            command=self._sort_executed_by_number,
        )
        self.executed_tree.heading(
            "scenario_name", text="Scenario \u25b2",
            command=self._sort_executed_by_name,
        )
        self.executed_tree.heading("view", text="")
        self.executed_tree.heading(
            "timestamp", text="Timestamp",
            command=self._sort_executed_by_timestamp,
        )
        self.executed_tree.column("check", width=int(cw * 3.45), minwidth=int(cw * 3.45), stretch=False)
        self.executed_tree.column("source_num", width=cw * 3, minwidth=cw * 3, stretch=False)
        self.executed_tree.column("scenario_name", width=cw * 29, minwidth=cw * 12, stretch=True)
        self.executed_tree.column("view", width=cw * 3, minwidth=cw * 3, stretch=False, anchor="center")
        self.executed_tree.column("timestamp", width=int(cw * 24.7), minwidth=int(cw * 24.7), stretch=False)
        self.executed_tree.grid(row=0, column=0, sticky="nsew")

        # No row-level tag for View — Treeview tags color the entire row.
        # "orphan": executed scenarios whose source number does not match any current input source (its source was
        # deleted), greyed so the user can see them and decide whether to delete the outputs.  Rows whose latest
        # run did not succeed (run record) cannot be checked and ▶ opens the run's log; the check column shows ✗
        # (failed, interrupted, killed, crashed, abandoned), … (running) or – (no parquet).  A usable run with
        # warnings that change what the model did is orange; one whose input file changed after it is italic (the
        # tooltip says which).
        configure_row_tags(self.executed_tree, ("orphan", "run_failed", "run_running", "run_no_results", "warned",
                                                "input_changed"))

        exec_scroll = ttk.Scrollbar(exec_frame, orient="vertical", command=self.executed_tree.yview)
        exec_scroll.grid(row=0, column=1, sticky="ns")
        self._setup_autohide_scrollbar(self.executed_tree, exec_scroll)

        self.executed_tree.bind("<Button-1>", self._on_executed_click)
        self.executed_tree.bind("<B1-Motion>", self._on_tree_drag_select)
        # CheckTreeController bound after the legacy click handler so the
        # legacy handler's "view" column branch still runs first; the
        # controller's <Button-1> early-returns on non-check columns.
        self._executed_check_ctrl = CheckTreeController(
            self.executed_tree,
            check_column="check",
            on_toggle=self._on_executed_toggled,
            can_check=self._executed_row_checkable,
        )
        self.executed_tree.bind("<Motion>", self._on_executed_motion, add="+")
        self.executed_tree.bind("<Leave>", lambda _e: self._hide_executed_state_tip(), add="+")
        self.executed_tree.bind("<<TreeviewSelect>>", self._on_executed_selection_changed)
        self.executed_tree.bind("<Button-3>", self._on_executed_right_click)
        self.executed_tree.bind("<Shift-Up>", self._on_shift_arrow_up)
        self.executed_tree.bind("<Shift-Down>", self._on_shift_arrow_down)
        self.executed_tree.bind("<FocusIn>", self._on_tree_focus_in)

        # ── Row 12: Bottom action buttons ────────────────────────────
        row = 12
        bottom_left = ttk.Frame(outer)
        bottom_left.grid(row=row, column=0, columnspan=5, sticky="w", pady=(8, 0))

        self.select_all_btn = ttk.Button(
            bottom_left, text="Select all [A]",
            command=self._select_all_available,
        )
        self.select_all_btn.grid(row=0, column=0, padx=(0, 10))

        self.check_btn = ttk.Button(
            bottom_left, text="Check/uncheck\nselected [Space]",
            command=self._on_check_selected,
        )
        self.check_btn.grid(row=0, column=1, padx=(0, 10))

        self.add_to_execution_btn = ttk.Button(
            bottom_left, text=run_button_text(0),
            command=self._on_add_to_execution,
        )
        self.add_to_execution_btn.grid(row=0, column=2, padx=(0, 10))

        self.calibrate_btn = ttk.Button(
            bottom_left, text="Calibrate\ninvestments…",
            command=self._open_calibrate_dialog,
        )
        self.calibrate_btn.grid(row=0, column=3, padx=(0, 10))

        # The progress of the execution list (``_update_progress``): the queue on the first line, the outcomes on
        # the second, the failed count red.  A click opens the Execution jobs window.  The first line keeps room
        # for 24 characters, so the window is wide enough for the counts before the first job (it does not
        # resize itself when they appear).
        progress = ttk.Frame(bottom_left, cursor="hand2")
        progress.grid(row=0, column=4, sticky="w")
        self._progress_queue_label = ttk.Label(progress, cursor="hand2", width=24)
        self._progress_queue_label.grid(row=0, column=0, sticky="w")
        ends = ttk.Frame(progress, cursor="hand2")
        ends.grid(row=1, column=0, sticky="w")
        self._progress_ends_label = ttk.Label(ends, cursor="hand2", padding=0)
        self._progress_ends_label.pack(side="left")
        self._progress_failed_label = ttk.Label(ends, cursor="hand2", foreground="#d9534f", padding=0)
        self._progress_failed_label.pack(side="left")
        self._progress_shown: list[tuple[str, bool]] = []
        for widget in (progress, ends, self._progress_queue_label, self._progress_ends_label,
                       self._progress_failed_label):
            widget.bind("<Button-1>", lambda _e: self._on_execution_menu())
            attach_tooltip(widget, "The jobs of the execution list.  Click to open the Execution jobs window.")

        bottom_right = ttk.Frame(outer)
        bottom_right.grid(row=row, column=5, columnspan=2, sticky="e", pady=(8, 0))

        self.check_executed_btn = ttk.Button(
            bottom_right, text="Check/uncheck\nall [E]",
            command=self._on_check_executed,
        )
        self.check_executed_btn.grid(row=0, column=0, padx=(0, 10))

        self.delete_results_btn = ttk.Button(
            bottom_right, text="Delete selected\nresults irrevocably",
            command=self._on_delete_results,
        )
        self.delete_results_btn.grid(row=0, column=1)

        # ── Keyboard shortcuts ──────────────────────────────────────
        self.bind_all("<Alt-Key-c>", lambda e: self._on_check_selected())
        self.bind_all("<F9>", lambda e: self._on_add_to_execution())
        self.bind_all("<Control-Key-a>", self._on_ctrl_a)
        self.bind_all("<Control-Key-A>", self._on_ctrl_a)
        # In a text field (here and in every dialog) Ctrl+A selects all of its text instead.
        from flextool.gui.text_fields import install_select_all
        install_select_all(self)
        # The single keys work from every widget of the main window (bound on the root's tag, which only the main
        # window's widgets carry, so other windows and dialogs never get them), except while typing in a text
        # entry (_is_text_entry): 'a' selects all available scenarios, space checks / unchecks the selected
        # available scenarios, 'e' all executed scenarios, 'v' / 'x' focus the available / executed list.
        for sequence, action in (
            ("<Key-a>", self._select_all_available), ("<Key-A>", self._select_all_available),
            ("<Key-space>", self._on_check_selected),
            ("<Key-e>", self._on_check_executed), ("<Key-E>", self._on_check_executed),
            ("<Key-v>", lambda: self._focus_tree(self.available_tree)),
            ("<Key-x>", lambda: self._focus_tree(self.executed_tree)),
        ):
            self.bind(sequence, lambda e, act=action: self._on_main_window_key(e, act))

        # ── Window close handler ─────────────────────────────────────
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # When the application is re-activated (Alt-Tab back, un-minimize,
        # etc.) the ttk selection draws dim until a widget is repainted.
        # Nudge each tree's selection to force it to re-render with the
        # focused (blue) colors immediately.
        self.bind("<FocusIn>", self._on_main_focus_in)

        # Track DPI changes when the window moves between monitors.
        # Tk does not re-flow widgets on scaling changes, so we limit
        # ourselves to refreshing font sizes — a partial fix that beats
        # leaving the user with frozen-tiny or frozen-huge text until they
        # restart FlexTool.
        from flextool.gui.ui_metrics import monitor_dpi
        self._last_dpi = monitor_dpi(self)
        self.bind("<Configure>", self._on_main_configure, add="+")

        # ── Window sizing: compute from actual widget layout ─────────
        self.update_idletasks()
        cw = self._char_width
        nat_width = self.winfo_reqwidth()
        nat_height = self.winfo_reqheight()
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        # Confine the default to the primary monitor: winfo_screenwidth/height
        # span ALL monitors, and +0+0 is the top-left of the *virtual* desktop
        # — which need not lie on any real monitor in a multi-monitor layout
        # (e.g. monitors of differing heights). screeninfo gives the primary
        # monitor's own origin and size; fall back to virtual +0+0 when it is
        # unavailable.
        from flextool.gui.ui_metrics import (
            monitor_signature,
            primary_monitor_bounds,
            resolve_saved_geometry,
        )
        prim = primary_monitor_bounds()
        if prim is not None:
            mon_x, mon_y, mon_w, mon_h = prim
        else:
            mon_x, mon_y, mon_w, mon_h = 0, 0, screen_w, screen_h
        # Width: the natural layout width, but never wider than the monitor.
        # Without this clamp a DPI-aware layout whose natural width exceeds a
        # small (e.g. laptop) display runs off-screen, and the weight=1 spacer
        # columns stretch the content apart instead of staying compact.
        # Height: fill the monitor minus taskbar space so the tree lists show
        # as many rows as fit — extra height becomes more rows, not whitespace;
        # never taller than the monitor (large text on a 768-px screen), where
        # the tree lists give up rows and the buttons below them stay visible.
        win_width = min(nat_width, mon_w)
        win_height = min(max(nat_height, mon_h - lh * 4), mon_h)
        self.geometry(f"{win_width}x{win_height}+{mon_x}+{mon_y}")
        # minsize must also stay within the screen, or the window can't be
        # shrunk to fit and the WM may re-inflate it past the display edge.
        self.minsize(min(nat_width, mon_w), min(nat_height, mon_h))

        # Restore the saved geometry for the current monitor configuration
        # (the user's last manual placement on this layout), overriding the
        # default above. Clamped against the full virtual desktop.
        clamped = resolve_saved_geometry(
            self.global_settings.main_window_geometry,
            monitor_signature(self),
            screen_w, screen_h,
            min_w=min(nat_width, mon_w), min_h=lh * 20,
        )
        if clamped is not None:
            try:
                self.geometry(clamped)
            except tk.TclError:
                pass

        # ── Startup logic ────────────────────────────────────────────
        self._show_project_lists(False)  # until a project opens
        self._startup()
        self._poll_progress()

    # ── Auto-hide scrollbar helper ──────────────────────────────────

    @staticmethod
    def _setup_autohide_scrollbar(
        tree: ttk.Treeview,
        scrollbar: ttk.Scrollbar,
    ) -> None:
        """Configure *scrollbar* to appear only when *tree* content overflows.

        The scrollbar must already be placed via ``grid()``.  Its grid
        configuration is captured once so that ``grid_remove()`` /
        ``grid(**info)`` can toggle visibility without losing placement.
        """
        grid_info: dict = scrollbar.grid_info()

        def _on_scroll_set(first: str, last: str) -> None:
            scrollbar.set(first, last)
            if float(first) <= 0.0 and float(last) >= 1.0:
                scrollbar.grid_remove()
            else:
                scrollbar.grid(**grid_info)

        tree.configure(yscrollcommand=_on_scroll_set)
        # Hide immediately if nothing to scroll yet
        scrollbar.grid_remove()

    def post_to_main(self, fn, *args) -> None:
        """Run ``fn(*args)`` on the Tk main thread.

        Thread-safe and does not touch Tk, so it is the safe way for worker
        threads to schedule GUI work (unlike ``self.after`` / any Tk call,
        which must only be used from the main thread).
        """
        self._main_thread_queue.put((fn, args))

    def _pump_main_thread_queue(self) -> None:
        """Drain queued worker→main callbacks on the main thread, then reschedule."""
        try:
            while True:
                fn, args = self._main_thread_queue.get_nowait()
                try:
                    fn(*args)
                except Exception:
                    logger.exception("main-thread task failed")
        except queue.Empty:
            pass
        self.after(50, self._pump_main_thread_queue)
