"""Non-modal Toplevel window for managing FlexTool scenario executions."""

from __future__ import annotations

import logging
import os
import tkinter as tk
from collections.abc import Iterable
from tkinter import ttk

from flextool.gui._menus import popup_at_pointer
from flextool.gui.execution_manager import ExecutionJob, ExecutionManager, JobStatus, JobType
from flextool.gui.hover_tooltip import attach_tooltip
from flextool.gui.platform_utils import resolve_theme
from flextool.gui.row_colours import configure_row_tags
from flextool.gui.log_view import LogView
from flextool.gui.text_fields import accept_numbers

#: Hover text of the "Threads per run" setting.
THREADS_PER_RUN_TIP = (
    "Used by FlexTool's data processing and by the solver for each run;\n"
    "runs executed in parallel each use this many.\n"
    "It sets every solver's thread count (HiGHS, Gurobi, CPLEX, Xpress, COPT),\n"
    "over the value in the solver's option file."
)

logger = logging.getLogger(__name__)

# Status icons for the scenarios list.
# Restricted to glyphs that render in the default Windows Tk fonts: the
# check/ballot marks (U+2713/2717), the Geometric Shapes block (U+25xx) and
# the ellipsis.  A waiting job is "…", not a square: the lists of the main
# window draw an unchecked box as ☐ (check_tree.py), and a waiting job is a
# state, not something to tick.
_STATUS_ICONS: dict[JobStatus, str] = {
    JobStatus.SUCCESS: "\u2713",   # ✓
    JobStatus.FAILED: "\u2717",    # ✗
    JobStatus.RUNNING: "\u25b6",   # running / active
    JobStatus.PENDING: "\u2026",   # … waiting to run
    JobStatus.KILLED: "\u2717",    # ✗
}


#: The jobs list's ttk style (``ExecutionWindow._paint_selection``).
_JOBS_STYLE = "Jobs.Treeview"
#: The job rows' tags: failed or killed (red), forced pending (amber; they bypass the memory check) and a finished
#: run with warnings that change what the model did (orange), coloured per theme (``row_colours.ROW_TAG_STYLES``).
_ROW_TAGS = ("failed", "forced", "warned")
#: The text colour of the selected forms of the job rows' tags, lighter on the selection's blue (the same in both
#: themes).
_SELECTED_FG = {
    "sel": "#ffffff",
    "failed_sel": "#ffb3b3",
    "forced_sel": "#ffe08a",
    "warned_sel": "#ffd0a0",
}


def progress_parts(jobs: Iterable[ExecutionJob]) -> list[tuple[str, bool]]:
    """The progress of the execution list as its parts, those that are not 0, in this order: "N to run",
    "N running", "N done", "N stopped" (stopped from the window) and "N failed" (failed, or stopped by the memory
    guard), each with whether it is the failed part (drawn red).  The main window shows them beside its run
    button and the Execution window in its status line."""
    counts = dict.fromkeys(("to run", "running", "done", "stopped", "failed"), 0)
    for job in jobs:
        if job.status is JobStatus.PENDING:
            counts["to run"] += 1
        elif job.status is JobStatus.RUNNING:
            counts["running"] += 1
        elif job.status is JobStatus.SUCCESS:
            counts["done"] += 1
        elif job.status is JobStatus.KILLED and not job.killed_for_memory:
            counts["stopped"] += 1
        else:
            counts["failed"] += 1
    return [(f"{n} {word}", word == "failed") for word, n in counts.items() if n]


#: Between the parts of the progress line.
PROGRESS_SEPARATOR = " \u00b7 "


def _format_status_text(status: dict, jobs: Iterable[ExecutionJob]) -> str:
    """The status line: the progress (:func:`progress_parts`), then the dispatcher's threads and memory, and a
    memory limit or a guard that is off.  Jobs waiting for a free thread are the normal queue: their count says
    it."""
    progress = PROGRESS_SEPARATOR.join(text for text, _failed in progress_parts(jobs))
    base = (
        f"{status['running']}/{status['max_threads']} threads | "
        f"{status['used_gb']:.1f}/{status['total_gb']:.1f} GB"
    )
    if progress:
        base = f"{progress} | {base}"
    if not status.get('memory_guard', True):
        base += " | Memory guard OFF"
    if status['pending'] > 0 and status.get('pip_running'):
        base += " | Waits until FlexTool's packages are changed"
    elif status['pending'] > 0 and status['memory_limited'] and not status['thread_limited']:
        base += " | Memory limited"
    return base


def _limit_status_color(status: dict, theme: str) -> str | None:
    """Return a foreground colour for a real limit: waiting jobs held back by free memory, or the memory guard
    off.  A queue waiting for a free thread is normal and keeps the normal colour.

    ``theme`` is the theme the window uses ("dark" / "light", ``platform_utils.resolve_theme``).  Returns
    ``None`` when no limit is active so the caller can clear the override.
    """
    # A disabled memory guard is a standing safety warning, independent of
    # whether any job is currently being held back.
    guard_off = not status.get('memory_guard', True)
    held = (status.get('pending', 0) > 0 and status.get('memory_limited')
            and not status.get('thread_limited'))
    if not (guard_off or held):
        return None
    return "#c62828" if theme == "light" else "#ff6b6b"


class ExecutionWindow(tk.Toplevel):
    """Non-modal window for monitoring and controlling scenario executions.

    This window coexists with the main window -- it never calls
    ``grab_set()`` or ``wait_window()``.
    """

    _FORCE_TIP = (
        "Start the selected queued scenario(s) even when the queue says\n"
        "\"Memory limited\". The memory estimate is a precaution based on\n"
        "earlier runs and can be too conservative — forcing tells FlexTool\n"
        "to admit the job anyway, ahead of the reserve check.\n"
        "\n"
        "Click again to cancel the force flag while the job is still queued.\n"
        "\n"
        "Forcing only bypasses the start-time reserve check; it does not\n"
        "raise the parallel-job limit, and the memory watchdog still runs —\n"
        "if the system genuinely runs out of memory a forced job can still\n"
        "be killed. The normal memory limiting resumes automatically once\n"
        "the forced scenarios finish."
    )

    def __init__(
        self,
        parent: tk.Tk,
        execution_mgr: ExecutionManager,
        global_settings=None,
    ) -> None:
        super().__init__(parent)
        self.title("Execution Jobs")

        self._mgr = execution_mgr
        self._global_settings = global_settings
        self._viewed_job_id: int | None = None
        # Track how many stdout lines we have already displayed per job
        # so that we only append new lines on each poll cycle.
        self._displayed_counts: dict[int, int] = {}
        # Guard flag to suppress <<TreeviewSelect>> events fired by
        # programmatic selection_set inside _refresh_job_list.
        self._refreshing_list: bool = False
        # The rows the job list shows (id, values, tags), so a poll that changes nothing leaves the tree alone.
        self._job_rows: list[tuple[str, tuple, tuple[str, ...]]] = []
        # Coalesce the per-stdout-line refresh requests into at most one
        # rebuild per idle cycle. Without this, a streaming job floods the
        # event loop with after() callbacks and starves mouse/keyboard input
        # (the log becomes unselectable / uncopyable while output streams).
        self._refresh_scheduled: bool = False
        # ── Font metrics for DPI-aware sizing ────────────────────────
        from flextool.gui.ui_metrics import get_metrics
        _metrics = get_metrics(self)
        cw: int = _metrics.cw
        lh: int = _metrics.lh
        self._char_width = cw
        # Use the named-font string so live size changes reach tk.Text.
        self._mono_font = "TkFixedFont"

        # ── Window sizing & positioning ────────────────────────────────
        self._line_height = lh
        self.minsize(cw * 70, lh * 20)

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # ── Top: the settings, their names on one row and the controls under them ──
        # Two rows rather than one long row: the single row needed about 1650 px at 100 % and was cut off on
        # 1366-px screens.
        top_frame = self._top_frame = ttk.Frame(self, padding=(10, 5))
        top_frame.grid(row=0, column=0, sticky="w")

        def _place(column: int, label: tk.Widget, control: tk.Widget) -> None:
            pad = (0, 0) if column == 0 else (18, 0)
            label.grid(row=0, column=column, sticky="w", padx=pad)
            control.grid(row=1, column=column, sticky="w", padx=pad, pady=(2, 0))

        workers_label = ttk.Label(top_frame, text="Max. parallel executions")

        cpu = os.cpu_count() or 2
        # ProjectSettings.max_workers is the source of truth.  The
        # ExecutionManager already seeds itself from it at construction
        # time, so just clamp into the spinbox range.
        initial = max(1, min(cpu * 2, self._mgr.max_workers))
        self._max_workers_var = tk.IntVar(value=initial)
        self._max_workers_spin = ttk.Spinbox(
            top_frame,
            from_=1,
            to=cpu * 2,
            textvariable=self._max_workers_var,
            width=4,
            command=self._on_max_workers_changed,
        )
        _place(0, workers_label, self._max_workers_spin)
        accept_numbers(self._max_workers_spin)
        # Sync on Enter key and focus-out (command only fires on arrow clicks)
        self._max_workers_spin.bind("<Return>", lambda e: self._on_max_workers_changed())
        self._max_workers_spin.bind("<FocusOut>", lambda e: self._on_max_workers_changed())
        # Also sync the spinbox to the current manager value
        self._max_workers_var.set(self._mgr.max_workers)

        # Threads per run (stored as execution_limits.max_cores_per_job; sent as --threads)
        threads_label = ttk.Label(top_frame, text="Threads per run")

        limits = self._mgr.execution_limits
        initial_cores = limits.max_cores_per_job if limits.max_cores_per_job > 0 else 1
        self._cores_per_job_var = tk.IntVar(value=initial_cores)
        self._cores_per_job_spin = ttk.Spinbox(
            top_frame,
            from_=1,
            to=cpu * 2,
            textvariable=self._cores_per_job_var,
            width=4,
            command=self._on_cores_per_job_changed,
        )
        _place(1, threads_label, self._cores_per_job_spin)
        accept_numbers(self._cores_per_job_spin)
        self._cores_per_job_spin.bind("<Return>", lambda e: self._on_cores_per_job_changed())
        self._cores_per_job_spin.bind("<FocusOut>", lambda e: self._on_cores_per_job_changed())
        attach_tooltip(threads_label, THREADS_PER_RUN_TIP)
        attach_tooltip(self._cores_per_job_spin, THREADS_PER_RUN_TIP)

        # Memory budget per job (soft target; used to pick a victim under global pressure)
        mem_label = ttk.Label(top_frame, text="Memory budget/job (GB, 0=auto)")

        initial_cap = limits.memory_cap_per_job_gb
        self._mem_cap_var = tk.DoubleVar(value=initial_cap)
        self._mem_cap_spin = ttk.Spinbox(
            top_frame,
            from_=0.0,
            to=4096.0,
            increment=1.0,
            textvariable=self._mem_cap_var,
            width=6,
            command=self._on_mem_cap_changed,
        )
        _place(2, mem_label, self._mem_cap_spin)
        accept_numbers(self._mem_cap_spin, decimals=True)
        self._mem_cap_spin.bind("<Return>", lambda e: self._on_mem_cap_changed())
        self._mem_cap_spin.bind("<FocusOut>", lambda e: self._on_mem_cap_changed())

        _budget_tip = (
            "Default budget for each job. Soft target — jobs are allowed to\n"
            "exceed it when the system has memory to spare. Only enforced\n"
            "when free RAM drops below the reserve and swap has grown past\n"
            "the allowance: the watchdog then kills whichever running job is\n"
            "most over its budget.\n"
            "\n"
            "0 = auto: after a scenario has been run successfully, its\n"
            "measured peak (×1.05 safety margin) becomes its budget for the\n"
            "next run, persisted in the project's settings.yaml. Scenarios\n"
            "that haven't been run yet fall back to:\n"
            "    (system memory − reserve) ÷ max parallel jobs."
        )
        attach_tooltip(mem_label, _budget_tip)
        attach_tooltip(self._mem_cap_spin, _budget_tip)

        # Memory guard master switch (session-only; never persisted)
        self._memory_guard_var = tk.BooleanVar(value=self._mgr.memory_guard_enabled)
        guard_label = ttk.Label(top_frame, text="Memory guard")
        self._memory_guard_chk = ttk.Checkbutton(
            top_frame,
            text="On",
            variable=self._memory_guard_var,
            command=self._on_memory_guard_toggled,
        )
        _place(3, guard_label, self._memory_guard_chk)

        _guard_tip = (
            "Lets the watchdog KILL a running scenario when the system\n"
            "genuinely runs out of memory (this session only — never saved;\n"
            "back ON next time you open the project).\n"
            "\n"
            "ON (default): if free RAM drops below Min free RAM and swap\n"
            "grows past Allow swap, the most over-budget run is killed to\n"
            "keep the machine alive.\n"
            "\n"
            "OFF: nothing is ever killed for memory. This does NOT change\n"
            "how many runs start — the memory limit on starting still\n"
            "applies (Min free RAM stays in effect). To start a specific\n"
            "queued scenario past that limit, use \"Force start selected\"\n"
            "instead, as a deliberate per-job decision. Allow swap below\n"
            "becomes non-binding (greyed out) since it only ever gated\n"
            "killing.\n"
            "\n"
            "With the guard off the OS may still keep the machine alive by\n"
            "swapping, but expect a considerable slow-down, and a true\n"
            "runaway can OOM-crash FlexTool or other applications."
        )
        attach_tooltip(guard_label, _guard_tip)
        attach_tooltip(self._memory_guard_chk, _guard_tip)

        # Min free RAM
        min_free_label = ttk.Label(top_frame, text="Min free RAM (GB)")

        initial_reserve = limits.system_reserve_gb
        self._min_free_var = tk.DoubleVar(value=initial_reserve)
        self._min_free_spin = ttk.Spinbox(
            top_frame,
            from_=0.0,
            to=64.0,
            increment=1.0,
            textvariable=self._min_free_var,
            width=5,
            command=self._on_min_free_changed,
        )
        _place(4, min_free_label, self._min_free_spin)
        accept_numbers(self._min_free_spin, decimals=True)
        self._min_free_spin.bind("<Return>", lambda e: self._on_min_free_changed())
        self._min_free_spin.bind("<FocusOut>", lambda e: self._on_min_free_changed())

        _min_free_tip = (
            "Floor for system free memory. The watchdog only acts when\n"
            "BOTH this floor is breached AND the swap allowance is\n"
            "exhausted. As long as free RAM stays above this threshold,\n"
            "no job is killed.\n"
            "\n"
            "Together with the swap allowance, this keeps FlexTool from\n"
            "triggering a system-wide OOM that would take down other\n"
            "applications (browser, editor, etc.)."
        )
        attach_tooltip(min_free_label, _min_free_tip)
        attach_tooltip(self._min_free_spin, _min_free_tip)

        # Allow swap
        swap_label = self._swap_label = ttk.Label(top_frame, text="Allow swap (GB)")

        initial_swap = limits.swap_allowance_gb
        self._swap_allow_var = tk.DoubleVar(value=initial_swap)
        self._swap_allow_spin = ttk.Spinbox(
            top_frame,
            from_=0.0,
            to=512.0,
            increment=1.0,
            textvariable=self._swap_allow_var,
            width=5,
            command=self._on_swap_allow_changed,
        )
        _place(5, swap_label, self._swap_allow_spin)
        accept_numbers(self._swap_allow_spin, decimals=True)
        self._swap_allow_spin.bind("<Return>", lambda e: self._on_swap_allow_changed())
        self._swap_allow_spin.bind("<FocusOut>", lambda e: self._on_swap_allow_changed())

        _swap_tip = (
            "How much swap growth to tolerate while free RAM is below\n"
            "the reserve. Measured as growth since FlexTool started\n"
            "(pre-existing system swap is ignored).\n"
            "\n"
            "Plenty of free RAM ⇒ swap growth is harmless and never\n"
            "triggers a kill. Only when BOTH free RAM dips below the\n"
            "reserve AND swap growth has reached this allowance does\n"
            "the watchdog kill the most-over-budget running job.\n"
            "\n"
            "0 = no swap headroom: kill as soon as free RAM dips\n"
            "below the reserve. Allowing swap (>0) gives the system\n"
            "room to absorb pressure while large models complete, but\n"
            "they will run much slower because pages move between\n"
            "RAM and disk."
        )
        attach_tooltip(swap_label, _swap_tip)
        attach_tooltip(self._swap_allow_spin, _swap_tip)

        # Grey out the reserve/swap controls if the guard starts off
        # (carried over from a prior window in the same session).
        self._update_guard_dependent_states()

        # ── Horizontal PanedWindow for Jobs / Progress ─────────────────
        self._paned = ttk.PanedWindow(self, orient="horizontal")
        self._paned.grid(row=1, column=0, sticky="nsew", padx=10, pady=5)
        # Don't let the Jobs pane shrink below this — ttk.PanedWindow
        # with weight=0 on the left and weight=1 on the right will
        # squeeze the Jobs pane to near-zero when the window is first
        # resized narrower than the Progress pane's minimum and then
        # widened again.
        self._jobs_min_width: int = cw * 30
        # First-open default: 3× the minimum, so the Jobs columns fit
        # without horizontal scrolling. Overridden by the saved sash
        # (exec_jobs_sash) when there is one.
        self._jobs_default_width: int = cw * 90
        self._paned.bind("<Configure>", self._enforce_jobs_min_width)

        # ── Jobs list (left) ──────────────────────────────────────────
        left_frame = ttk.LabelFrame(self._paned, text="Jobs", padding=5)
        self._paned.add(left_frame, weight=0)
        left_frame.rowconfigure(0, weight=1)
        left_frame.columnconfigure(0, weight=1)

        self._job_tree = ttk.Treeview(
            left_frame,
            columns=("status", "source", "scenario", "peak", "timestamp"),
            show="headings",
            selectmode="extended",
            style=_JOBS_STYLE,
        )
        # The jobs list's own style maps no foreground for selected rows, so a selected failed row keeps a red
        # tint (its "_sel" tag; ``_paint_selection``) instead of the white every selected row gets elsewhere.
        ttk.Style(self).map(_JOBS_STYLE, foreground=[("disabled", "#888888")])
        configure_row_tags(self._job_tree, _ROW_TAGS)
        for tag, colour in _SELECTED_FG.items():
            self._job_tree.tag_configure(tag, foreground=colour)
        self._job_tree.heading("status", text="")
        self._job_tree.heading("source", text="#")
        self._job_tree.heading("scenario", text="Scenario")
        self._job_tree.heading("peak", text="Peak GB")
        self._job_tree.heading("timestamp", text="Timestamp")

        self._job_tree.column("status", width=cw * 4, minwidth=cw * 4, stretch=False)
        self._job_tree.column("source", width=cw * 4, minwidth=cw * 3, stretch=False)
        self._job_tree.column("scenario", width=cw * 20, minwidth=cw * 10, stretch=True)
        self._job_tree.column("peak", width=int(cw * 8.8), minwidth=int(cw * 8.8), stretch=False)
        self._job_tree.column("timestamp", width=int(cw * 23.4), minwidth=int(cw * 23.4), stretch=False)

        self._job_tree.grid(row=0, column=0, sticky="nsew")

        job_scroll = ttk.Scrollbar(left_frame, orient="vertical", command=self._job_tree.yview)
        job_scroll.grid(row=0, column=1, sticky="ns")
        self._setup_autohide_scrollbar(self._job_tree, job_scroll)

        self._job_tree.bind("<<TreeviewSelect>>", self._on_job_selected)
        self._job_tree.bind("<B1-Motion>", self._on_drag_select)
        # Right-click context menu (Button-2 on macOS, Button-3 elsewhere)
        self._context_menu = tk.Menu(self._job_tree, tearoff=0)
        self._job_tree.bind("<Button-3>", self._on_tree_context_menu)
        self._job_tree.bind("<Button-2>", self._on_tree_context_menu)

        # ── Progress panel (right) ───────────────────────────────────
        right_frame = ttk.LabelFrame(self._paned, text="Progress", padding=5)
        self._paned.add(right_frame, weight=1)
        right_frame.rowconfigure(0, weight=1)
        right_frame.columnconfigure(0, weight=1)

        self._output_text = tk.Text(
            right_frame,
            wrap="char",
            font=self._mono_font,
        )
        self._output_text.grid(row=0, column=0, sticky="nsew")
        # Keep the widget editable (state='normal') so text selection and
        # Ctrl+C work reliably on all platforms, but block keyboard input.
        self._output_text.bind("<Key>", self._on_key_press)
        # Colouring, wrapping (at the window, never below 100 columns),
        # warning-code links and folded solve-summary rows (log_view.py).
        # Its state machines restart whenever the viewed job changes (the
        # log is re-rendered from scratch).
        self._log_view = LogView(self._output_text)
        self._log_view.configure_tags()

        # Right-click context menu (Copy / Select all) on the log.
        self._output_menu = tk.Menu(self._output_text, tearoff=0)
        self._output_menu.add_command(label="Copy", command=self._on_copy_log)
        self._output_menu.add_command(label="Select all", command=self._on_select_all_log)
        self._output_text.bind("<Button-3>", self._show_output_menu)

        out_vscroll = ttk.Scrollbar(right_frame, orient="vertical", command=self._output_text.yview)
        self._output_text.configure(yscrollcommand=out_vscroll.set)
        out_vscroll.grid(row=0, column=1, sticky="ns")

        out_hscroll = ttk.Scrollbar(right_frame, orient="horizontal", command=self._output_text.xview)
        self._output_text.configure(xscrollcommand=out_hscroll.set)
        out_hscroll.grid(row=1, column=0, sticky="ew")

        # ── Buttons row ──────────────────────────────────────────────
        btn_frame = self._btn_frame = ttk.Frame(self, padding=(10, 5, 10, 10))
        btn_frame.grid(row=2, column=0, sticky="ew")

        col = 0
        self._pause_btn = ttk.Button(
            btn_frame, text="Pause executions", command=self._on_pause_toggle
        )
        self._pause_btn.grid(row=0, column=col, rowspan=2, padx=(0, 10), sticky="ns")

        col += 1
        move_frame = ttk.Frame(btn_frame)
        move_frame.grid(row=0, column=col, rowspan=2, padx=(0, 10))

        self._move_up_btn = ttk.Button(
            move_frame, text="\u25b2", width=3, command=self._on_move_up
        )
        self._move_up_btn.grid(row=0, column=0, padx=(0, 2))
        ttk.Label(move_frame, text="(PgUp)").grid(row=0, column=1, padx=(0, 4))

        self._move_down_btn = ttk.Button(
            move_frame, text="\u25bc", width=3, command=self._on_move_down
        )
        self._move_down_btn.grid(row=1, column=0, padx=(0, 2))
        ttk.Label(move_frame, text="(PgDn)").grid(row=1, column=1, padx=(0, 4))

        col += 1
        self._force_btn = ttk.Button(
            btn_frame, text="Force start selected", command=self._on_force_selected
        )
        self._force_btn.grid(row=0, column=col, rowspan=2, padx=(0, 10), sticky="ns")
        attach_tooltip(self._force_btn, self._FORCE_TIP)

        col += 1
        self._kill_btn = ttk.Button(
            btn_frame, text="Kill selected", command=self._on_kill_selected
        )
        self._kill_btn.grid(row=0, column=col, rowspan=2, padx=(0, 10), sticky="ns")

        col += 1
        self._remove_btn = ttk.Button(
            btn_frame, text="Remove selected", command=self._on_remove_selected
        )
        self._remove_btn.grid(row=0, column=col, rowspan=2, padx=(0, 10), sticky="ns")

        col += 1
        self._kill_all_btn = ttk.Button(btn_frame, text="Kill all", command=self._on_kill_all)
        self._kill_all_btn.grid(row=0, column=col, rowspan=2, padx=(0, 10), sticky="ns")

        col += 1
        # The status line under the buttons, as wide as the row: the progress and the threads and memory do not
        # fit between the buttons.
        self._status_label = ttk.Label(btn_frame, text="", anchor="w")
        self._status_label.grid(row=2, column=0, columnspan=99, sticky="ew", pady=(6, 0))
        btn_frame.columnconfigure(col, weight=1)  # the gap that keeps Copy log text and Close at the right

        col += 1
        self._copy_btn = ttk.Button(
            btn_frame, text="Copy log text", command=self._on_copy_log
        )
        self._copy_btn.grid(row=0, column=col, rowspan=2, padx=(0, 10), sticky="ns")

        col += 1
        self._close_btn = ttk.Button(btn_frame, text="Close", command=self._on_close)
        self._close_btn.grid(row=0, column=col, rowspan=2, sticky="ns")

        # ── Keyboard shortcuts for move ──────────────────────────────
        self.bind("<Prior>", lambda e: self._on_move_up())
        self.bind("<Next>", lambda e: self._on_move_down())

        # ── Window close handler ─────────────────────────────────────
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._place(parent)

        # ── Restore saved sash position (or apply default) ───────────
        self.after(50, self._restore_sash)

        # ── Initial population and start polling ─────────────────────
        self._refresh_job_list()
        self.show_job()
        self._update_button_states()
        self._poll_updates()

    def _place(self, parent: tk.Misc) -> None:
        """First placement: the user's last place on this monitor layout (saved, cut to the screen), else as wide
        as its settings and buttons need but at least half the work area, the work area's full height, beside the
        main window when it fits there, else at the right edge of the work area, so the main window's lists and
        run button stay in view (:func:`~flextool.gui.ui_metrics.fit_to_screen`)."""
        from flextool.gui.ui_metrics import fit_to_screen, monitor_signature, resolve_saved_geometry, work_area

        cw, lh = self._char_width, self._line_height
        _ax, _ay, area_w, area_h = work_area(parent)
        self.update_idletasks()
        controls_w = max(self._top_frame.winfo_reqwidth(), self._btn_frame.winfo_reqwidth()) + cw * 2
        fit_to_screen(self, max(controls_w, area_w // 2), area_h, near=parent, beside=True)
        if self._global_settings is None:
            return
        clamped = resolve_saved_geometry(
            self._global_settings.exec_jobs_geometry,
            monitor_signature(self),
            self.winfo_screenwidth(), self.winfo_screenheight(),
            min_w=cw * 70, min_h=lh * 20,
        )
        if clamped is not None:
            try:
                self.geometry(clamped)
            except tk.TclError:
                pass

    # ------------------------------------------------------------------
    # Auto-hide scrollbar helper
    # ------------------------------------------------------------------

    @staticmethod
    def _setup_autohide_scrollbar(
        tree: ttk.Treeview,
        scrollbar: ttk.Scrollbar,
    ) -> None:
        """Configure *scrollbar* to appear only when *tree* content overflows."""
        grid_info: dict = scrollbar.grid_info()

        def _on_scroll_set(first: str, last: str) -> None:
            scrollbar.set(first, last)
            if float(first) <= 0.0 and float(last) >= 1.0:
                scrollbar.grid_remove()
            else:
                scrollbar.grid(**grid_info)

        tree.configure(yscrollcommand=_on_scroll_set)
        scrollbar.grid_remove()

    # ------------------------------------------------------------------
    # Drag-to-select
    # ------------------------------------------------------------------

    def _on_drag_select(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Extend selection to the item under the cursor during B1 drag."""
        item = self._job_tree.identify_row(event.y)
        if item:
            self._job_tree.selection_add(item)

    # ------------------------------------------------------------------
    # Max workers
    # ------------------------------------------------------------------

    def _persist_project_settings(self, field_name: str) -> None:
        """Write the project's settings.yaml after a spinbox edit."""
        from flextool.gui.settings_io import save_project_settings
        try:
            save_project_settings(self._mgr.project_path, self._mgr.settings)
        except OSError as exc:  # the file cannot be written now: the value holds for this session only
            logger.warning("Could not save %s to settings.yaml (%s): it holds until FlexTool closes.",
                           field_name, exc)

    def _on_max_workers_changed(self) -> None:
        """Sync the spinbox value to the ExecutionManager and persist it."""
        try:
            val = self._max_workers_var.get()
        except tk.TclError:
            return
        if val < 1:
            val = 1
            self._max_workers_var.set(val)
        self._mgr.max_workers = val
        self._mgr.settings.max_workers = val
        self._persist_project_settings("max_workers")

    def _on_cores_per_job_changed(self) -> None:
        """Sync cores-per-job to the project settings."""
        try:
            val = self._cores_per_job_var.get()
        except tk.TclError:
            return
        if val < 1:
            val = 1
            self._cores_per_job_var.set(val)
        self._mgr.settings.execution_limits.max_cores_per_job = val
        self._persist_project_settings("max_cores_per_job")

    def _on_mem_cap_changed(self) -> None:
        """Sync memory budget/job to the project settings."""
        try:
            val = float(self._mem_cap_var.get())
        except (tk.TclError, ValueError):
            return
        if val < 0:
            val = 0.0
            self._mem_cap_var.set(val)
        self._mgr.settings.execution_limits.memory_cap_per_job_gb = val
        self._persist_project_settings("memory_cap_per_job_gb")

    def _on_min_free_changed(self) -> None:
        """Sync min-free-RAM threshold to the project settings."""
        try:
            val = float(self._min_free_var.get())
        except (tk.TclError, ValueError):
            return
        if val < 0:
            val = 0.0
            self._min_free_var.set(val)
        self._mgr.settings.execution_limits.system_reserve_gb = val
        self._persist_project_settings("system_reserve_gb")

    def _on_swap_allow_changed(self) -> None:
        """Sync swap-allowance threshold to the project settings."""
        try:
            val = float(self._swap_allow_var.get())
        except (tk.TclError, ValueError):
            return
        if val < 0:
            val = 0.0
            self._swap_allow_var.set(val)
        self._mgr.settings.execution_limits.swap_allowance_gb = val
        self._persist_project_settings("swap_allowance_gb")

    # ------------------------------------------------------------------
    # Job list display
    # ------------------------------------------------------------------

    def _refresh_job_list(self) -> None:
        """Bring the job Treeview to the ExecutionManager's job list (the rows that changed only)."""
        jobs = self._mgr.get_jobs()

        try:
            status = self._mgr.get_execution_status()
            theme = resolve_theme(self._global_settings.theme if self._global_settings is not None else "dark")
            color = _limit_status_color(status, theme)
            self._status_label.config(
                text=_format_status_text(status, jobs),
                foreground=color if color is not None else "",
            )
        except (tk.TclError, AttributeError):
            pass  # window may be tearing down

        rows: list[tuple[str, tuple, tuple[str, ...]]] = []
        for job in jobs:
            icon = _STATUS_ICONS.get(job.status, "?")
            ts = job.finish_timestamp if job.status in (JobStatus.SUCCESS, JobStatus.FAILED, JobStatus.KILLED) else ""
            if job.job_type == JobType.SCENARIO:
                source_col = str(job.source_number)
                name_col = job.scenario_name
            else:
                source_col = ""
                name_col = job.display_name
            tags: tuple[str, ...] = ()
            if job.status in (JobStatus.FAILED, JobStatus.KILLED):
                tags = ("failed",)
            elif job.status == JobStatus.PENDING and getattr(job, "force_start", False):
                tags = ("forced",)
            elif job.status is JobStatus.SUCCESS and job.model_warnings:
                tags = ("warned",)   # warnings that change what the model did, as in Executed scenarios
            peak_col = f"{job.peak_rss_mb / 1024:.1f}" if job.peak_rss_mb > 0 else ""
            if peak_col and getattr(job, 'killed_for_memory', False):
                peak_col += " (!)"
            rows.append((str(job.job_id), (icon, source_col, name_col, peak_col, ts), tags))
        if rows == self._job_rows:
            return  # nothing changed: the 500 ms poll leaves the tree (its focus, selection, scroll) alone

        # Update the rows in place, so the focus row (Up / Down) and the selection stay; suppress
        # <<TreeviewSelect>> while a removed row leaves the selection.
        self._refreshing_list = True
        try:
            wanted = {iid for iid, _values, _tags in rows}
            for item in self._job_tree.get_children():
                if item not in wanted:
                    self._job_tree.delete(item)
            for index, (iid, values, tags) in enumerate(rows):
                if self._job_tree.exists(iid):
                    self._job_tree.item(iid, values=values, tags=tags)
                    if self._job_tree.index(iid) != index:
                        self._job_tree.move(iid, "", index)
                else:
                    self._job_tree.insert("", index, iid=iid, values=values, tags=tags)
            self._job_rows = rows
            self._paint_selection()
        finally:
            self._refreshing_list = False

    def _paint_selection(self) -> None:
        """Give each selected row the selected form of its tag (``failed_sel``, ``forced_sel``, ``warned_sel``, else ``sel``) and
        every other row its own tag: the jobs list's style leaves a selected row's text colour to its tag."""
        selected = set(self._job_tree.selection())
        for iid, _values, tags in self._job_rows:
            if not self._job_tree.exists(iid):
                continue
            wanted = (tuple(f"{tag}_sel" for tag in tags) or ("sel",)) if iid in selected else tags
            if tuple(self._job_tree.item(iid, "tags") or ()) != wanted:
                self._job_tree.item(iid, tags=wanted)

    def _on_job_selected(self, _event: tk.Event) -> None:  # type: ignore[type-arg]
        """Handle selection change in the job tree.

        With multi-select enabled, we show the log for the first selected
        job in the progress panel.
        """
        # Ignore events triggered programmatically during list refresh
        if self._refreshing_list:
            return
        self._paint_selection()

        selection = self._job_tree.selection()
        if selection:
            try:
                first_id = int(selection[0])
            except (ValueError, IndexError):
                first_id = None
        else:
            first_id = None

        if first_id == self._viewed_job_id:
            return

        self._viewed_job_id = first_id

        # Switching to a different job: clear the text widget and reset its
        # displayed count so all lines are re-inserted from scratch.  The
        # colour state machine restarts with the re-render.
        self._log_view.reset()
        if first_id is not None:
            self._displayed_counts[first_id] = 0
        self._update_output_display()

    # ------------------------------------------------------------------
    # Output display
    # ------------------------------------------------------------------

    # Keys that move the cursor / extend the selection without mutating the
    # text — allowed through so Shift+arrow (and friends) select as usual.
    _NAV_KEYSYMS = frozenset({
        "Left", "Right", "Up", "Down", "Home", "End", "Prior", "Next",
        "Shift_L", "Shift_R", "Control_L", "Control_R",
    })

    def _on_copy_log(self) -> None:
        """Copy the current selection (or the whole log if nothing is
        selected) to the clipboard, as the original lines (the fold toggle
        lines are left out, folded rows are included)."""
        text = self._log_view.selected_or_all_text()
        if not text:
            return
        self.clipboard_clear()
        self.clipboard_append(text)

    def _on_select_all_log(self) -> None:
        """Select the entire log and focus the widget."""
        self._output_text.tag_add("sel", "1.0", "end-1c")
        self._output_text.focus_set()

    def _show_output_menu(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Pop up the log context menu at the pointer."""
        popup_at_pointer(self._output_menu, event)

    def _on_key_press(self, event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Block text-mutating keys in the read-only output widget while
        still allowing copy (Ctrl+C), select-all (Ctrl+A), and keyboard
        navigation / selection (arrows, Home/End, PgUp/PgDn, with Shift)."""
        if event.state & 0x4 and event.keysym in ("c", "C", "a", "A"):
            return None  # Ctrl+C / Ctrl+A — let it propagate
        if event.keysym in self._NAV_KEYSYMS:
            return None  # navigation / selection — does not modify the text
        return "break"  # suppress everything else (typing, paste, delete, …)

    def _update_output_display(self) -> None:
        """Append new stdout lines for the currently viewed job.

        Only lines that haven't been displayed yet are inserted.  If the
        user has scrolled up to read earlier output, auto-scroll is
        suppressed so the viewport stays put.
        """
        job_id = self._viewed_job_id
        if job_id is None:
            return

        lines = self._mgr.get_stdout(job_id)
        already_shown = self._displayed_counts.get(job_id, 0)
        new_count = len(lines)
        if new_count <= already_shown:
            return

        # Check whether the view is currently at the bottom *before*
        # inserting new text.
        at_bottom = self._output_text.yview()[1] >= 0.99

        # Append only the new lines.
        self._log_view.append(lines[already_shown:])
        self._displayed_counts[job_id] = new_count

        # Auto-scroll only when the user is already at (or near) the bottom
        if at_bottom:
            self._output_text.see("end")

    # ------------------------------------------------------------------
    # Button states
    # ------------------------------------------------------------------

    def _get_selected_job_ids(self) -> list[int]:
        """Return job IDs for all selected items in the tree."""
        ids: list[int] = []
        for iid in self._job_tree.selection():
            try:
                ids.append(int(iid))
            except (ValueError, IndexError):
                pass
        return ids

    def _update_button_states(self) -> None:
        """Enable/disable buttons based on current execution state."""
        jobs = self._mgr.get_jobs()
        has_pending_or_running = any(
            j.status in (JobStatus.PENDING, JobStatus.RUNNING) for j in jobs
        )
        # Pause only applies to the scenario scheduler
        has_pending_scenarios = any(
            j.status == JobStatus.PENDING
            for j in jobs if j.job_type == JobType.SCENARIO
        )
        is_paused = self._mgr.is_paused

        selected_ids = set(self._get_selected_job_ids())
        job_by_id = {j.job_id: j for j in jobs}

        # Pause/Continue toggle: enabled when there are pending scenario jobs
        if has_pending_scenarios or is_paused:
            self._pause_btn.configure(state="normal")
            if is_paused:
                self._pause_btn.configure(text="Continue executions")
            else:
                self._pause_btn.configure(text="Pause executions")
        else:
            self._pause_btn.configure(state="disabled", text="Pause executions")

        # Kill: enabled if any selected job is running or pending
        can_kill = any(
            job_by_id.get(jid) is not None
            and job_by_id[jid].status in (JobStatus.RUNNING, JobStatus.PENDING)
            for jid in selected_ids
        )
        self._kill_btn.configure(state="normal" if can_kill else "disabled")

        # Force start: enabled if any selected job is a pending scenario
        can_force = any(
            job_by_id.get(jid) is not None
            and job_by_id[jid].job_type == JobType.SCENARIO
            and job_by_id[jid].status == JobStatus.PENDING
            for jid in selected_ids
        )
        self._force_btn.configure(state="normal" if can_force else "disabled")

        # Remove: enabled if any selected job is pending, finished, or killed
        # (anything except a still-running job, which must be killed first).
        can_remove = any(
            job_by_id.get(jid) is not None
            and job_by_id[jid].status in (
                JobStatus.PENDING, JobStatus.SUCCESS, JobStatus.FAILED, JobStatus.KILLED
            )
            for jid in selected_ids
        )
        self._remove_btn.configure(state="normal" if can_remove else "disabled")

        # Kill all: enabled if there are running or pending jobs
        self._kill_all_btn.configure(
            state="normal" if has_pending_or_running else "disabled"
        )


    # ------------------------------------------------------------------
    # Periodic polling
    # ------------------------------------------------------------------

    def _poll_updates(self) -> None:
        """Periodically refresh the job list and output display."""
        if not self.winfo_exists():
            return

        # Auto-select newly created auxiliary jobs
        pending_id = self._mgr._pending_select_job_id
        if pending_id is not None:
            self._mgr._pending_select_job_id = None
            self._refresh_job_list()
            self.select_job(pending_id)
        else:
            self._refresh_job_list()

        self._update_output_display()
        self._update_button_states()

        self.after(500, self._poll_updates)

    # ------------------------------------------------------------------
    # Thread-safe refresh (called from ExecutionManager callbacks)
    # ------------------------------------------------------------------

    def schedule_refresh(self) -> None:
        """Schedule a job list refresh on the main thread, coalescing bursts.

        Tk thread only (worker threads go through ``MainWindow.post_to_main``). Repeated calls before the pending
        refresh runs are collapsed into a single rebuild, so a streaming job
        (one call per output line) cannot flood the event loop.
        """
        if not self.winfo_exists() or self._refresh_scheduled:
            return
        self._refresh_scheduled = True
        self.after_idle(self._do_scheduled_refresh)

    def _do_scheduled_refresh(self) -> None:
        self._refresh_scheduled = False
        if self.winfo_exists():
            self._refresh_job_list()

    def show_job(self, job_id: int | None = None) -> None:
        """Select and show the log of the job *job_id*; ``None``: of the first running job, else of the last job
        (the window opens on a job whose log moves, not on the end of the queue)."""
        if job_id is None:
            jobs = self._mgr.get_jobs()
            running = [job for job in jobs if job.status is JobStatus.RUNNING]
            chosen = running[0] if running else (jobs[-1] if jobs else None)
            if chosen is None:
                return
            job_id = chosen.job_id
        self.select_job(job_id)

    def select_job(self, job_id: int) -> None:
        """Select and show the log for the job with *job_id*.

        If the tree hasn't been populated with this job yet, a refresh is
        triggered first.
        """
        iid = str(job_id)
        if not self._job_tree.exists(iid):
            self._refresh_job_list()
        if self._job_tree.exists(iid):
            self._job_tree.selection_set(iid)
            self._job_tree.see(iid)
            self._on_job_selected(None)     # its log at once, not at the <<TreeviewSelect>> event

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------

    def _on_pause_toggle(self) -> None:
        """Toggle between pausing and continuing execution."""
        if self._mgr.is_paused:
            self._mgr.resume()
        else:
            self._mgr.pause()
        self.after(100, self._update_button_states)

    def _on_kill_selected(self) -> None:
        """Kill all selected running or pending jobs.

        Pending jobs that have not started execution are automatically
        removed from the list.
        """
        selected_ids = self._get_selected_job_ids()
        if not selected_ids:
            return

        jobs = self._mgr.get_jobs()
        job_by_id = {j.job_id: j for j in jobs}

        for jid in selected_ids:
            job = job_by_id.get(jid)
            if job is None:
                continue
            if job.status == JobStatus.RUNNING:
                self._mgr.kill_job(jid)
            elif job.status == JobStatus.PENDING:
                # Pending jobs that were never executed: remove immediately
                self._mgr.remove_job(jid)

        self._refresh_job_list()
        self._update_button_states()

    def _on_remove_selected(self) -> None:
        """Remove all selected pending, finished, or killed jobs from the list.

        Running jobs are left alone (they must be killed first); ``remove_job``
        ignores them.
        """
        selected_ids = self._get_selected_job_ids()
        if not selected_ids:
            return

        for jid in selected_ids:
            self._mgr.remove_job(jid)

        self._refresh_job_list()
        self._update_button_states()

    def _selected_forceable_jobs(self) -> list[int]:
        """Job IDs of selected jobs that are pending scenarios (forceable)."""
        jobs = {j.job_id: j for j in self._mgr.get_jobs()}
        out: list[int] = []
        for jid in self._get_selected_job_ids():
            job = jobs.get(jid)
            if (
                job is not None
                and job.job_type == JobType.SCENARIO
                and job.status == JobStatus.PENDING
            ):
                out.append(jid)
        return out

    def _on_force_selected(self) -> None:
        """Toggle the force-start flag on the selected pending scenario(s).

        If any selected pending scenario is not yet forced, force them all;
        if they are all already forced, clear the flag (cancel the force).
        """
        forceable = self._selected_forceable_jobs()
        if not forceable:
            return
        jobs = {j.job_id: j for j in self._mgr.get_jobs()}
        # Force unless every target is already forced, in which case unforce.
        target = not all(jobs[jid].force_start for jid in forceable)
        for jid in forceable:
            self._mgr.set_force_start(jid, target)
        self._refresh_job_list()
        self._update_button_states()

    def _on_tree_context_menu(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Pop up the per-scenario right-click menu under the cursor.

        Right-clicking a row that isn't part of the current selection
        selects just that row first (matching common file-manager
        behaviour); right-clicking inside an existing multi-selection
        keeps it so the action applies to all selected rows.
        """
        iid = self._job_tree.identify_row(event.y)
        if iid and iid not in self._job_tree.selection():
            self._job_tree.selection_set(iid)
            self._job_tree.focus(iid)

        jobs = {j.job_id: j for j in self._mgr.get_jobs()}
        selected = [jobs[jid] for jid in self._get_selected_job_ids() if jid in jobs]

        def _state(predicate) -> str:
            return "normal" if any(predicate(j) for j in selected) else "disabled"

        can_remove = _state(lambda j: j.status in (
            JobStatus.PENDING, JobStatus.SUCCESS, JobStatus.FAILED, JobStatus.KILLED
        ))
        can_force = _state(lambda j: (
            j.job_type == JobType.SCENARIO and j.status == JobStatus.PENDING
        ))
        can_kill = _state(lambda j: j.status in (JobStatus.RUNNING, JobStatus.PENDING))

        # Pause is the global scheduler toggle (no per-job pause exists).
        has_pending_scenarios = any(
            j.status == JobStatus.PENDING and j.job_type == JobType.SCENARIO
            for j in jobs.values()
        )
        is_paused = self._mgr.is_paused
        pause_label = "Continue executions" if is_paused else "Pause executions"
        pause_state = "normal" if (has_pending_scenarios or is_paused) else "disabled"

        menu = self._context_menu
        menu.delete(0, "end")
        menu.add_command(label="Force start", command=self._on_force_selected, state=can_force)
        menu.add_command(label=pause_label, command=self._on_pause_toggle, state=pause_state)
        menu.add_command(label="Kill", command=self._on_kill_selected, state=can_kill)
        menu.add_separator()
        menu.add_command(label="Remove", command=self._on_remove_selected, state=can_remove)
        popup_at_pointer(menu, event)

    def _on_memory_guard_toggled(self) -> None:
        """Apply the memory-guard master switch (session-only, not persisted)."""
        enabled = bool(self._memory_guard_var.get())
        self._mgr.memory_guard_enabled = enabled
        self._update_guard_dependent_states()
        self._refresh_job_list()

    def _update_guard_dependent_states(self) -> None:
        """Grey out Allow swap when the memory guard is off.

        Allow swap is consulted only by the watchdog, which is dormant while
        the guard is off, so the control would be misleading if left active.
        Min free RAM stays enabled: it still governs how many runs start
        (the admission check honours the reserve regardless of the guard).
        """
        on = bool(self._memory_guard_var.get())
        try:
            self._swap_allow_spin.configure(state="normal" if on else "disabled")
        except tk.TclError:
            pass
        try:
            self._swap_label.state(["!disabled"] if on else ["disabled"])
        except tk.TclError:
            pass

    def _on_kill_all(self) -> None:
        """Kill all running processes and cancel pending jobs.

        Pending jobs that have not been executed are auto-removed.
        """
        jobs = self._mgr.get_jobs()
        pending_ids = [j.job_id for j in jobs if j.status == JobStatus.PENDING]

        self._mgr.kill_all()

        # Remove pending jobs (they were never executed)
        for jid in pending_ids:
            self._mgr.remove_job(jid)

        self._refresh_job_list()
        self._update_button_states()

    def _on_move_up(self) -> None:
        """Move the selected pending job one position earlier in the queue."""
        selected_ids = self._get_selected_job_ids()
        if len(selected_ids) != 1:
            return
        self._mgr.move_pending_up(selected_ids[0])
        self._refresh_job_list()
        # Re-select the moved item
        iid = str(selected_ids[0])
        if self._job_tree.exists(iid):
            self._job_tree.selection_set(iid)

    def _on_move_down(self) -> None:
        """Move the selected pending job one position later in the queue."""
        selected_ids = self._get_selected_job_ids()
        if len(selected_ids) != 1:
            return
        self._mgr.move_pending_down(selected_ids[0])
        self._refresh_job_list()
        # Re-select the moved item
        iid = str(selected_ids[0])
        if self._job_tree.exists(iid):
            self._job_tree.selection_set(iid)

    def _restore_sash(self) -> None:
        """Restore the saved Jobs/Progress sash position, clamped to the
        current pane width so a value saved at a different DPI cannot
        collapse the Progress pane to zero. When no saved value exists,
        apply ``_jobs_default_width`` so the Jobs columns are visible
        on first open.
        """
        from flextool.gui.ui_metrics import clamp_sash, rescale_pixels
        try:
            self.update_idletasks()
            paned_total = self._paned.winfo_width()
            saved = 0
            saved_cw = 0
            if self._global_settings is not None:
                saved = self._global_settings.exec_jobs_sash
                saved_cw = self._global_settings.exec_jobs_layout_cw
            if saved > 0:
                target = clamp_sash(
                    rescale_pixels(saved, saved_cw, self._char_width),
                    paned_total,
                    min_px=self._jobs_min_width,
                )
            else:
                target = clamp_sash(
                    self._jobs_default_width,
                    paned_total,
                    min_px=self._jobs_min_width,
                )
            if target > 0:
                self._paned.sashpos(0, target)
        except (tk.TclError, IndexError):
            pass

    def _enforce_jobs_min_width(self, _event: tk.Event) -> None:
        """Keep the Jobs pane from collapsing during window resize.

        The Jobs pane has ``weight=0`` so that extra horizontal space goes
        to the Progress pane; but on Linux/ttk a narrow-then-wide window
        resize cycle can leave the sash near zero. This clamps the sash
        back to a readable minimum whenever the pane window is laid out.
        """
        try:
            if self._paned.sashpos(0) < self._jobs_min_width:
                # Only clamp if the overall pane is wide enough to honour it.
                if self._paned.winfo_width() > self._jobs_min_width + 50:
                    self._paned.sashpos(0, self._jobs_min_width)
        except (tk.TclError, IndexError):
            pass

    def _save_sash(self) -> None:
        """Save the current sash position to global settings."""
        if self._global_settings is None:
            return
        try:
            self._global_settings.exec_jobs_sash = self._paned.sashpos(0)
        except (tk.TclError, IndexError):
            pass
        self._global_settings.exec_jobs_layout_cw = self._char_width
        # Persist the window placement keyed by monitor configuration so it
        # reopens where the user left it on *this* layout, without reusing a
        # docked offset on a single-monitor setup (and vice-versa).
        try:
            from flextool.gui.ui_metrics import monitor_signature
            self._global_settings.exec_jobs_geometry[monitor_signature(self)] = (
                self.geometry()
            )
        except tk.TclError:
            pass
        from flextool.gui.project_utils import get_projects_dir
        from flextool.gui.settings_io import save_global_settings
        try:
            save_global_settings(get_projects_dir(), self._global_settings)
        except OSError as exc:  # the window still closes; only its layout is not remembered
            logger.warning("Could not save the Jobs window's layout to projects.yaml: %s", exc)

    def _on_close(self) -> None:
        """Close (the button or the window manager): the window goes, the jobs go on; the progress stays beside
        the main window's run button, and the window opens again from there or from **Execution jobs…**."""
        self._save_sash()
        self.destroy()
