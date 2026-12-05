from __future__ import annotations

import glob
import hashlib
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk, simpledialog
from types import SimpleNamespace
from typing import Any

from flextool import project_paths
from flextool import run_record
from flextool._child_python import SAFE_PATH_FLAG, child_env, pip_env
from flextool._resources import package_data_path
from flextool.gui.dialogs._modal_base import ModalGrab
from flextool.gui.project_utils import (
    get_projects_dir,
    list_projects,
    rename_project,
)
from flextool.gui.settings_io import (
    PRESOLVE_CHOICES,
    SCALING_CHOICES,
    SCALING_GUARD_CHOICES,
    load_global_settings,
    load_project_settings,
    save_global_settings,
    save_project_settings,
    solver_defaults_notice,
)
from flextool.gui.assistant.entry import AssistantEntry
from flextool.gui.assistant.strings import PROJECT_STILL_FINISHING as ASSISTANT_STILL_FINISHING
from flextool.gui._menus import popup_at_pointer
from flextool.gui.check_tree import CheckTreeController
from flextool.gui.data_models import ExecutedScenarioInfo, GlobalSettings, ProjectSettings, ScenarioInfo
from flextool.gui.input_sources import InputSourceManager
from flextool.gui.scenario_lists import (
    AvailableScenarioManager,
    ExecutedScenarioManager,
    prune_dangling_scenario_state,
    row_check_glyph,
    row_state_tag,
)
from flextool.gui.execution_manager import (
    KILL_REASON_PROJECT_DELETED,
    KILL_REASON_PROJECT_SWITCHED,
    ExecutionJob,
    ExecutionManager,
    JobStatus,
)
from flextool.gui.execution_window import ExecutionWindow
from flextool.gui.output_actions import OutputActionManager
from flextool.gui.result_viewer import ResultViewer
from flextool.gui.db_version_check import check_and_upgrade_database
from flextool.gui.message_sources import UpgradeResult
from flextool.gui.dialogs.migration_consent_dialog import (
    ask_external_migration_consent,
    ask_frozen_migration_choice,
)
from flextool.gui.dialogs.calibrate_dialog import CalibrateDialog
from flextool.gui.dialogs.migration_progress_dialog import MigrationProgressDialog
from flextool.gui.dialogs.plot_dialog import PlotDialog
from flextool.gui.dialogs import message_box
from flextool.gui.error_handling import safe_callback
from flextool.gui.platform_utils import (
    open_file_in_default_app,
    open_folder,
)
from flextool.gui.db_editor_integration import DbEditorManager
from flextool.sqlite_url import sqlite_url_string


logger = logging.getLogger(__name__)

# Tk-variable value of the Solver options dialog's "Default" entries (stored as ``None`` in ProjectSettings).
_SOLVER_DEFAULT = "default"


def _choice_to_var(value: str | None) -> str:
    return _SOLVER_DEFAULT if value is None else value


def _var_to_choice(value: str, choices: tuple[str, ...]) -> str | None:
    return value if value in choices else None


def _unlink_sqlite(db_path: Path) -> None:
    """Delete an SQLite file and its WAL/SHM journals, retrying on Windows lock errors.

    On Windows, SQLAlchemy's connection pool may briefly hold file handles
    after a ``DatabaseMapping`` context manager exits (the engine is not
    disposed in ``__exit__``).  A short retry loop lets the GC and OS
    release the handles before we give up.
    """
    import gc
    import time

    for path in (db_path, db_path.with_suffix(".sqlite-wal"), db_path.with_suffix(".sqlite-shm")):
        if not path.exists():
            continue
        for attempt in range(5):
            try:
                path.unlink()
                break
            except PermissionError:
                if attempt == 4:
                    raise
                gc.collect()
                time.sleep(0.5)


# Unicode checkbox characters for Treeview checkbox simulation.
# Checked = filled square U+25A0, unchecked = empty square U+25A1. Solid-vs-empty
# is the highest-contrast pair and both render large; the previous checked glyph
# U+25A3 differed from U+25A1 only by a small inner mark, so it read as "small /
# hard to tell if checked", most acutely on Windows.
CHECK_ON = "\u25a0"   # ■
CHECK_OFF = "\u25a1"  # □
STATUS_OK = "\u2713"      # ✓
STATUS_ERR = "\u2717"     # ✗
# The tooltip of a red row whose database has a message in the message list.
ERROR_ROW_TIP = "FlexTool cannot use this file. Double-click for what to do."
STATUS_EMPTY = "\u25cb"   # (no scenarios; Geometric Shapes circle — was U+2300 diameter sign)
STATUS_EDITING = "\u25b6" # open in editor (Geometric Shapes; was U+23F3)
STATUS_RETIRED = "\u2298" # ghost row: input file gone, only results remain
# Frozen sqlite (``flextool-freeze``; a snowflake, as Tk 8.6 cannot show the
# non-BMP lock emoji): at the current version and runnable, or older and not.
STATUS_FROZEN = "\u2744"
STATUS_FROZEN_OLD = "\u2744\u2717"

# Input-sources tree iid prefixes
_EXT_IID_PREFIX = "ext:"      # external reference
_GHOST_IID_PREFIX = "ghost:"  # retired source (file gone, results survive)


#: The docs section of database upgrades (the message list's ``database_upgraded`` spec has the same).
_DOCS_MIGRATION = "flextool_gui_interface.md#migration-and-frozen-databases"
#: The install troubleshooting section (a solver library that crashes).
_DOCS_TROUBLESHOOTING = "install_gui.md#troubleshooting"
#: The Execution window's section of the GUI page.
_DOCS_EXECUTION = "flextool_gui_interface.md#execution-jobs"
#: The answers of the "jobs are still running" questions.
_STOP_AND_SWITCH = (("Stop and switch", "stop"), ("Cancel", None))
_STOP_AND_CLOSE = (("Stop and close", "stop"), ("Cancel", None))
#: Spine Toolbox (the Spine DB Editor), updating FlexTool and the Excel interface.
_DOCS_TOOLBOX = "install_toolbox.md"
_DOCS_UPDATING = "install_gui.md#updating-flextool"
_DOCS_EXCEL = "excel_interface.md"
#: The answers of the "Spine Toolbox is not installed" questions.
_INSTALL_TOOLBOX = (("Open Update FlexTool", "update"), ("Open with another program", "other"), ("Cancel", None))


def _folders(count: int) -> str:
    """ "The result folder" / "The N result folders", for the ghost-row questions."""
    return "The result folder" if count == 1 else f"The {count} result folders"


def _source_name_from_iid(iid: str) -> str:
    """Strip the ``ext:`` prefix used for external-reference tree iids."""
    if iid.startswith(_EXT_IID_PREFIX):
        return iid[len(_EXT_IID_PREFIX):]
    return iid


def _migrate_frozen_copy(
    original: Path,
    copy_path: Path,
    *,
    progress_callback,
    cancel_check,
) -> tuple[bool, bool, list[str]]:
    """Migrate a copy of a frozen source (``frozen.migrate_copy``) as ``check_and_upgrade_database`` reports.

    Returns ``(was_upgraded, failed, messages)``; a cancelled or failed copy is removed and the frozen original is
    never changed.
    """
    from flextool.update_flextool.db_migration import MigrationCancelled
    from flextool.update_flextool.frozen import migrate_copy

    try:
        marker = migrate_copy(
            original, copy_path, progress_callback=progress_callback, cancel_check=cancel_check,
        )
    except MigrationCancelled:
        return False, False, [
            f"{original.name}: migrating the copy was cancelled; the copy was removed and "
            f"the frozen file is unchanged."
        ]
    except Exception as exc:
        logger.warning("Migrating a copy of %s failed", original, exc_info=True)
        return False, True, [
            f"{original.name}: migrating a copy FAILED ({exc}); the copy was removed and "
            f"the frozen file is unchanged."
        ]
    return True, False, [
        f"{original.name} is frozen ('{marker.label}'): migrated a copy from version "
        f"{marker.version} to the current version as {copy_path.name}, a new input source. "
        f"The frozen file is unchanged."
    ]


def upgrade_one(
    name: str,
    path: Path,
    mode: str,
    copy_path: Path | None,
    *,
    progress_callback,
    cancel_check,
) -> UpgradeResult:
    """Migrate one file of a migration run (no Tk; the worker of ``_run_db_migrations_with_ui``).

    *mode* ``"plain"``, ``"frozen_in_place"`` or ``"frozen_copy"`` (then *copy_path* is the copy).  The data
    version is read read-only before (from *path*) and after (from the copy for a frozen copy); an after-read
    that fails on an upgraded file counts as the target version.  The behaviour-change markers are read the same
    way (plain SQLite, while no mapping is open), and the kept copies beside *path* (the new one is the copy the
    upgrade kept): the result names the notices the upgrade added and, with the
    minimum_time_method notice the units it could not decide, with the storage_start_end_method notice the nodes,
    with the lifetime_method notice the units, connections and storages; either read failing lists none.
    """
    from flextool.engine._behaviour_changes import added_notices, undecided_names
    from flextool.gui.db_version_check import _read_flextool_version, get_target_flextool_version
    from flextool.sqlite_url import sqlite_url_string
    from flextool.update_flextool.frozen import read_markers_ro

    before = _read_flextool_version(sqlite_url_string(path))
    before_m = read_markers_ro(path)
    kept_before = set(path.parent.glob(f"{glob.escape(path.name)}.v*.bak"))
    if mode == "frozen_copy":
        assert copy_path is not None
        upgraded, failed, messages = _migrate_frozen_copy(
            path, copy_path, progress_callback=progress_callback, cancel_check=cancel_check,
        )
        result_path, copy_of = copy_path, name
    else:
        upgraded, failed, messages = check_and_upgrade_database(
            path, progress_callback=progress_callback, cancel_check=cancel_check,
            allow_frozen=mode == "frozen_in_place",
        )
        result_path, copy_of = path, None
    after = before
    notices: tuple[str, ...] = ()
    undecided: tuple[str, ...] = ()
    undecided_nodes: tuple[str, ...] = ()
    undecided_lifetime: tuple[str, ...] = ()
    if upgraded and not failed:
        after = _read_flextool_version(sqlite_url_string(result_path))
        if after is None:
            after = get_target_flextool_version()
        after_m = read_markers_ro(result_path)
        if before_m is None or after_m is None:
            logger.debug("Behaviour-change markers of %s unreadable; the upgrade message lists none", name)
        else:
            notices = added_notices(before_m, after_m)
            if "minimum_time_method_written" in notices:
                undecided = undecided_names(after_m, "minimum_time_method_written")
            if "storage_fix_method_rewritten" in notices:
                undecided_nodes = undecided_names(after_m, "storage_fix_method_rewritten")
            if "lifetime_method_written" in notices:
                undecided_lifetime = undecided_names(after_m, "lifetime_method_written", columns=2)
    kept = sorted(set(path.parent.glob(f"{glob.escape(path.name)}.v*.bak")) - kept_before)
    return UpgradeResult(name, result_path, before, after, copy_of, upgraded, failed, list(messages),
                         notices, undecided, undecided_nodes, undecided_lifetime, kept[0] if kept else None)


def _is_ghost_iid(iid: str) -> bool:
    """True for a retired "ghost" input-source row (no live file)."""
    return iid.startswith(_GHOST_IID_PREFIX)

# Animated spinner frames for output action progress indication
_SPINNER_FRAMES = ["\u25d0", "\u25d3", "\u25d1", "\u25d2"]  # rotating circle (Geometric Shapes; render on Windows Tk, unlike the old U+29D6/7 hourglasses)

# Glyphs for the File-outputs "Gen." button. The button is clickable to
# (re-)generate the output; the recycle ring (U+21BB) is the persistent
# affordance that signals "press me", and the trailing mark reports state.
_GEN_RING = "\u21bb"                  # recycle ring -- the clickable affordance
# The status slot is ALWAYS filled (ring + mark) so the ring and the mark keep a
# fixed horizontal position in every row; a "no data yet" row shows an en-dash
# placeholder rather than a blank, which would otherwise re-centre the ring.
_GEN_PENDING = f"{_GEN_RING} \u2013"  # not produced yet (ring + en-dash placeholder)
_GEN_EXISTS = f"{_GEN_RING} \u2713"   # produced (ring + check)
_GEN_FAILED = f"{_GEN_RING} \u2717"   # last run failed (ring + cross)

#: When a row's run record could not be read, the executed list is scanned again after this many ms, at most
#: ``UNREADABLE_RESCANS`` times in a row.
UNREADABLE_RESCAN_MS = 1500
UNREADABLE_RESCANS = 3


class MainWindow(tk.Tk):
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

        # ── DPI scaling — must come before any widget/font access ─
        from flextool.gui.platform_utils import (
            apply_dpi_scaling, scale_theme_fonts,
        )

        dpi_factor = apply_dpi_scaling(self)

        # ── Apply sv_ttk theme before any widgets are created ─────
        import sv_ttk

        if initial_theme == "light":
            sv_ttk.set_theme("light")
        else:
            sv_ttk.set_theme("dark")  # "dark" and "os" both default to dark

        # Rescale sv_ttk's hardcoded pixel-size fonts for high-DPI displays
        scale_theme_fonts(self, dpi_factor)

        # Load global settings early so the user's saved font size drives
        # setup_fonts on the very first call — avoids a 10pt → saved-size
        # flash that would otherwise be visible at every startup. The
        # YAML loader is pure file IO (no Tk dependency), so it's safe to
        # call here before any widgets exist.
        self.global_settings = load_global_settings(get_projects_dir())

        # Configure role-aware named fonts (body/heading/tooltip/code).
        # code_font_size_pt = 0 means "auto" → match the body size so logs
        # render at the same size as body text (monospace already runs a
        # touch shorter than the proportional body font at equal points).
        from flextool.gui.ui_metrics import setup_fonts
        _body_pt = self.global_settings.font_size_pt or 10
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
        # docs/ is shipped in the source repo but not in the PyPI wheel.
        # In editable installs the icon is found; in wheel installs it
        # silently doesn't load (the iconphoto call is non-fatal).
        icon_path = Path(__file__).resolve().parent.parent.parent / "docs" / "irena_flextool_favicon.png"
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
        # Add ~25% vertical padding so rows don't touch the row above —
        # otherwise large fonts (high-DPI) clip and small fonts make
        # the trees look cramped.  Min of 24px keeps trees readable on
        # setups where DPI auto-detection underreports or where the
        # user has chosen a small font size.
        style = ttk.Style()
        row_height = _metrics.row_height
        style.configure("Treeview", rowheight=row_height)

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

        # ── State ──────────────────────────────────────────────────
        self.current_project: str | None = None
        self.global_settings = GlobalSettings()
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
        self._pending_execution_scenarios: list[ScenarioInfo] = []
        self._lock_check_timer_id: str | None = None
        self.db_editor_mgr = DbEditorManager()
        # The AI assistant: side-menu entry, chat window and runtime context file (flextool/gui/assistant/entry.py).
        self._assistant = AssistantEntry(self)

        # Pre-conversion state for xlsx→sqlite before execution
        self._xlsx_converting_sources: set[str] = set()
        self._xlsx_pending_scenarios: list[ScenarioInfo] = []
        self._xlsx_conversion_queue: list[tuple[str, Path]] = []

        # Tooltip for input source status column
        self._input_status_tip: tk.Toplevel | None = None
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
        ttk.Label(outer, text="Project:").grid(row=row, column=0, sticky="w", padx=(0, 5))

        self.project_combo = ttk.Combobox(outer, state="readonly", width=30)
        self.project_combo.grid(row=row, column=0, sticky="w", padx=(60, 5))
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
            "Input files (.xlsx/.sqlite) for FlexTool scenarios.\n"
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

        input_scroll = ttk.Scrollbar(input_frame, orient="vertical", command=self.input_sources_tree.yview)
        input_scroll.grid(row=0, column=1, sticky="ns")
        self._setup_autohide_scrollbar(self.input_sources_tree, input_scroll)

        # Checkbox click + space handled by shared CheckTreeController.
        self._input_sources_check_ctrl = CheckTreeController(
            self.input_sources_tree,
            check_column="check",
            checked_glyph=CHECK_ON,
            unchecked_glyph=CHECK_OFF,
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
        self.output_action_btns: dict[str, ttk.Button] = {}
        # _output_spinners is kept as an alias to output_status_labels
        # so the existing spinner animation code keeps working without
        # changes \u2014 the status cell now plays both roles.
        self._output_spinners: dict[str, ttk.Button | tk.Label] = {}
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
                "<output>/<scenario>/plots/.\n"
                "Layout and time ranges follow Png settings;\n"
                "the result viewer is independent of these files."
            ),
            "scen_excel": (
                "Per-scenario Excel workbook with the main result\n"
                "tables (flows, capacities, costs, …) written under\n"
                "<output>/<scenario>/."
            ),
            "scen_csvs": (
                "Per-scenario CSV exports of the result tables\n"
                "under <output>/<scenario>/csv/.\n"
                "Handy for piping into other tools."
            ),
            "comp_plots": (
                "PNG plots overlaying the checked executed scenarios,\n"
                "written under <output>/comparison/plots/.\n"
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
                "the stored parquet files, so the Status button only\n"
                "reports whether the file exists."
            ),
            "comp_excel": (
                "Single Excel workbook comparing the checked executed\n"
                "scenarios side by side, written to\n"
                "<output>/comparison/."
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
            self._output_spinners[key] = status_btn  # alias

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
        self.debug_cb = debug_frame  # retained name for external refs
        _attach_tip(debug_frame, (
            "Diagnostic verbosity for scenario execution.\n"
            "\n"
            "  • Off    — no extra flags.\n"
            "  • Basic  — --debug=basic: verbose memory checkpoints\n"
            "             and DEBUG-level engine logging. No tracemalloc;\n"
            "             negligible runtime overhead.\n"
            "  • Full   — --debug=full + --csv-dump: Basic plus\n"
            "             tracemalloc-backed memory diagnostics CSV\n"
            "             and retained intermediate input CSVs.\n"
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
            "  \u2022 Click column headers to sort"
        ))

        # ── Row 11: Available scenarios Treeview ─────────────────────
        row = 11
        # Make the scenario rows expand vertically
        outer.rowconfigure(row, weight=1)

        avail_frame = ttk.Frame(outer)
        avail_frame.grid(row=row, column=0, columnspan=2, sticky="nsew", padx=(0, 5))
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

        avail_scroll = ttk.Scrollbar(avail_frame, orient="vertical", command=self.available_tree.yview)
        avail_scroll.grid(row=0, column=1, sticky="ns")
        self._setup_autohide_scrollbar(self.available_tree, avail_scroll)

        self._available_check_ctrl = CheckTreeController(
            self.available_tree,
            check_column="check",
            checked_glyph=CHECK_ON,
            unchecked_glyph=CHECK_OFF,
            on_toggle=self._on_available_toggled,
        )
        self.available_tree.bind("<B1-Motion>", self._on_tree_drag_select)
        self.available_tree.bind("<Button-3>", self._on_available_right_click)
        self.available_tree.bind("<Shift-Up>", self._on_shift_arrow_up)
        self.available_tree.bind("<Shift-Down>", self._on_shift_arrow_down)
        self.available_tree.bind("<FocusIn>", self._on_tree_focus_in)

        # ── Row 11: Executed scenarios Treeview ──────────────────────
        exec_frame = ttk.Frame(outer)
        exec_frame.grid(row=row, column=2, columnspan=4, sticky="nsew", padx=(20, 0))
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
        # "orphan" tag: executed scenarios whose source number does not match
        # any current input source (parent source was deleted). Greyed so
        # the user can see them and decide whether to delete the outputs.
        self.executed_tree.tag_configure("orphan", foreground="#888888")
        # Rows whose latest run did not succeed (run record): not checkable, ▶ opens the run's log; the check
        # column shows ✗ (failed, interrupted, killed, crashed, abandoned), … (running) or – (no parquet).
        self.executed_tree.tag_configure("run_failed", foreground="#d9534f")
        self.executed_tree.tag_configure("run_running", foreground="#4a90d9")
        self.executed_tree.tag_configure("run_no_results", foreground="#888888")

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
            checked_glyph=CHECK_ON,
            unchecked_glyph=CHECK_OFF,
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
        bottom_left.grid(row=row, column=0, columnspan=2, sticky="w", pady=(8, 0))

        self.select_all_btn = ttk.Button(
            bottom_left, text="Select all [A]",
            command=self._on_select_all,
        )
        self.select_all_btn.grid(row=0, column=0, padx=(0, 10))

        self.check_btn = ttk.Button(
            bottom_left, text="Check/uncheck\nselected [Space]",
            command=self._on_check_selected,
        )
        self.check_btn.grid(row=0, column=1, padx=(0, 10))

        self.add_to_execution_btn = ttk.Button(
            bottom_left, text="Add checked scenarios to\nthe execution list [F9]",
            command=self._on_add_to_execution,
        )
        self.add_to_execution_btn.grid(row=0, column=2, padx=(0, 10))

        self.calibrate_btn = ttk.Button(
            bottom_left, text="Calibrate\ninvestments…",
            command=self._open_calibrate_dialog,
        )
        self.calibrate_btn.grid(row=0, column=3, padx=(0, 10))

        bottom_right = ttk.Frame(outer)
        bottom_right.grid(row=row, column=2, columnspan=5, sticky="e", pady=(8, 0))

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
        # Plain 'a' also selects all (only in Treeviews, not text entries)
        self.bind_all("<Key-a>", self._on_key_a)
        self.bind_all("<Key-A>", self._on_key_a)
        # 'e' toggles checkboxes on selected executed scenarios
        self.bind_all("<Key-e>", self._on_key_e)
        self.bind_all("<Key-E>", self._on_key_e)
        # 'v' focuses available scenarios, 'x' focuses executed scenarios
        self.bind_all("<Key-v>", self._on_key_v)
        self.bind_all("<Key-x>", self._on_key_x)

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
        # as many rows as fit — extra height becomes more rows, not whitespace.
        win_width = min(nat_width, mon_w)
        win_height = max(nat_height, mon_h - lh * 4)
        self.geometry(f"{win_width}x{win_height}+{mon_x}+{mon_y}")
        # minsize must also stay within the screen, or the window can't be
        # shrunk to fit and the WM may re-inflate it past the display edge.
        self.minsize(min(nat_width, mon_w), min(nat_height, mon_h))

        # Restore the saved geometry for the current monitor configuration
        # (the user's last manual placement on this layout), overriding the
        # default above. Clamped/rescaled against the full virtual desktop.
        clamped = resolve_saved_geometry(
            self.global_settings.main_window_geometry,
            monitor_signature(self),
            self.global_settings.main_window_layout_cw,
            cw,
            screen_w, screen_h,
            min_w=min(nat_width, mon_w), min_h=lh * 20,
        )
        if clamped is not None:
            try:
                self.geometry(clamped)
            except tk.TclError:
                pass

        # ── Startup logic ────────────────────────────────────────────
        self._startup()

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

    # ── Startup ──────────────────────────────────────────────────────

    def _startup(self) -> None:
        """Initialise project state on application start."""
        projects_dir = get_projects_dir()
        projects_dir.mkdir(parents=True, exist_ok=True)

        # Idempotently materialize the per-installation runtime files
        # (solver_config/*.opt, root/settings DBs, example_input.xlsx,
        # project_folder.txt, results.sqlite).  Shares one create-if-missing
        # implementation with `update_flextool`, so a fresh install — or an
        # update that adds a new template — gets everything in place without
        # the user having to run "Update FlexTool…" first.  Wrapped: a
        # seeding hiccup must never block the GUI from launching.
        try:
            from flextool.update_flextool import ensure_runtime_files
            ensure_runtime_files()
        except Exception:
            logger.warning("ensure_runtime_files failed at startup", exc_info=True)

        self.global_settings = load_global_settings(projects_dir)
        self._refresh_project_combo()

        recent = self.global_settings.recent_project
        if recent and (projects_dir / recent).is_dir():
            self._switch_project(recent)
        else:
            # No valid recent project -- highlight Project menu and show dialog
            self.project_menu_btn.configure(style="Accent.TButton")
            self.after(100, self._show_project_dialog_if_needed)

        # Check for a newer FlexTool version in the background; if one is
        # available, highlight the Update button (blue, like other call-outs).
        self.after(1500, self._check_update_async)

        # Once per environment, verify that the installed polars build runs
        # on this CPU; on a CPU without AVX2 (read from the CPU flags, before
        # polars crashes) or after a native crash, offer a one-click install
        # of the compatible polars runtime (the whole reason a "wrong wheel
        # for this machine" install otherwise dies with an opaque 0xC0000005
        # mid-solve).
        self.after(2200, self._check_polars_async)

        # Delete expired AI assistant conversations and the runtime context
        # files of FlexTool windows that are gone (daemon thread).
        self.after(3000, self._assistant.startup_purge)

    def _check_update_async(self) -> None:
        """Probe for a newer version off the UI thread, then update the button.

        Skipped when the "Check for updates on startup" preference is off (set
        in the Update FlexTool dialog) or when ``FLEXTOOL_NO_UPDATE_CHECK`` is
        set — either way, no outbound request is made.  For a PyPI install the
        offered version is also kept for the message list (design §3.1
        ``update_available``); a git checkout gets the button only.
        """
        if os.environ.get("FLEXTOOL_NO_UPDATE_CHECK"):
            return
        if not self.global_settings.check_updates_on_startup:
            return

        def _worker() -> None:
            latest: str | None = None
            conclusive = False
            try:
                from flextool.update_flextool import install_info

                if install_info.is_git_install():
                    available = install_info.update_available()
                else:
                    latest = install_info.latest_pypi_version()
                    conclusive = latest is not None
                    available = conclusive and install_info.is_newer_than_installed(latest)
            except Exception:
                logger.debug("Update check failed", exc_info=True)
                available = False
            self.post_to_main(self._apply_update_indicator, available, latest if conclusive else None, conclusive)

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_update_indicator(self, available: bool | None, latest: str | None = None,
                                conclusive: bool = False) -> None:
        """Blue-highlight the Update button when an update is available.  A conclusive PyPI answer (*latest*)
        stores the offered version for the message list, or removes it when nothing is newer; no answer (offline,
        a git checkout) leaves the stored one as it is."""
        self._update_available = available
        if conclusive:
            self._store_offered_version(latest if available else None)
        if not hasattr(self, "update_btn") or not self.update_btn.winfo_exists():
            return
        self.update_btn.configure(
            style="Accent.TButton" if available else "TButton"
        )
        if available:
            from flextool.gui.hover_tooltip import attach_tooltip

            attach_tooltip(self.update_btn, "A newer FlexTool version is available.")

    def _store_offered_version(self, version: str | None) -> None:
        """Keep the offered FlexTool version (``None``: nothing newer) in the message store and recompute."""
        controller = getattr(self, "_messages", None)
        if controller is None:
            return
        try:
            if controller.center is not None:
                store = controller.center.store
            else:
                from flextool.gui.messages import MessageStore

                store = MessageStore(controller.store_path())
            if store.offered_version() == version:
                return
            store.set_offered_version(version)
        except Exception:  # noqa: BLE001 — the message list never breaks the update check
            logger.warning("Message list: the offered version was not stored", exc_info=True)
            return
        self._messages_recompute("other")

    # ── Native solver-stack compatibility self-check ──────────────
    def _check_polars_async(self, force: bool = False, from_crash: bool = False) -> None:
        """Probe — off the UI thread — whether the native solver stack
        (polars, highspy/HiGHS) runs on this machine.

        Runs once per environment: skipped when the cached fingerprint still
        matches (and not *force*d), or when ``FLEXTOOL_NO_ENV_CHECK`` is set.
        The probe runs the imports in a child process, so a native crash is
        observed via its exit code rather than taking down the GUI.

        *from_crash* means this was triggered by a scenario that just died
        natively; if the solver stack then probes clean, the crash was
        elsewhere (DB layer, mixed/conda env, network drive) and we say so.
        """
        if os.environ.get("FLEXTOOL_NO_ENV_CHECK"):
            return

        from flextool import env_check

        if not force and self.global_settings.polars_check_fingerprint == env_check.env_fingerprint():
            return

        def _worker() -> None:
            try:
                if env_check.proactive_polars_fix_needed():
                    # The CPU lacks the default polars runtime's features:
                    # fix before the probe (or a scenario) crashes on it.
                    # Normally the check at ``import flextool`` has already
                    # asked (and installed or exited) before polars loaded;
                    # this is the fallback for when it could not open its
                    # dialog, or pip reported success without the compatible
                    # runtime appearing.
                    self.post_to_main(self._offer_solver_fix, None, True)
                    return
                probe = env_check.probe_solver_stack()
            except Exception:
                logger.debug("solver-stack probe failed to run", exc_info=True)
                return
            self.post_to_main(self._apply_solver_probe, probe, from_crash)

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_solver_probe(self, probe, from_crash: bool = False) -> None:
        """Handle a solver-stack probe result on the main thread."""
        from flextool import env_check

        if probe.ok:
            # Healthy: remember this environment so we don't probe again
            # until the interpreter or a solver build changes.
            self.global_settings.polars_check_fingerprint = env_check.env_fingerprint()
            save_global_settings(get_projects_dir(), self.global_settings)
            if from_crash:
                # A scenario crashed natively yet the solver libraries import
                # and run fine — so the crash was not a solver wheel. Point at
                # the real culprit class instead of leaving the user guessing.
                message_box.tell(
                    self, "A scenario crashed: check your Python environment",
                    "The scenario stopped with a crash, but FlexTool's solver libraries work on this computer.",
                    env_check.unfixable_help(),
                    kind="warning", docs=_DOCS_TROUBLESHOOTING,
                )
            return

        if not probe.is_native_fault:
            # An ordinary error (e.g. a package not importable) that a build
            # swap would not fix — log it and stay out of the user's way.
            logger.warning("solver self-check: %s", probe.summary())
            return

        if not env_check.has_remediation(probe.failed_component):
            # A native crash with no package-level remedy (e.g. polar_high).
            message_box.tell(
                self, "FlexTool cannot run scenarios on this computer yet",
                "A solver library crashed when FlexTool tested it, and re-installing it would not help.",
                env_check.unfixable_help(),
                kind="error", docs=_DOCS_TROUBLESHOOTING,
            )
            return

        self._offer_solver_fix(probe)

    def _offer_solver_fix(self, probe, proactive: bool = False) -> None:
        """Ask the user to let FlexTool re-install the compatible build.

        *proactive*: no crash yet — the CPU flags show the processor lacks
        what the default polars runtime needs (*probe* is then ``None``).
        """
        from flextool import env_check

        if proactive:
            comp = "polars"
            verdict = env_check.cpu_verdict()
            steps = env_check.polars_compat_steps(sys.executable)
            intro = env_check.proactive_banner(verdict)
            title = "Install the compatible solver library?"
            paragraphs = [
                *env_check.compat_runtime_message(verdict, steps).split("\n\n"),
                "Until it is installed, scenarios do not run. FlexTool can run the command for you; "
                "the Execution window shows the progress.",
            ]
            buttons = (("Install", "install"), ("Not now", None))
        else:
            comp = probe.failed_component
            steps = env_check.remediation_steps(comp, sys.executable)
            intro = env_check.remediation_banner(comp)
            what = {
                "polars": "The 'polars' data library",
                "highspy": "The HiGHS solver (highspy)",
            }.get(comp, "A solver library")
            title = "Re-install the solver libraries?"
            paragraphs = [
                f"{what} crashed when FlexTool tested it, so scenarios cannot run on this computer.",
                "FlexTool can re-install a compatible version; the Execution window shows the progress.",
            ]
            buttons = (("Re-install", "reinstall"), ("Not now", None))
        if not steps:
            return
        if message_box.ask(self, title, *paragraphs, buttons=buttons) is None:
            return

        from flextool.gui.execution_manager import JobType

        self._run_cli_job(
            steps,
            job_type=JobType.ENV_REPAIR,
            description=f"Fix {comp} compatibility",
            action_key="solver_compat_fix",
            intro=intro,
            on_finish=self._on_solver_fix_finished,
        )

    def _on_solver_fix_finished(self, success: bool, _output: str) -> None:
        """After the fix job: re-probe and cache the verdict (main thread)."""
        from flextool import env_check

        reprobe = env_check.probe_solver_stack()
        if self.execution_mgr is not None:
            # Surface the re-check result in the same log the fix wrote to.
            for job in self.execution_mgr.get_jobs():
                if job.action_key == "solver_compat_fix":
                    self.execution_mgr.append_stdout(job.job_id, "\n" + reprobe.summary())
                    break

        if reprobe.ok:
            self.global_settings.polars_check_fingerprint = env_check.env_fingerprint()
            save_global_settings(get_projects_dir(), self.global_settings)
            message_box.tell(
                self, "Solver libraries fixed",
                "FlexTool re-installed them and checked that they run. You can run scenarios now.",
            )
        else:
            message_box.tell(
                self, "The solver libraries still do not work",
                "After the re-install they still fail FlexTool's test; the Execution window shows the details.",
                env_check.unfixable_help(),
                kind="error", docs=_DOCS_TROUBLESHOOTING,
            )

    def _show_project_dialog_if_needed(self) -> None:
        """Open the ProjectDialog if no project is currently loaded."""
        if self.current_project is not None:
            return
        self._open_project_dialog()

    # ── Project combo events ─────────────────────────────────────────

    def _refresh_project_combo(self) -> None:
        """Repopulate the project dropdown with current project list."""
        projects = list_projects()
        self.project_combo["values"] = projects
        if self.current_project and self.current_project in projects:
            self.project_combo.set(self.current_project)
        elif not self.current_project:
            self.project_combo.set("")

    def _on_project_combo_selected(self, _event: tk.Event) -> None:  # type: ignore[type-arg]
        selected = self.project_combo.get()
        if selected and selected != self.current_project:
            self._switch_project(selected)

    def _on_combo_rename(self, _event: tk.Event) -> None:  # type: ignore[type-arg]
        """Trigger rename of the current project via a simple dialog."""
        if not self.current_project:
            message_box.tell(
                self, "Open a project first",
                "Choose a project in the Project list at the top, or create one with Projects….",
            )
            return

        new_name = simpledialog.askstring(
            "Rename project",
            f"New name for '{self.current_project}':",
            initialvalue=self.current_project,
            parent=self,
        )
        if not new_name or new_name.strip() == self.current_project:
            return
        new_name = new_name.strip()

        # The AI assistant's chat window closes first and its workers get a
        # moment to finish; one still running a tool call refuses the rename.
        if not self._assistant.before_project_change(self.current_project):
            message_box.tell(self, "Wait for the AI assistant", ASSISTANT_STILL_FINISHING)
            return
        try:
            rename_project(self.current_project, new_name)
        except FileExistsError:
            message_box.tell(
                self, "Choose another project name", f"A project named '{new_name}' already exists.",
                kind="warning",
            )
            self._assistant.ensure_open(self.current_project)
            return
        except FileNotFoundError:
            message_box.tell(
                self, "This project no longer exists",
                f"'{self.current_project}' was moved or deleted outside FlexTool.",
                kind="error",
            )
            return
        except OSError as exc:
            logger.warning("Renaming project %s failed", self.current_project, exc_info=True)
            message_box.tell(
                self, "The project was not renamed", str(exc), "The full error is in the FlexTool log.",
                kind="error",
            )
            self._assistant.ensure_open(self.current_project)
            return

        # Update global settings if the renamed project was the recent one
        if self.global_settings.recent_project == self.current_project:
            self.global_settings.recent_project = new_name
            save_global_settings(get_projects_dir(), self.global_settings)

        self._switch_project(new_name)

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
            for sz in (9, 10, 11, 12, 14):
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
        for sz in (8, 9, 10, 11, 12, 14):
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

        from flextool.gui.ui_metrics import setup_fonts, get_metrics
        _code_pt = self._resolve_code_pt(size_pt)
        setup_fonts(self, body_pt=size_pt, code_pt=_code_pt)
        # Treeview rowheight depends on line-height — recompute & re-apply.
        _m = get_metrics(self)
        ttk.Style().configure("Treeview", rowheight=_m.row_height)
        self._char_width = _m.cw
        self._line_height = _m.lh
        # Section headers use _bold_font = SunValleyBodyStrongFont (an sv_ttk
        # pixel font), which setup_fonts does NOT touch — it tracks the body
        # via the one-time scale_theme_fonts pass, not this slider. So header
        # size is intentionally decoupled from the live body-font slider here.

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
        body_pt = self.global_settings.font_size_pt or 10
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

    def _open_project_dialog(self) -> None:
        """Open the ProjectDialog and handle its result.

        If the currently-open project was deleted via the dialog, reset
        the main window to a no-project state (clear combo, drop child
        windows, repopulate combo) before honouring any new selection.
        """
        # Import here to avoid circular imports at module level
        from flextool.gui.dialogs.project_dialog import ProjectDialog

        dlg = ProjectDialog(
            self, current_project=self.current_project,
            before_project_change=self._assistant.before_project_change,
            jobs_running=self._project_jobs_running,
        )

        # The open project under the name the dialog left it with (it may
        # have been renamed there).
        current = dlg.renamed_current or self.current_project

        # Handle deletion of the currently-open project before any
        # potential switch — _switch_project below would otherwise
        # overwrite current_project and mask the deletion.
        deleted = bool(current) and current in dlg.deleted_names
        if deleted:
            self._reset_to_no_project()

        if dlg.result:
            self._switch_project(dlg.result)
        elif dlg.renamed_current and not deleted:
            # The open project was renamed: open it under its new name.
            if self.global_settings.recent_project == self.current_project:
                self.global_settings.recent_project = dlg.renamed_current
            self._switch_project(dlg.renamed_current)
        else:
            # No project opened — refresh the combo so any deletions
            # are reflected even if the user cancelled afterwards.
            self._refresh_project_combo()
            # A rename or deletion of the open project that was refused or
            # failed left it open: keep its AI assistant runtime file.
            if self.current_project and not deleted:
                self._assistant.ensure_open(self.current_project)

    def _project_jobs_running(self, name: str) -> bool:
        """Whether project *name* has running or pending execution jobs (only the open project can)."""
        return (name == self.current_project and self.execution_mgr is not None
                and self.execution_mgr.has_pending_or_running())

    def _reset_to_no_project(self) -> None:
        """Tear down per-project state after the open project is deleted."""
        # Close child windows tied to the deleted project.
        self._assistant.close_for_project()
        if self.execution_mgr is not None:
            try:
                self.execution_mgr.kill_all(KILL_REASON_PROJECT_DELETED)
            except Exception:
                logger.warning(
                    "Failed to kill execution jobs after project deletion",
                    exc_info=True,
                )
        if self.execution_window is not None and self.execution_window.winfo_exists():
            self.execution_window.destroy()
        self.execution_window = None
        if self._result_viewer is not None and self._result_viewer.winfo_exists():
            self._result_viewer.destroy()
        self._result_viewer = None
        self.execution_mgr = None
        self.output_action_mgr = None

        self.current_project = None
        # Clear "recent project" so a future launch doesn't try to
        # re-open the deleted one.
        if self.global_settings.recent_project:
            self.global_settings.recent_project = ""
            try:
                save_global_settings(get_projects_dir(), self.global_settings)
            except Exception:
                logger.warning(
                    "Failed to clear recent project after deletion",
                    exc_info=True,
                )

        # Reset UI: combo, title, highlight the Project button.
        self._refresh_project_combo()
        self.project_combo.set("")
        self.title("FlexTool")
        try:
            self.project_menu_btn.configure(style="Accent.TButton")
        except tk.TclError:
            pass

    def _on_reset_window_layout(self) -> None:
        """Clear all saved window/sash positions and apply defaults.

        Resets:
          * ResultViewer window_geometry (all monitor configurations),
            left_pane_width, scenario_pane_height and the recorded layout_cw.
          * ExecutionWindow exec_jobs_sash, exec_jobs_layout_cw and the saved
            per-configuration geometry.
          * The main window's saved per-configuration geometry.
          * The AI assistant window's saved per-configuration geometry.

        Any currently open ResultViewer / ExecutionWindow / AI assistant
        window is closed; the next time it opens it uses computed defaults.
        The main-window default applies on next launch.
        """
        confirm = message_box.ask(
            self, "Reset the window layout?",
            "FlexTool forgets the saved sizes and positions of its windows. The result viewer, the Execution "
            "window and the AI assistant window close now and open at their default size next time; the main "
            "window does so at the next start.",
            buttons=(("Reset", "reset"), ("Cancel", None)), kind="danger",
        )
        if confirm is None:
            return

        # The AI assistant window writes its size at close, so it closes
        # before the saved sizes are cleared.
        self._assistant.close_window()

        # Project-scoped settings (viewer) — only if a project is loaded
        if self.current_project:
            vs = self.project_settings.viewer_settings
            vs.window_geometry = {}
            vs.left_pane_width = 0
            vs.scenario_pane_height = 0
            vs.layout_cw = 0
            try:
                projects_dir = get_projects_dir()
                project_path = projects_dir / self.current_project
                save_project_settings(project_path, self.project_settings)
            except Exception:
                logger.warning(
                    "Failed to save project settings after layout reset",
                    exc_info=True,
                )

        # Global settings (execution-window sash + saved geometries)
        self.global_settings.exec_jobs_sash = 0
        self.global_settings.exec_jobs_layout_cw = 0
        self.global_settings.exec_jobs_geometry = {}
        self.global_settings.main_window_geometry = {}
        self.global_settings.main_window_layout_cw = 0
        self.global_settings.assistant_window_geometry = {}
        self.global_settings.assistant_window_layout_cw = 0
        try:
            save_global_settings(get_projects_dir(), self.global_settings)
        except Exception:
            logger.warning(
                "Failed to save global settings after layout reset",
                exc_info=True,
            )

        # Close any open child windows so defaults take effect next open
        if self._result_viewer is not None and self._result_viewer.winfo_exists():
            self._result_viewer.destroy()
        self._result_viewer = None

        if self.execution_window is not None and self.execution_window.winfo_exists():
            self.execution_window.destroy()
        self.execution_window = None

        message_box.tell(self, "Window layout reset", "The windows open at their default size next time.")

    # ── Theme toggle ──────────────────────────────────────────────

    def _on_theme_change(self) -> None:
        """Handle theme radio button change: save setting and inform user."""
        new_theme = self._theme_var.get()
        self.global_settings.theme = new_theme
        save_global_settings(get_projects_dir(), self.global_settings)
        message_box.tell(self, "Restart FlexTool to change the theme", "The new theme is used after a restart.")

    # ── Project switching ────────────────────────────────────────────

    def _switch_project(self, name: str) -> None:
        """Switch to the project with the given *name*."""
        # Close execution window and manager from the previous project
        if self.execution_mgr is not None and self.execution_mgr.has_pending_or_running():
            result = message_box.ask(
                self, "Stop the running jobs?",
                "Jobs of this project are still running or waiting. Switching project stops all of them.",
                buttons=_STOP_AND_SWITCH, kind="danger", docs=_DOCS_EXECUTION,
            )
            if result is None:
                # Reset the combo back – it already shows the new name
                self.project_combo.set(self.current_project or "")
                return
            self.execution_mgr.kill_all(KILL_REASON_PROJECT_SWITCHED)

        # The AI assistant's chat window belongs to the previous project.
        self._assistant.close_for_project()
        if self.execution_window is not None and self.execution_window.winfo_exists():
            self.execution_window.destroy()
        self.execution_window = None
        if self._result_viewer is not None and self._result_viewer.winfo_exists():
            self._result_viewer.destroy()
        self._result_viewer = None
        self.execution_mgr = None
        self.output_action_mgr = None

        self.current_project = name

        # Remove green highlight from Project menu button
        self.project_menu_btn.configure(style="TButton")

        # Update combo
        self._refresh_project_combo()
        self.project_combo.set(name)

        # Update window title
        self.title(f"FlexTool \u2014 {name}")

        # Save as recent
        self.global_settings.recent_project = name
        save_global_settings(get_projects_dir(), self.global_settings)

        # Load project settings
        projects_dir = get_projects_dir()
        project_path = projects_dir / name
        # A project imported by an earlier 4.4 build has its shipped solver options in imported_solver_config/,
        # which no run reads: rename it to solver_config/ (screened) before any job of the project is built.
        from flextool._solver_config_source import note_project_set_up_here
        from flextool.project_package import adopt_imported_solver_config
        for line in adopt_imported_solver_config(project_path):
            logger.info(line)
            print(line, flush=True)
        # Item 240 B3: a project whose solver_config/ holds nothing but FlexTool's defaults, with no received file
        # waiting for review, is noted as set up here, so option files put there later are trusted.
        note_project_set_up_here(project_path)
        solver_defaults_reset = False

        def _on_solver_defaults_reset() -> None:
            nonlocal solver_defaults_reset
            solver_defaults_reset = True

        self.project_settings = load_project_settings(
            project_path, on_solver_defaults_reset=_on_solver_defaults_reset,
        )
        if solver_defaults_reset:
            # Printed once: saving records the updated solver settings (their revision) in settings.yaml.  The
            # message list keeps it until dismissed (posted below, once the project's list exists).
            _notice = solver_defaults_notice(name)
            logger.warning("%s", _notice)
            print(_notice, flush=True)
            save_project_settings(project_path, self.project_settings)

        # Create input source manager and scenario managers
        self.input_source_mgr = InputSourceManager(project_path, self.project_settings)
        self.avail_scenario_mgr = AvailableScenarioManager(self.project_settings)
        self.exec_scenario_mgr = ExecutedScenarioManager(
            project_path, self.project_settings
        )
        self.output_action_mgr = OutputActionManager(
            project_path=project_path,
            settings=self.project_settings,
            execution_mgr=self.execution_mgr,
            on_complete=self._on_output_action_complete,
        )

        # Sync auto-generate checkboxes with loaded settings
        self._load_auto_gen_vars()

        # A new message list for this project (nothing seen yet).
        if getattr(self, "_messages", None) is not None:
            from flextool.gui.message_sources import project_sources

            self._messages.open_project(name, sources=project_sources(self, project_path, name),
                                        folder=project_path)
            if solver_defaults_reset and self._messages.center is not None:
                from datetime import datetime

                from flextool.gui.messages import project_key

                self._messages.center.post_event(
                    "solver_defaults_updated", project_key(project_path), f"Project {name}",
                    run=datetime.now().isoformat(timespec="seconds"),
                )

        self._clear_all_lists()
        self._refresh_input_sources(trigger="project_open")
        self._refresh_executed_scenarios()

        # One-shot cleanup: drop scenario references from settings.yaml
        # that no longer correspond to either an available input scenario
        # or an on-disk output folder. This handles drift from prior
        # sessions where sources were removed without a follow-up sweep.
        if self._prune_dangling_scenario_state():
            self._save_current_settings()
            # Re-render lists to drop any pruned entries from view.
            self._refresh_executed_scenarios()

        # Start periodic lock file checking
        self._start_lock_check_timer()

        # Keep the AI assistant's runtime context file of this project.
        self._assistant.project_opened(name)

    def _clear_all_lists(self) -> None:
        """Clear all treeview widgets."""
        for item in self.input_sources_tree.get_children():
            self.input_sources_tree.delete(item)
        for item in self.available_tree.get_children():
            self.available_tree.delete(item)
        for item in self.executed_tree.get_children():
            self.executed_tree.delete(item)

    # ── Window close ─────────────────────────────────────────────────

    def _cleanup_execution_jobs(self) -> None:
        """Stop every job and wait for their run records (``ExecutionManager.cleanup``) without a frozen window.

        With jobs running, the main window is hidden and a small note says what is happening; ``cleanup`` calls
        back about every 0.1 s and the note's ``update`` keeps the event loop going, so the system never marks the
        window "Not responding".  The wait is bounded by ``CLEANUP_WAIT_S``.
        """
        mgr = self.execution_mgr
        if mgr is None:
            return
        if not mgr.has_pending_or_running():
            mgr.cleanup()
            return
        note: tk.Toplevel | None = None
        try:
            self.withdraw()
            note = tk.Toplevel(self)
            note.title("FlexTool")
            note.protocol("WM_DELETE_WINDOW", lambda: None)  # closing is already under way
            ttk.Label(note, text="Stopping the runs and finishing their run records\u2026",
                      padding=16).pack()
            note.update()
        except tk.TclError:
            note = None

        def progress() -> None:
            if note is not None:
                try:
                    note.update()
                except tk.TclError:
                    pass

        try:
            mgr.cleanup(progress=progress)
        finally:
            if note is not None:
                try:
                    note.destroy()
                except tk.TclError:
                    pass

    def _on_close(self) -> None:
        """Save state and close the application."""
        # Warn if executions are still active
        if self.execution_mgr is not None and self.execution_mgr.has_pending_or_running():
            result = message_box.ask(
                self, "Stop the running jobs?",
                "Jobs are still running or waiting. Closing FlexTool stops all of them.",
                buttons=_STOP_AND_CLOSE, kind="danger",
            )
            if result is None:
                return

        # The message list: its window closes (recording what it listed), a pending auto-show is cancelled.
        if getattr(self, "_messages", None) is not None:
            self._messages.close()

        # The AI assistant: windows withdrawn, answers stopped without asking
        # (what was received is saved, a running tool call is recorded as not
        # run), runtime file deleted, expired chats purged — within 3 s.  Before
        # the settings are saved below: the chat window's size goes into them.
        try:
            self._assistant.on_flextool_close()
        except Exception:
            logger.exception("Error closing the AI assistant")

        # Kill all running subprocesses (cleanup is idempotent).  It waits for
        # the stopped jobs' run records (at most CLEANUP_WAIT_S): the window is
        # hidden first and a small note keeps the event loop going meanwhile.
        try:
            if self.execution_mgr is not None:
                self._cleanup_execution_jobs()
        except Exception:
            logger.exception("Error killing execution jobs during close")

        # Cancel periodic lock check timer
        try:
            if self._lock_check_timer_id is not None:
                self.after_cancel(self._lock_check_timer_id)
                self._lock_check_timer_id = None
        except Exception:
            pass

        # Clear xlsx pre-conversion state
        self._xlsx_converting_sources.clear()
        self._xlsx_conversion_queue.clear()
        self._xlsx_pending_scenarios.clear()

        # Close execution window if open
        try:
            if self.execution_window is not None and self.execution_window.winfo_exists():
                self.execution_window.destroy()
        except Exception:
            pass
        self.execution_window = None
        self.execution_mgr = None

        # Close result viewer if open
        try:
            if self._result_viewer is not None and self._result_viewer.winfo_exists():
                self._result_viewer.destroy()
        except Exception:
            pass
        self._result_viewer = None

        # Save all current settings
        if self.current_project:
            try:
                self.global_settings.recent_project = self.current_project
                save_global_settings(get_projects_dir(), self.global_settings)

                # Persist auto-generate settings
                self.project_settings.auto_generate_scen_plots = self.auto_scen_plots_var.get()
                self.project_settings.auto_generate_scen_excels = self.auto_scen_excels_var.get()
                self.project_settings.auto_generate_scen_csvs = self.auto_scen_csvs_var.get()
                self.project_settings.auto_generate_comp_plots = self.auto_comp_plots_var.get()
                self.project_settings.auto_generate_comp_spinedb = self.auto_comp_spinedb_var.get()
                self.project_settings.auto_generate_comp_excel = self.auto_comp_excel_var.get()
                self.project_settings.debug_level = self.debug_var.get()
                self.project_settings.save_memory = self.save_memory_var.get()

                # Persist solver options.  Reuse the trace handler so
                # the validate + commit logic stays in one place.
                self._on_auto_gen_toggled()

                # Persist scenario order
                if self.avail_scenario_mgr:
                    self.project_settings.scenario_order = (
                        self.avail_scenario_mgr.get_order()
                    )

                # Persist checkbox states
                self._collect_checked_input_sources()
                self._collect_checked_available_scenarios()
                self._collect_checked_executed_scenarios()

                project_path = get_projects_dir() / self.current_project
                save_project_settings(project_path, self.project_settings)
            except Exception:
                logger.exception("Error saving settings during close")

        # Persist the main-window placement keyed by monitor configuration.
        # Done unconditionally (even with no open project) so the menu
        # reopens where the user left it on this layout.
        try:
            from flextool.gui.ui_metrics import monitor_signature
            self.global_settings.main_window_geometry[monitor_signature(self)] = (
                self.geometry()
            )
            self.global_settings.main_window_layout_cw = self._char_width
            save_global_settings(get_projects_dir(), self.global_settings)
        except Exception:
            logger.exception("Error saving main-window geometry during close")

        try:
            self.destroy()
        except Exception:
            pass

    # ── Periodic lock file checking ───────────────────────────────────

    def _start_lock_check_timer(self) -> None:
        """Start (or restart) the periodic lock file check timer."""
        if self._lock_check_timer_id is not None:
            self.after_cancel(self._lock_check_timer_id)
        self._lock_check_timer_id = self.after(5000, self._check_lock_files)

    def _check_lock_files(self) -> None:
        """Periodically check lock file status for existing input sources.

        Updates the status indicator column in the input sources Treeview
        without doing a full directory re-scan.
        """
        if self.input_source_mgr is None:
            self._lock_check_timer_id = None
            return

        changed = False

        def is_external(iid):
            return iid.startswith(_EXT_IID_PREFIX)

        sources_by_name = {s.name: s for s in self.input_source_mgr._sources}
        for item in self.input_sources_tree.get_children():
            values = self.input_sources_tree.item(item, "values")
            if not values:
                continue
            source_name = _source_name_from_iid(item)
            old_status_char = values[3]
            if is_external(item):
                source = next(
                    (s for s in self.input_source_mgr._sources
                     if s.name == source_name and s.external_rel_path),
                    None,
                )
            else:
                source = sources_by_name.get(source_name)
            if source is not None:
                filepath = self.input_source_mgr.resolve_path(source)
            else:
                filepath = self.input_source_mgr.input_dir / source_name

            if not filepath.exists():
                continue

            is_locked = self.input_source_mgr._check_lock(filepath)
            # For sqlite files, also check if a tracked editor process is running
            if (
                not is_locked
                and source_name.lower().endswith(".sqlite")
                and self.db_editor_mgr.is_editor_running(source_name)
            ):
                is_locked = True
            # Also treat sources being pre-converted as locked
            if not is_locked and source_name in self._xlsx_converting_sources:
                is_locked = True
            if is_locked and old_status_char != STATUS_EDITING:
                self.input_sources_tree.set(item, "status", STATUS_EDITING)
                changed = True
            elif not is_locked and old_status_char == STATUS_EDITING:
                # Lock was released -- mark as OK (will be verified on next full refresh)
                self.input_sources_tree.set(item, "status", STATUS_OK)
                changed = True

        if changed:
            self._update_input_button_states()
            # Update editing source background in available scenarios
            self._update_available_scenario_tags()

        # Re-schedule
        self._lock_check_timer_id = self.after(5000, self._check_lock_files)

    # ── Button enable/disable during operations ───────────────────────

    def _set_buttons_enabled(self, enabled: bool) -> None:
        """Enable or disable major action buttons.

        This is a safeguard against clicking buttons while the GUI is
        processing an operation.
        """
        state = "normal" if enabled else "disabled"
        buttons = [
            self.add_source_btn,
            self.edit_source_btn,
            self.convert_source_btn,
            self.delete_source_btn,
            self.refresh_btn,
            self.add_to_execution_btn,
            self.calibrate_btn,
            self.delete_results_btn,
            self.plot_menu_btn,
            self.execution_menu_btn,
            self.view_results_btn,
        ]
        for btn in buttons:
            try:
                btn.configure(state=state)
            except Exception:
                pass
        # Output status buttons
        for btn in self.output_status_labels.values():
            try:
                btn.configure(state=state)
            except Exception:
                pass
        for btn in self.output_action_btns.values():
            try:
                btn.configure(state=state)
            except Exception:
                pass

    # ── Drag-to-select for Treeviews ────────────────────────────────

    def _on_tree_drag_select(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Extend selection to the item under the cursor during B1 drag."""
        tree = event.widget
        if not isinstance(tree, ttk.Treeview):
            return
        item = tree.identify_row(event.y)
        if item:
            tree.selection_add(item)

    # ── Treeview checkbox toggle handlers ────────────────────────────
    # These detect a click on the "check" column and toggle the character.

    def _toggle_check(self, tree: ttk.Treeview, item: str, col: str) -> None:
        """Toggle a checkbox character in *tree* for *item* in *col*."""
        current = tree.set(item, col)
        new_value = CHECK_OFF if current == CHECK_ON else CHECK_ON
        tree.set(item, col, new_value)

    # ── Column sort handlers ──────────────────────────────────────

    def _update_sort_headings(
        self,
        tree: ttk.Treeview,
        active_col: str,
        col_labels: dict[str, str],
    ) -> None:
        """Update heading text to show ▲ indicator on the active sort column."""
        for col, label in col_labels.items():
            if col == active_col:
                tree.heading(col, text=f"{label} \u25b2")
            else:
                tree.heading(col, text=label)

    _INPUT_COL_LABELS: dict[str, str] = {"name": "Name", "number": "#"}
    _AVAIL_COL_LABELS: dict[str, str] = {"scenario_name": "Scenario", "source_num": "#"}
    _EXEC_COL_LABELS: dict[str, str] = {
        "scenario_name": "Scenario", "source_num": "#", "timestamp": "Timestamp",
    }

    def _sort_input_by_name(self) -> None:
        """Sort input sources tree alphabetically by name."""
        self._input_sort_mode = "alpha"
        self._update_sort_headings(self.input_sources_tree, "name", self._INPUT_COL_LABELS)
        self._sort_tree_items(self.input_sources_tree, col_index=1, numeric=False)

    def _sort_input_by_number(self) -> None:
        """Sort input sources tree by source number."""
        self._input_sort_mode = "number"
        self._update_sort_headings(self.input_sources_tree, "number", self._INPUT_COL_LABELS)
        self._sort_tree_items(self.input_sources_tree, col_index=2, numeric=True)

    def _sort_available_by_name(self) -> None:
        """Sort available scenarios tree alphabetically by scenario name."""
        self._available_sort_mode = "alpha"
        self._update_sort_headings(self.available_tree, "scenario_name", self._AVAIL_COL_LABELS)
        self._sort_tree_items(self.available_tree, col_index=2, numeric=False)

    def _sort_available_by_number(self) -> None:
        """Sort available scenarios tree by source number."""
        self._available_sort_mode = "number"
        self._update_sort_headings(self.available_tree, "source_num", self._AVAIL_COL_LABELS)
        self._sort_tree_items(self.available_tree, col_index=1, numeric=True)

    def _sort_executed_by_name(self) -> None:
        """Sort executed scenarios tree alphabetically by scenario name."""
        self._executed_sort_mode = "alpha"
        self._update_sort_headings(self.executed_tree, "scenario_name", self._EXEC_COL_LABELS)
        self._sort_tree_items(self.executed_tree, col_index=2, numeric=False)

    def _sort_executed_by_number(self) -> None:
        """Sort executed scenarios tree by source number."""
        self._executed_sort_mode = "number"
        self._update_sort_headings(self.executed_tree, "source_num", self._EXEC_COL_LABELS)
        self._sort_tree_items(self.executed_tree, col_index=1, numeric=True, secondary_col=4)

    def _sort_executed_by_timestamp(self) -> None:
        """Sort executed scenarios tree by timestamp."""
        self._executed_sort_mode = "timestamp"
        self._update_sort_headings(self.executed_tree, "timestamp", self._EXEC_COL_LABELS)
        self._sort_tree_items(self.executed_tree, col_index=4, numeric=False)

    def _sort_tree_items(
        self,
        tree: ttk.Treeview,
        col_index: int,
        numeric: bool,
        secondary_col: int | None = None,
    ) -> None:
        """Re-sort existing treeview items in place by the given column."""
        items = [(tree.item(iid, "values"), iid) for iid in tree.get_children()]
        if numeric:
            def sort_key(pair: tuple) -> tuple:
                vals = pair[0]
                try:
                    primary = int(vals[col_index])
                except (ValueError, IndexError):
                    primary = 0
                secondary = ""
                if secondary_col is not None:
                    try:
                        secondary = str(vals[secondary_col])
                    except IndexError:
                        pass
                return (primary, secondary)
        else:
            def sort_key(pair: tuple) -> tuple:  # type: ignore[no-redef]
                vals = pair[0]
                try:
                    return (str(vals[col_index]).lower(),)
                except IndexError:
                    return ("",)

        items.sort(key=sort_key)
        for idx, (_vals, iid) in enumerate(items):
            tree.move(iid, "", idx)

    def _on_input_sources_toggled(self, _changed: list[str]) -> None:
        """CheckTreeController callback for input_sources_tree."""
        self._update_available_scenarios()
        self._save_checked_input_sources()

    def _on_input_source_dblclick(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Double-click on an input source row opens it for editing; a red row with a message opens that message."""
        item = self.input_sources_tree.identify_row(event.y)
        if item and not _is_ghost_iid(item):
            # Select the item so _on_edit_source sees it as selected
            self.input_sources_tree.selection_set(item)
            if self._open_row_message(item):
                return
            self._on_edit_source()

    def _on_input_source_return(self, _event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Enter on a red row with a message opens that message (other rows: nothing, as before)."""
        item = self.input_sources_tree.focus()
        return "break" if item and self._open_row_message(item) else None

    def _row_message_subject(self, item: str) -> str | None:
        """The database key of the red ("error") row *item*, else ``None``."""
        mgr = self.input_source_mgr
        if mgr is None or _is_ghost_iid(item) or not self.input_sources_tree.tag_has("error", item):
            return None
        name = _source_name_from_iid(item)
        source = next((s for s in mgr._sources if s.name == name), None)
        if source is None:
            return None
        from flextool.gui.messages import database_key
        return database_key(mgr.resolve_path(source))

    def _open_row_message(self, item: str) -> bool:
        """Open the message list at the first message about the red row *item*; ``False`` when there is none."""
        messages = getattr(self, "_messages", None)
        subject = self._row_message_subject(item)
        return messages is not None and subject is not None and messages.open_about(subject)

    def _on_available_toggled(self, _changed: list[str]) -> None:
        """CheckTreeController callback for available_tree."""
        self._update_add_to_execution_style()
        self._save_checked_available_scenarios()

    def _on_executed_toggled(self, _changed: list[str]) -> None:
        """CheckTreeController callback for executed_tree."""
        self._update_output_status()
        self._save_checked_executed_scenarios()

    def _on_executed_click(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Handle the "view" column on click; check column is owned by the controller."""
        tree = self.executed_tree
        region = tree.identify_region(event.x, event.y)
        if region != "cell":
            return
        column = tree.identify_column(event.x)
        if column == "#4":  # "view" column
            item = tree.identify_row(event.y)
            if item:
                values = tree.item(item, "values")
                if values and values[3]:
                    self._open_executed_row(item)

    def _executed_row_checkable(self, item: str) -> bool:
        """Whether an executed-tree row may be checked (``run_record.results_usable`` of its folder's record)."""
        info = self._executed_row_info.get(item)
        return info is None or info.checkable

    def _open_executed_row(self, item: str) -> None:
        """The ▶ of an executed row: its results, or, when its latest run did not succeed, that run's log."""
        values = self.executed_tree.item(item, "values")
        if not values:
            return
        if not self._executed_row_checkable(item):
            self._open_run_log(item)
            return
        try:
            src_num = int(values[1])
        except (ValueError, IndexError):
            src_num = None
        self._view_scenario_plots(values[2], src_num)

    def _open_run_log(self, item: str) -> None:
        """Show the ``_run.log`` of an executed row's folder in a log window."""
        from flextool.gui.output_log_window import OutputLogWindow
        from flextool.gui.scenario_key import resolve_subdir_for_read
        from flextool.run_record import RUN_LOG_FILE, read_log_excerpt

        if not self.current_project:
            return
        values = self.executed_tree.item(item, "values")
        info = self._executed_row_info.get(item)
        try:
            src_num = int(values[1])
        except (ValueError, IndexError):
            return
        subdir = resolve_subdir_for_read(self.project_settings.bare_output_owners, src_num, values[2])
        log_path = get_projects_dir() / project_paths.parquet_dir(self.current_project) / subdir / RUN_LOG_FILE
        window = OutputLogWindow(self, f"Run log: {subdir}")
        if info is not None and info.unusable_reason:
            window.append_line(f"# {info.unusable_reason}")
            window.append_line("")
        try:
            # Read and closed at once: the run may still be writing it (Windows keeps no lock then).  A long log
            # is shown as its head and tail, with a line that says how much is left out and where the whole is.
            text, _left_out = read_log_excerpt(log_path)
        except OSError as exc:
            window.append_line(f"No run log in {log_path.parent}: {exc}")
        else:
            for line in text.splitlines():
                window.append_line(line)
        window.mark_finished(False)

    def _on_executed_motion(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Over a row that cannot be checked, say why and that ▶ opens its log."""
        item = self.executed_tree.identify_row(event.y)
        info = self._executed_row_info.get(item) if item else None
        if info is None or info.checkable:
            self._hide_executed_state_tip()
            return
        tip_text = (
            f"{info.unusable_reason or 'latest run did not succeed'}.\n"
            "Its results cannot be checked for plots or comparison; click \u25b6 to open its log."
        )
        tip = self._executed_state_tip
        if tip is not None:
            try:
                tip.wm_geometry(f"+{event.x_root + 15}+{event.y_root + 10}")
                tip.children["!label"].configure(text=tip_text)
                return
            except (tk.TclError, KeyError):
                self._executed_state_tip = None
        tw = tk.Toplevel(self)
        tw.wm_overrideredirect(True)
        tw.wm_attributes("-topmost", True)
        tw.wm_geometry(f"+{event.x_root + 15}+{event.y_root + 10}")
        tk.Label(
            tw, text=tip_text, justify="left",
            background="#333333", foreground="#ffffff",
            relief="solid", borderwidth=1, padx=8, pady=4,
        ).pack()
        self._executed_state_tip = tw

    def _hide_executed_state_tip(self) -> None:
        if self._executed_state_tip is not None:
            try:
                self._executed_state_tip.destroy()
            except tk.TclError:
                pass
            self._executed_state_tip = None

    # ── Right-click context menus ──────────────────────────────────

    def _on_input_source_right_click(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Show context menu for input sources tree."""
        tree = self.input_sources_tree
        item = tree.identify_row(event.y)
        if item:
            # Select the right-clicked row if not already selected
            if item not in tree.selection():
                tree.selection_set(item)

        if item and _is_ghost_iid(item):
            self._show_ghost_source_menu(item, event)
            return

        menu = self._styled_popup_menu(self)
        menu.add_command(label="Edit", command=self._on_edit_source)
        menu.add_command(label="Convert", command=self._on_convert_source)
        source = self._frozen_menu_source(item)
        if source is not None:
            menu.add_separator()
            if source.status == "frozen_old":
                menu.add_command(
                    label="Migrate frozen database\u2026",
                    command=lambda s=source: self._on_migrate_frozen_source(s),
                )
            if source.frozen_label is None:
                menu.add_command(
                    label="Freeze database\u2026",
                    command=lambda s=source: self._on_freeze_source(s),
                )
            else:
                menu.add_command(
                    label="Unfreeze database",
                    command=lambda s=source: self._on_unfreeze_source(s),
                )
        menu.add_separator()
        menu.add_command(label="Delete", command=self._on_delete_source)
        menu.add_separator()
        menu.add_command(label="Refresh", command=self._on_refresh_sources)
        popup_at_pointer(menu, event)

    def _frozen_menu_source(self, item: str):
        """The live sqlite source of a right-clicked row, for the Freeze / Unfreeze actions (else ``None``)."""
        if not item or self.input_source_mgr is None:
            return None
        name = _source_name_from_iid(item)
        if not name.lower().endswith(".sqlite"):
            return None
        return next((s for s in self.input_source_mgr._sources if s.name == name), None)

    def _on_freeze_source(self, source) -> None:
        """Right-click "Freeze database…": ask a label and write the frozen marker (``flextool-freeze``)."""
        from flextool.update_flextool.frozen import MAX_LABEL_LENGTH, FreezeError, freeze

        assert self.input_source_mgr is not None
        path = self.input_source_mgr.resolve_path(source)
        if self.db_editor_mgr.has_uncommitted_changes(path):
            message_box.tell(
                self, "Commit or discard your changes first",
                f"{source.name} has changes in the database editor that are not committed. "
                "Commit or discard them, then freeze it.",
                kind="warning", docs=_DOCS_MIGRATION,
            )
            return
        label = simpledialog.askstring(
            "Freeze database",
            f"A frozen database is never upgraded without asking.\n"
            f"Label for {source.name} (at most {MAX_LABEL_LENGTH} characters), "
            f"for example \"Reference case 1.0\":",
            parent=self,
        )
        if label is None:
            return
        try:
            info = freeze(path, label)
        except FreezeError as exc:
            message_box.tell(self, "The database was not frozen", str(exc), kind="error", docs=_DOCS_MIGRATION)
            return
        except Exception as exc:
            logger.warning("Freezing %s failed", path, exc_info=True)
            message_box.tell(
                self, "The database was not frozen", f"{source.name}: {exc}", "The full error is in the FlexTool log.",
                kind="error", docs=_DOCS_MIGRATION,
            )
            return
        message_box.tell(
            self, "Database frozen",
            f"{source.name} is frozen: {info.describe()}. FlexTool asks before it upgrades this file.",
            docs=_DOCS_MIGRATION,
        )
        self._refresh_input_sources()

    def _on_unfreeze_source(self, source) -> None:
        """Right-click "Unfreeze database": remove the frozen marker after a confirm."""
        from flextool.update_flextool.frozen import unfreeze

        assert self.input_source_mgr is not None
        path = self.input_source_mgr.resolve_path(source)
        if message_box.ask(
            self, "Unfreeze this database?",
            f"FlexTool removes the frozen marker of {source.name} ('{source.frozen_label}'). "
            "It then upgrades the file like any other input source.",
            buttons=(("Unfreeze", "unfreeze"), ("Cancel", None)), kind="danger", docs=_DOCS_MIGRATION,
        ) is None:
            return
        try:
            unfreeze(path)
        except Exception as exc:
            logger.warning("Unfreezing %s failed", path, exc_info=True)
            message_box.tell(
                self, "The database was not unfrozen", f"{source.name}: {exc}", "The full error is in the FlexTool log.",
                kind="error",
            )
            return
        self._refresh_input_sources()

    def _on_migrate_frozen_source(self, source) -> None:
        """Right-click "Migrate frozen database…": ask again about a frozen source declined this session."""
        assert self.input_source_mgr is not None
        path = self.input_source_mgr.resolve_path(source)
        copy = self.input_source_mgr.migrated_copy_of(path)
        if copy is not None:
            message_box.tell(
                self, "Run the upgraded copy",
                f"{source.name} already has an upgraded copy, {copy.name}. Run the copy. "
                "To upgrade the frozen file again, delete the copy first.",
                docs=_DOCS_MIGRATION,
            )
            return
        self.input_source_mgr.undecline_frozen(path)
        self._refresh_input_sources()

    def _show_ghost_source_menu(self, item: str, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Context menu for a retired ghost row (deleted file, results remain).

        Offers re-linking the orphaned result folders to a live source
        (a cascade of current sources) or deleting the stale results
        outright. Either action lets the next refresh drop the ghost.
        """
        try:
            number = int(item[len(_GHOST_IID_PREFIX):])
        except ValueError:
            return

        menu = self._styled_popup_menu(self)
        live = [
            s for s in (self.input_source_mgr._sources if self.input_source_mgr else [])
        ]
        if live:
            relink = self._styled_popup_menu(menu)
            for src in live:
                relink.add_command(
                    label=f"{src.name}  (source {src.number})",
                    command=lambda n=src.number: self._relink_ghost_results(number, n),
                )
            menu.add_cascade(label="Re-link these results to…", menu=relink)
        else:
            menu.add_command(
                label="Re-link these results to… (no live source)",
                state="disabled",
            )
        menu.add_separator()
        menu.add_command(
            label="Delete these stale results",
            command=lambda: self._delete_ghost_results(number),
        )
        menu.add_separator()
        menu.add_command(label="Refresh", command=self._on_refresh_sources)
        popup_at_pointer(menu, event)

    def _delete_ghost_results(self, number: int) -> None:
        """Delete the orphaned result folders behind a retired ghost row."""
        if not self.input_source_mgr:
            return
        folders = self.input_source_mgr.result_folders_for_number(number)
        if not folders:
            self._refresh_input_sources()
            return
        names = [f.name for f, _ in folders]
        answer = message_box.ask(
            self, "Delete the old results?",
            f"{_folders(len(folders))} of input source {number}, which no longer exists:",
            message_box.all_names(names),
            "Deleting cannot be undone.",
            buttons=(("Delete", "delete"), ("Cancel", None)), kind="danger",
        )
        if answer is None:
            return
        self.input_source_mgr.delete_results(number)
        self._refresh_input_sources()
        self._refresh_executed_scenarios()

    def _relink_ghost_results(self, old_number: int, new_number: int) -> None:
        """Re-attribute a retired source's result folders to a live source."""
        if not self.input_source_mgr:
            return
        folders = self.input_source_mgr.result_folders_for_number(old_number)
        if not folders:
            self._refresh_input_sources()
            return
        answer = message_box.ask(
            self, f"Move these results to input source {new_number}?",
            f"{_folders(len(folders))} of the removed input source {old_number}:",
            message_box.name_list(f.name for f, _ in folders),
            f"Moving renames them so that they belong to input source {new_number}.",
            buttons=(("Move", "move"), ("Cancel", None)), kind="danger",
        )
        if answer is None:
            return
        _moved, conflicts = self.input_source_mgr.relink_results(
            old_number, new_number
        )
        self._refresh_input_sources()
        self._refresh_executed_scenarios()
        if conflicts:
            message_box.tell(
                self, "Some results were not moved",
                f"These folders already exist under input source {new_number}, or could not be moved, "
                "and were left as they are:",
                message_box.name_list(conflicts),
                kind="warning",
            )

    def _on_input_source_motion(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Show a tooltip when hovering over an error/empty row."""
        tree = self.input_sources_tree
        item = tree.identify_row(event.y)
        if not item:
            self._hide_input_status_tip()
            return
        values = tree.item(item, "values")
        if not values:
            self._hide_input_status_tip()
            return

        status_char = values[3]
        source_name = _source_name_from_iid(item)
        is_external = item.startswith(_EXT_IID_PREFIX)
        tip_lines: list[str] = []
        if _is_ghost_iid(item):
            ghost = next(
                (s for s in (self.input_source_mgr._last_ghosts
                             if self.input_source_mgr else [])
                 if f"{_GHOST_IID_PREFIX}{s.number}" == item),
                None,
            )
            count = ghost.result_count if ghost else 0
            named = ghost.name if ghost and not ghost.name.startswith("(source ") else None
            origin = f"input file '{named}'" if named else "a deleted input file"
            tip_lines.append(
                f"Retired source {values[2]}: {origin} is gone, but "
                f"{count} executed scenario result(s) still use it.\n"
                "Kept so the results stay attributable; it disappears "
                "automatically once those results are removed.\n"
                "Right-click to re-link the results to a live source or "
                "delete them."
            )
        elif status_char == STATUS_EMPTY:
            tip_lines.append("No scenarios found in this file.")
        elif status_char == STATUS_ERR:
            messages = getattr(self, "_messages", None)
            subject = self._row_message_subject(item)
            if messages is not None and subject is not None and messages.message_about(subject) is not None:
                tip_lines.append(ERROR_ROW_TIP)
            else:
                tip_lines.append("Could not read scenarios (invalid or missing file).")
        elif status_char == STATUS_EDITING:
            tip_lines.append("File is currently open for editing.")
        if not _is_ghost_iid(item) and self.input_source_mgr is not None:
            live = next(
                (s for s in self.input_source_mgr._sources if s.name == source_name),
                None,
            )
            if live is not None and live.frozen_note:
                tip_lines.append(live.frozen_note)
        if is_external:
            rel = self.project_settings.external_refs.get(source_name, "")
            tip_lines.append(
                f"External reference: {rel}\n"
                "Delete removes the reference only; the file stays in place."
            )
        if not tip_lines:
            self._hide_input_status_tip()
            return
        tip_text = "\n\n".join(tip_lines)

        # Show or reposition tooltip
        if self._input_status_tip is not None:
            try:
                self._input_status_tip.wm_geometry(
                    f"+{event.x_root + 15}+{event.y_root + 10}"
                )
                self._input_status_tip.children["!label"].configure(text=tip_text)
                return
            except (tk.TclError, KeyError):
                self._input_status_tip = None

        tw = tk.Toplevel(self)
        tw.wm_overrideredirect(True)
        tw.wm_attributes("-topmost", True)
        tw.wm_geometry(f"+{event.x_root + 15}+{event.y_root + 10}")
        lbl = tk.Label(
            tw, text=tip_text, justify="left",
            background="#333333", foreground="#ffffff",
            relief="solid", borderwidth=1, padx=8, pady=4,
        )
        lbl.pack()
        self._input_status_tip = tw

    def _hide_input_status_tip(self) -> None:
        """Destroy the input source status tooltip if visible."""
        if self._input_status_tip is not None:
            try:
                self._input_status_tip.destroy()
            except tk.TclError:
                pass
            self._input_status_tip = None

    def _on_available_right_click(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Show context menu for available scenarios tree."""
        tree = self.available_tree
        item = tree.identify_row(event.y)
        if item:
            if item not in tree.selection():
                tree.selection_set(item)
        menu = self._styled_popup_menu(self)
        menu.add_command(label="Check/uncheck selected", command=self._on_check_selected)
        menu.add_separator()
        menu.add_command(
            label="Add selected to execution jobs",
            command=self._on_add_selected_to_execution,
        )
        popup_at_pointer(menu, event)

    def _on_executed_right_click(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Show context menu for executed scenarios tree."""
        tree = self.executed_tree
        item = tree.identify_row(event.y)
        if item:
            if item not in tree.selection():
                tree.selection_set(item)

        menu = self._styled_popup_menu(self)
        menu.add_command(
            label="Check/uncheck selected",
            command=self._on_executed_space_from_menu,
        )
        menu.add_separator()
        # View — only if a single scenario is right-clicked and has plots
        if item:
            values = tree.item(item, "values")
            if values and values[3]:  # has view text
                menu.add_command(
                    label="View results" if self._executed_row_checkable(item) else "Open run log",
                    command=lambda i=item: self._open_executed_row(i),
                )
                menu.add_separator()
        menu.add_command(
            label="Delete irrevocably",
            command=self._on_delete_results,
        )
        popup_at_pointer(menu, event)

    def _on_executed_space_from_menu(self) -> None:
        """Toggle checkboxes for selected items in executed_tree (from context menu)."""
        self._executed_check_ctrl.toggle_selected()

    # ── Input source management ──────────────────────────────────────

    def _on_add_source(self) -> None:
        """Open the Add dialog and refresh sources if files were added."""
        if not self.current_project:
            message_box.tell(
                self, "Open a project first",
                "Choose a project in the Project list at the top, or create one with Projects….",
            )
            return

        # Remember existing sources so we can detect what's new
        old_sources: set[str] = set()
        if self.input_source_mgr:
            old_sources = {s.name for s in self.input_source_mgr._sources}

        from flextool.gui.dialogs.add_dialog import AddDialog

        project_path = get_projects_dir() / self.current_project
        self._ensure_execution_mgr()
        dlg = AddDialog(
            self, project_path,
            execution_mgr=self.execution_mgr,
            input_source_mgr=self.input_source_mgr,
            # Files the user chooses to migrate start converting immediately
            # (while the dialog is still open); their conversion callbacks
            # refresh the input sources again when finished.
            convert_callback=lambda name: self._convert_xlsx_to_sqlite(
                name, confirm=False, copied_to_input_sources=True
            ),
            update_xlsx_callback=self._update_xlsx_version,
        )
        if dlg.result:
            self._refresh_input_sources()
            self._autocheck_new_sources(old_sources)
        if dlg.old_convert_started:
            self._open_or_raise_execution_window()

    def _autocheck_new_sources(self, old_sources: set[str]) -> None:
        """Check (tick) newly added input sources and their available scenarios."""
        # 1. Check the new input sources in the input_sources_tree
        new_source_numbers: set[int] = set()
        for item in self.input_sources_tree.get_children():
            if _is_ghost_iid(item):
                continue  # never tick a retired ghost row
            values = self.input_sources_tree.item(item, "values")
            if values and _source_name_from_iid(item) not in old_sources:
                self.input_sources_tree.set(item, "check", CHECK_ON)
                try:
                    new_source_numbers.add(int(values[2]))
                except (ValueError, IndexError):
                    pass

        if not new_source_numbers:
            return

        # 2. Save input source check state so _update_available_scenarios sees them
        self._save_checked_input_sources()

        # 3. Rebuild available scenarios with the new sources included
        self._update_available_scenarios()

        # 4. Check all scenarios that belong to the new sources
        for item in self.available_tree.get_children():
            values = self.available_tree.item(item, "values")
            if values:
                try:
                    src_num = int(values[1])  # source_number column
                except (ValueError, IndexError):
                    continue
                if src_num in new_source_numbers:
                    self.available_tree.set(item, "check", CHECK_ON)

        # 5. Persist the updated check states
        self._save_checked_available_scenarios()

    def _on_refresh_sources(self) -> None:
        """Refresh input sources by re-scanning the directory."""
        if not self.input_source_mgr:
            return
        self._refresh_input_sources(trigger="refresh")

    def _run_db_migrations_with_ui(self) -> tuple[list[str], list[str]]:
        """Plan, gather consent for, and run pending DB migrations with UI.

        Returns ``(failure lines, copy errors)``: the lines of the "upgrade failed" box (``failure_lines``) and the
        errors of external files that could not be copied into the project.  Each upgraded file gets a
        ``database_upgraded`` event in the message list (one per database, design §3.1); the files that could not
        be planned are the input source manager's ``planning_notes``.  Step-level progress is streamed to the
        Execution window; a modal dialog keeps the interface locked until the run finishes.  A database upgraded
        across data version 85 has its storages converted (a test build's copy) or offered for conversion
        (:mod:`flextool.gui.storage_conversion`).
        """
        from flextool.gui.execution_manager import JobType

        assert self.input_source_mgr is not None
        mgr = self.input_source_mgr

        from flextool.gui import storage_conversion

        internal_to_migrate, external_to_migrate, frozen_to_migrate, _notes = mgr.plan_db_migrations()
        copy_errors: list[str] = []
        # A test build converts the storages of its copies once (those upgraded below, and any left unconverted).
        test_copies = ([p for p in mgr._registered_sqlite_paths() if project_paths.is_copy(p)]
                       if project_paths.active() else [])
        to_convert = storage_conversion.pending_test_copies(test_copies)

        if not internal_to_migrate and not external_to_migrate and not frozen_to_migrate and not to_convert:
            return [], copy_errors

        consent: str = "in_place"
        if external_to_migrate:
            consent = ask_external_migration_consent(self, external_to_migrate)

        # (name, path, mode, copy destination): mode "plain" migrates a source
        # that is not frozen, "frozen_in_place" a frozen one the user agreed to
        # change, "frozen_copy" migrates a copy and leaves the frozen file as is.
        final_list: list[tuple[str, Path, str, Path | None]] = [
            (name, path, "plain", None) for name, path in internal_to_migrate
        ]
        if consent == "in_place":
            for name, abs_path, _curr, _tgt in external_to_migrate:
                final_list.append((name, abs_path, "plain", None))
        elif consent == "copy_to_project":
            settings_changed = False
            for name, _abs_path, _curr, _tgt in external_to_migrate:
                dst, error = mgr.copy_external_to_project(name)
                if error is None:
                    final_list.append((name, dst, "plain", None))
                    settings_changed = True
                else:
                    copy_errors.append(error)
            if settings_changed:
                save_project_settings(
                    get_projects_dir() / self.current_project,
                    self.project_settings,
                )
        # consent == "cancel" -> skip externals entirely

        for entry in frozen_to_migrate:
            copy_path = mgr.frozen_copy_path(entry)
            choice = ask_frozen_migration_choice(
                self, entry.source_name, entry.path, entry.label,
                entry.current_version, entry.target_version, copy_path.name,
            )
            if choice == "copy":
                final_list.append((entry.source_name, entry.path, "frozen_copy", copy_path))
            elif choice == "in_place":
                final_list.append((entry.source_name, entry.path, "frozen_in_place", None))
            else:
                # The user chose it; the tree shows "frozen, older version".
                mgr.decline_frozen(entry.path)
                logger.info("%s is frozen and was not migrated (the user chose Cancel).", entry.source_name)

        if not final_list and not to_convert:
            return [], copy_errors

        total = len(final_list)
        title, note = (("Migrating databases", None) if final_list else
                       ("Converting storages", "The interface is locked until the storages of the test copies are "
                                               "converted. The summary is shown in the Execution window."))

        # Stream step-level progress to the Execution window (like conversion),
        # set up before the modal gate grabs input.
        self._ensure_execution_mgr()
        exec_mgr = self.execution_mgr
        job_id: int | None = None
        if exec_mgr is not None:
            job = exec_mgr.add_auxiliary_job(
                JobType.MIGRATION,
                "Database migration",
                "db_migration",
            )
            job_id = job.job_id
            exec_mgr.append_stdout(
                job_id, f"Migrating {total} database file(s) to the current version.\n" if total
                else "Converting the storages of test copies.\n"
            )
            self._open_or_raise_execution_window()
            if self.execution_window is not None:
                self.execution_window.select_job(job_id)

        dialog = MigrationProgressDialog(
            self,
            title=title,
            initial_status=f"Preparing to migrate {total} file(s)…" if total else "Preparing…",
            note=note,
        )

        def _emit(line: str) -> None:
            if exec_mgr is not None and job_id is not None:
                exec_mgr.append_stdout(job_id, line)

        from datetime import datetime

        run_id = datetime.now().isoformat(timespec="seconds")
        results: list[UpgradeResult] = []
        # Databases upgraded across version 85 whose storages could be converted (a normal build asks below).
        offers: list[storage_conversion.Offer] = []
        outcome = {"failed": False}

        def _worker() -> None:
            try:
                for i, (name, path, mode, copy_path) in enumerate(final_list, start=1):
                    if dialog.cancel_requested:
                        break
                    dialog.update_status(f"Migrating {name} ({i}/{total})…")
                    _emit(f"[{i}/{total}] {name}: checking database version…")

                    def _progress_cb(
                        curr: int,
                        target: int,
                        nxt: int,
                        _name: str = name,
                        _i: int = i,
                    ) -> None:
                        dialog.update_status(
                            f"Migrating {_name} ({_i}/{total})… "
                            f"step v{curr} → v{nxt} (target v{target})"
                        )
                        _emit(
                            f"[{_i}/{total}] {_name}: applying step "
                            f"v{curr} → v{nxt} (target v{target})"
                        )

                    result = upgrade_one(
                        name, path, mode, copy_path,
                        progress_callback=_progress_cb,
                        cancel_check=lambda: dialog.cancel_requested,
                    )
                    results.append(result)
                    for msg in result.messages:
                        _emit(msg)
                    if not result.messages and not result.upgraded:
                        _emit(f"[{i}/{total}] {name}: already up to date.")
                    if result.failed:
                        outcome["failed"] = True
                    # A normal build keeps what it would convert, to ask below.
                    found = storage_conversion.after_upgrade(result, mode)
                    if found is not None:
                        offers.append(found)
                # A test build converts each copy once: those just upgraded, and any a busy database held back.
                for path in storage_conversion.pending_test_copies(test_copies):
                    if dialog.cancel_requested:
                        break
                    dialog.update_status(f"Converting the storages of {path.name}…")
                    storage_conversion.convert_test_copy(path, _emit)
            finally:
                if exec_mgr is not None and job_id is not None:
                    if outcome["failed"]:
                        exec_mgr.append_stdout(
                            job_id, "\nMigration finished with errors."
                        )
                    else:
                        exec_mgr.append_stdout(job_id, "\nMigration finished.")
                    exec_mgr.finish_job(job_id, not outcome["failed"])
                dialog.mark_finished()

        threading.Thread(target=_worker, daemon=True).start()
        self.wait_window(dialog)

        from flextool.gui.message_sources import failure_lines, post_upgrades

        controller = getattr(self, "_messages", None)
        post_upgrades(getattr(controller, "center", None), results, run_id)
        for found in offers:
            storage_conversion.offer(self, found)
        return failure_lines(results, cancelled=dialog.cancel_requested), copy_errors

    def _warn_newer_databases(self) -> None:
        """One warning box for the input databases newer than this FlexTool that were not warned about this session
        (the latest migration plan found them; they are left as they are)."""
        from flextool.engine.input._db_reader import newer_version_message
        from flextool.gui.dialogs import message_box

        newer = self.input_source_mgr.newer_to_warn()
        if not newer:
            return
        title = ("This database is newer than this FlexTool" if len(newer) == 1
                 else "These databases are newer than this FlexTool")
        message_box.tell(
            self, title,
            *(newer_version_message(db.version, subject=db.name) for db in newer),
            kind="warning",
        )

    def _refresh_input_sources(self, trigger: str = "other") -> None:
        """Re-scan input sources and repopulate the treeview; *trigger* (``"project_open"`` / ``"refresh"`` /
        ``"other"``) is what the message list's auto-show goes by (``MessageCenter.recompute``)."""
        if not self.input_source_mgr:
            return

        failures, copy_errors = self._run_db_migrations_with_ui()
        from flextool.gui.dialogs import message_box

        if failures:
            message_box.tell(
                self, "The database upgrade failed",
                "These problems stopped the upgrade:",
                message_box.name_list(failures),
                "A database whose upgrade failed was put back as it was where possible. The full log is in the "
                "Execution window.",
                kind="error", docs=_DOCS_MIGRATION,
            )
        if copy_errors:
            one = len(copy_errors) == 1
            message_box.tell(
                self,
                "This file was not copied into the project" if one else "These files were not copied into the project",
                message_box.name_list(copy_errors),
                "It stays outside the project and was not upgraded." if one
                else "They stay outside the project and were not upgraded.",
                kind="error", docs=_DOCS_MIGRATION,
            )
        self._warn_newer_databases()
        sources = self.input_source_mgr.refresh()

        # Clear input sources tree
        for item in self.input_sources_tree.get_children():
            self.input_sources_tree.delete(item)

        # Configure tags for problem rows
        self.input_sources_tree.tag_configure("error", background="#6b2020")
        self.input_sources_tree.tag_configure("empty", background="#5c4a00")
        # Retired "ghost" rows: input file gone, only results remain. Dimmed
        # foreground signals they are informational and not runnable.
        self.input_sources_tree.tag_configure("retired", foreground="#7a7a7a")
        # Brief flash used when an open is refused because the file is
        # already open elsewhere — overlays the row's normal tags.
        self.input_sources_tree.tag_configure("flash_open", background="#aa3333")

        # Populate input sources tree
        saved_checked = set(self.project_settings.checked_input_sources)
        has_saved_state = len(saved_checked) > 0
        for source in sources:
            if source.retired:
                # Ghost row: no checkbox, dimmed, distinct status glyph.
                self.input_sources_tree.insert(
                    "",
                    "end",
                    iid=f"{_GHOST_IID_PREFIX}{source.number}",
                    values=("", source.name, source.number, STATUS_RETIRED),
                    tags=("retired",),
                )
                continue

            if source.status == "ok":
                status_char = STATUS_FROZEN if source.frozen_label is not None else STATUS_OK
            elif source.status == "frozen_old":
                status_char = STATUS_FROZEN_OLD
            elif source.status == "editing":
                status_char = STATUS_EDITING
            elif source.status == "empty":
                status_char = STATUS_EMPTY
            else:
                status_char = STATUS_ERR

            # Restore checkbox: if we have saved state, only check those in saved list;
            # otherwise default to CHECK_ON (first load / no saved state)
            if has_saved_state:
                check_char = CHECK_ON if source.name in saved_checked else CHECK_OFF
            else:
                check_char = CHECK_ON

            if source.status == "error":
                tags = ("error",)
            elif source.status == "frozen_old":
                tags = ("retired",)
            elif source.status == "empty":
                tags = ("empty",)
            elif source.external_rel_path:
                tags = ("external",)
            else:
                tags = ()
            if source.external_rel_path:
                display_name = f"{source.name}  \u2192  {source.external_rel_path}"
                iid = f"ext:{source.name}"
            else:
                display_name = source.name
                iid = source.name
            self.input_sources_tree.insert(
                "",
                "end",
                iid=iid,
                values=(check_char, display_name, source.number, status_char),
                tags=tags,
            )

        # Apply current sort mode
        if self._input_sort_mode == "alpha":
            self._sort_tree_items(self.input_sources_tree, col_index=1, numeric=False)
        else:
            self._sort_tree_items(self.input_sources_tree, col_index=2, numeric=True)

        # Update Add button appearance based on whether there are sources
        self._update_add_button_style(len(sources) == 0)

        # Update available scenarios
        self._update_available_scenarios()

        # Update Edit / Convert / Delete button states
        self._update_input_button_states()

        self._messages_recompute(trigger, sources)

    def _messages_recompute(self, trigger: str = "other", sources: list | None = None) -> None:
        """Recompute the message list (indicator, open window, auto-show); nothing on a host without one."""
        controller = getattr(self, "_messages", None)
        if controller is None:
            return
        if sources is not None:
            controller.set_ranks(self.input_source_mgr, sources)
        controller.recompute(trigger)  # type: ignore[arg-type]

    def _update_add_button_style(self, no_sources: bool) -> None:
        """Highlight the Add button when there are no input sources.

        Uses sv_ttk's built-in Accent.TButton style which reliably renders
        as a visually prominent button (Green.TButton background is ignored
        by the Sun Valley theme engine).
        """
        if no_sources:
            self.add_source_btn.configure(style="Accent.TButton")
        else:
            self.add_source_btn.configure(style="TButton")

    def _update_add_to_execution_style(self) -> None:
        """Update the Add-to-execution button state + style.

        Two states, driven by checked rows in ``available_tree``:

        - 0 checked scenarios → button is disabled, plain style.
        - ≥1 checked scenarios → button is enabled, Accent style.

        The label is static ("Add checked scenarios to the execution
        list [F9]") in both states.
        """
        # Collect checked rows: each row is (source_number, scenario_name).
        checked_pairs: list[tuple[int, str]] = []
        for item in self.available_tree.get_children():
            values = self.available_tree.item(item, "values")
            if not values or values[0] != CHECK_ON:
                continue
            # available_tree columns: ("check", "source_num", "scenario_name")
            try:
                src_num = int(values[1])
            except (ValueError, IndexError):
                continue
            checked_pairs.append((src_num, values[2]))

        if not checked_pairs:
            self.add_to_execution_btn.configure(
                state="disabled",
                style="TButton",
                text="Add checked scenarios to\nthe execution list [F9]",
            )
            self.calibrate_btn.configure(state="disabled")
            return

        self.add_to_execution_btn.configure(
            state="normal",
            style="Accent.TButton",
            text="Add checked scenarios to\nthe execution list [F9]",
        )
        self.calibrate_btn.configure(state="normal")

    def _update_execution_menu_style(self) -> None:
        """Highlight 'Execution jobs' when there are jobs and the window is not open."""
        has_jobs = False
        if self.execution_mgr is not None:
            has_jobs = len(self.execution_mgr.get_jobs()) > 0
        window_open = (
            self.execution_window is not None
            and self.execution_window.winfo_exists()
        )
        if has_jobs and not window_open:
            self.execution_menu_btn.configure(style="Accent.TButton")
        else:
            self.execution_menu_btn.configure(style="TButton")

    def _update_output_frame_style(self) -> None:
        """No-op: the legacy tint of the Output actions LabelFrame is
        gone since the File outputs box uses ttk.LabelFrame and inherits
        the theme. Per-row ✓/✗ status icons make the "ready to act"
        affordance visible without an extra colour cue.
        """
        return

    def _refresh_and_autocheck_scenario(
        self, scenario_name: str, finish_timestamp: str = "",
    ) -> None:
        """Refresh executed scenarios and auto-check the newly completed one.

        A row that cannot be checked (its run record says the run did not succeed or wrote no parquet) is
        left unchecked.
        """
        self._refresh_executed_scenarios()
        # Find and check the newly completed scenario, updating timestamp
        for item in self.executed_tree.get_children():
            values = self.executed_tree.item(item, "values")
            if values and values[2] == scenario_name:
                if not self._executed_row_checkable(item):
                    break
                self.executed_tree.set(item, "check", CHECK_ON)
                if finish_timestamp:
                    self.executed_tree.set(item, "timestamp", finish_timestamp)
                break
        self._update_output_status()

    def _get_selected_source_names(self) -> list[str]:
        """Return the names of input sources whose checkboxes are checked."""
        selected: list[str] = []
        for item in self.input_sources_tree.get_children():
            values = self.input_sources_tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                selected.append(_source_name_from_iid(item))
        return selected

    def _update_available_scenarios(self) -> None:
        """Repopulate the available scenarios treeview based on selected input sources."""
        # Clear available scenarios tree
        for item in self.available_tree.get_children():
            self.available_tree.delete(item)

        if not self.input_source_mgr:
            self._update_add_to_execution_style()
            return

        selected_sources = self._get_selected_source_names()
        # If nothing is selected, show all scenarios
        if not selected_sources:
            scenarios = self.input_source_mgr.get_all_scenarios()
        else:
            scenarios = self.input_source_mgr.get_all_scenarios(selected_sources)

        # Apply persistent ordering via AvailableScenarioManager
        if self.avail_scenario_mgr:
            scenarios = self.avail_scenario_mgr.update_scenarios(scenarios)

        # Build a set of source numbers whose input source has editing status
        editing_source_numbers: set[int] = set()
        for item in self.input_sources_tree.get_children():
            values = self.input_sources_tree.item(item, "values")
            if values and values[3] == STATUS_EDITING:
                try:
                    editing_source_numbers.add(int(values[2]))
                except (ValueError, IndexError):
                    pass

        # Configure tag for editing-source scenarios (reddish background)
        self.available_tree.tag_configure("editing_source", background="#662222")

        saved_checked_avail = set(self.project_settings.checked_available_scenarios)
        for scenario in scenarios:
            key = f"{scenario.source_number}|{scenario.name}"
            check_char = CHECK_ON if key in saved_checked_avail else CHECK_OFF
            tags: tuple[str, ...] = ()
            if scenario.source_number in editing_source_numbers:
                tags = ("editing_source",)
            self.available_tree.insert(
                "",
                "end",
                values=(check_char, scenario.source_number, scenario.name),
                tags=tags,
            )

        # Apply current sort mode
        if self._available_sort_mode == "alpha":
            self._sort_tree_items(self.available_tree, col_index=2, numeric=False)
        else:
            self._sort_tree_items(self.available_tree, col_index=1, numeric=True)

        self._update_add_to_execution_style()

    def _update_available_scenario_tags(self) -> None:
        """Update editing-source tags on existing available scenario rows without full repopulation."""
        editing_source_numbers: set[int] = set()
        for item in self.input_sources_tree.get_children():
            values = self.input_sources_tree.item(item, "values")
            if values and values[3] == STATUS_EDITING:
                try:
                    editing_source_numbers.add(int(values[2]))
                except (ValueError, IndexError):
                    pass

        self.available_tree.tag_configure("editing_source", background="#662222")

        for item in self.available_tree.get_children():
            values = self.available_tree.item(item, "values")
            if not values:
                continue
            try:
                source_num = int(values[1])
            except (ValueError, IndexError):
                continue
            if source_num in editing_source_numbers:
                self.available_tree.item(item, tags=("editing_source",))
            else:
                self.available_tree.item(item, tags=())

    # ── Input source button state management ────────────────────────

    def _get_checked_sources(self) -> list[tuple[str, str]]:
        """Return (name, status_char) for each checked input source row."""
        checked: list[tuple[str, str]] = []
        for item in self.input_sources_tree.get_children():
            values = self.input_sources_tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                checked.append((_source_name_from_iid(item), values[3]))
        return checked

    def _get_selected_sources(self) -> list[tuple[str, str]]:
        """Return (name, status_char) for each highlighted (selected) input source row."""
        selected: list[tuple[str, str]] = []
        for item in self.input_sources_tree.selection():
            if _is_ghost_iid(item):
                continue  # ghost rows are informational, not actionable
            values = self.input_sources_tree.item(item, "values")
            if values:
                selected.append((_source_name_from_iid(item), values[3]))
        return selected

    def _update_input_button_states(self) -> None:
        """Enable or disable Edit, Convert, Delete based on Treeview selection (not checkboxes)."""
        selected = self._get_selected_sources()

        # ── Edit: exactly one selected, not in editing state ──
        if len(selected) == 1:
            _name, status = selected[0]
            if status == STATUS_EDITING:
                self.edit_source_btn.configure(state="disabled")
            else:
                self.edit_source_btn.configure(state="normal")
        else:
            self.edit_source_btn.configure(state="disabled")

        # ── Convert: exactly one selected, xlsx or sqlite, status OK, not external ──
        if len(selected) == 1:
            name, status = selected[0]
            is_convertible = name.lower().endswith((".xlsx", ".sqlite"))
            is_external = (
                self.input_source_mgr is not None
                and name in self.input_source_mgr.settings.external_refs
            )
            if is_convertible and status == STATUS_OK and not is_external:
                self.convert_source_btn.configure(state="normal")
            else:
                self.convert_source_btn.configure(state="disabled")
        else:
            self.convert_source_btn.configure(state="disabled")

        # ── Delete: at least one selected ──
        if selected:
            self.delete_source_btn.configure(state="normal")
        else:
            self.delete_source_btn.configure(state="disabled")

    # ── Edit button handler ─────────────────────────────────────────

    @safe_callback
    def _on_edit_source(self) -> None:
        """Open the selected (highlighted) input source for editing."""
        if not self.input_source_mgr or not self.current_project:
            return

        selected = self._get_selected_sources()
        if len(selected) != 1:
            return

        source_name, _status = selected[0]
        source = next(
            (s for s in self.input_source_mgr._sources if s.name == source_name),
            None,
        )
        if source is not None:
            filepath = self.input_source_mgr.resolve_path(source)
        else:
            project_path = get_projects_dir() / self.current_project
            filepath = project_path / "input_sources" / source_name

        if not filepath.exists():
            self._tell_file_missing(filepath)
            return

        ext = filepath.suffix.lower()
        if ext in (".xlsx", ".ods"):
            if self.input_source_mgr._check_lock(filepath):
                self._flash_input_source_open(source_name)
                return
            try:
                open_file_in_default_app(filepath)
                self.input_source_mgr.mark_as_editing(source_name)
            except OSError as exc:
                self._tell_open_failed(exc)
                return
        elif ext == ".sqlite":
            if self.db_editor_mgr.is_editor_running(source_name):
                self._flash_input_source_open(source_name)
                return
            db_url = sqlite_url_string(filepath)
            proc = self.db_editor_mgr.open_database(db_url, source_name)
            if proc is None:
                # Spine Toolbox not installed in this environment: point at
                # 'Update FlexTool' and
                # offer the system default .sqlite app as a fallback.
                # askyesnocancel: Yes=Update, No=default app, Cancel=nothing.
                choice = self._ask_install_toolbox(
                    "Install Spine Toolbox to edit databases",
                    "The Spine DB Editor, which edits .sqlite input sources",
                )
                if choice == "update":
                    self._on_update_flextool(preselect_toolbox=True)
                elif choice == "other":
                    try:
                        open_file_in_default_app(filepath)
                    except OSError as exc:
                        self._tell_open_failed(exc)
                return
            # The Spine DB editor was launched, but an incomplete Spine
            # Toolbox install can still crash it on startup. Check shortly after
            # launch and explain the failure instead of leaving the user with a
            # silent no-op (the crash otherwise only shows in the terminal).
            self.after(
                2000, self._check_db_editor_launch, proc, source_name
            )
        else:
            kind_of_file = f"'{ext}' files" if ext else "files without an extension"
            message_box.tell(
                self, "This file type cannot be edited here",
                f"FlexTool opens .sqlite, .xlsx and .ods input sources, not {kind_of_file}.",
            )
            return

        # Refresh to show editing status
        self._refresh_input_sources()

    def _tell_file_missing(self, path: Path) -> None:
        """#31: an input source file that is gone since the last refresh."""
        message_box.tell(
            self, "The file is missing",
            f"FlexTool cannot find {path}. It may have been moved or deleted; press Refresh to update the list.",
            kind="error",
        )

    def _tell_open_failed(self, exc: OSError) -> None:
        """#32: the system's default program did not open an input source (the error is logged)."""
        logger.warning("Could not open the file: %s", exc, exc_info=True)
        message_box.tell(
            self, "The file did not open", str(exc), "The full error is in the FlexTool log.", kind="error",
        )

    def _ask_install_toolbox(self, title: str, editor: str) -> str | None:
        """#33 / #61: the Spine DB Editor is missing; ``"update"``, ``"other"`` (another program) or ``None``.

        *editor* opens the first sentence ("The Spine DB Editor, which edits …").
        """
        from flextool.update_flextool import install_info
        return message_box.ask(
            self, title,
            f"{editor}, is part of Spine Toolbox, and Spine Toolbox is not installed in FlexTool's Python "
            "environment.",
            "Install it with the Install Spine Toolbox button in Update FlexTool…, or by hand with:",
            install_info.manual_toolbox_command(),
            buttons=_INSTALL_TOOLBOX, default="update", docs=_DOCS_TOOLBOX,
        )

    def _on_update_flextool(self, preselect_toolbox: bool = False) -> None:
        """Open the Update dialog and, if confirmed, run the update as a job."""
        from flextool.gui.dialogs.update_dialog import UpdateDialog
        from flextool.gui.execution_manager import JobType
        from flextool.update_flextool import install_info

        default_toolbox = preselect_toolbox or install_info.toolbox_installed()
        dlg = UpdateDialog(
            self,
            install_description=install_info.describe_install(),
            is_git=install_info.is_git_install(),
            default_toolbox=default_toolbox,
            toolbox_installed=install_info.toolbox_installed(),
            check_on_startup=self.global_settings.check_updates_on_startup,
            update_available=self._update_available,
            check_fn=install_info.update_available,
            post_to_main=self.post_to_main,
        )
        self.wait_window(dlg)

        # The dialog may have refreshed availability via its Check button.
        self._apply_update_indicator(dlg.update_available)

        # Persist the "check on startup" preference whether or not the user
        # proceeded with the update.
        if dlg.check_on_startup != self.global_settings.check_updates_on_startup:
            self.global_settings.check_updates_on_startup = dlg.check_on_startup
            save_global_settings(get_projects_dir(), self.global_settings)

        if not dlg.proceed:
            return

        if dlg.install_toolbox:
            steps, cwd = install_info.install_toolbox_steps()
            description = "Install Spine Toolbox"
            intro = "Installing Spine Toolbox…\n"
        else:
            steps, cwd = install_info.upgrade_steps(dlg.include_toolbox)
            description = "Update FlexTool"
            intro = (
                "Updating FlexTool"
                + (" with Spine Toolbox" if dlg.include_toolbox else "")
                + "…\n"
            )
        self._run_cli_job(
            steps,
            job_type=JobType.UPDATE,
            description=description,
            action_key="update_flextool",
            cwd=cwd,
            intro=intro,
            on_finish=self._update_finished,
        )

    def _update_finished(self, success: bool, output: str = "") -> None:
        """Report update result; prompt for restart only if code actually changed."""
        if not success:
            message_box.tell(
                self, "The update did not finish",
                "The Execution window shows the full output. 'Copy log text' copies it if you want to report "
                "the problem.",
                kind="error", docs=_DOCS_UPDATING,
            )
            return

        # Decide whether anything actually changed, so we don't tell the user to
        # restart after a no-op update.
        from flextool.update_flextool import install_info

        low = output.lower()
        if install_info.is_git_install():
            changed = "already up to date" not in low  # git pulled new commits
        else:
            changed = "successfully installed" in low  # pip upgraded the wheel

        if not changed:
            self._apply_update_indicator(False)
            message_box.tell(
                self, "FlexTool is up to date", "You have the latest version, so nothing was changed.",
            )
            return

        # Something was updated: clear the highlight and ask for a restart.
        self._apply_update_indicator(False)
        message_box.tell(
            self, "Restart FlexTool to finish the update",
            "The new version is installed. Close FlexTool and start it again: until then this window runs the "
            "old version.",
        )

    def _check_db_editor_launch(self, proc, source_name: str) -> None:
        """Surface a Spine DB Editor that crashed right after launch.

        Scheduled shortly after :meth:`_on_edit_source` launches the editor.
        If the process is still alive it opened fine and nothing happens; if
        it has already exited with an error, explain why and how to fix it.
        """
        if proc.poll() is None:
            return  # still running — launched successfully
        if proc.returncode == 0:
            return  # exited cleanly (e.g. user closed it already)

        details = self.db_editor_mgr.read_launch_output(proc).strip()

        # Put the full traceback in the Execution window, where there is room
        # to read it and a Copy button to share it.
        self._ensure_execution_mgr()
        if self.execution_mgr is not None:
            from flextool.gui.execution_manager import JobType

            job = self.execution_mgr.add_auxiliary_job(
                JobType.DB_EDITOR,
                f"Spine DB Editor: {source_name}",
                f"db_editor:{source_name}",
            )
            self.execution_mgr.append_stdout(
                job.job_id,
                f"The Spine DB Editor exited immediately (code "
                f"{proc.returncode}) when opening '{source_name}'.\n",
            )
            for line in (details or "(no output captured)").splitlines():
                self.execution_mgr.append_stdout(job.job_id, line)
            self.execution_mgr.finish_job(job.job_id, False)
            self._open_or_raise_execution_window()
            if self.execution_window is not None:
                self.execution_window.select_job(job.job_id)

        from flextool.update_flextool import install_info
        if message_box.ask(
            self, "Repair Spine Toolbox to open the database",
            f"The Spine DB Editor did not start, so '{source_name}' did not open. Spine Toolbox is probably "
            "missing or only partly installed; the Execution window shows the error.",
            "Install it again with Update FlexTool…, or by hand with:",
            install_info.manual_toolbox_command(),
            buttons=(("Open Update FlexTool", "update"), ("Cancel", None)), docs=_DOCS_TOOLBOX,
        ) == "update":
            self._on_update_flextool(preselect_toolbox=True)

    def _flash_input_source_open(self, source_name: str) -> None:
        """Briefly flash a source row red to signal "already open elsewhere"."""
        candidates = (source_name, f"ext:{source_name}")
        iid = next(
            (c for c in candidates if self.input_sources_tree.exists(c)),
            None,
        )
        if iid is None:
            return
        original = tuple(self.input_sources_tree.item(iid, "tags") or ())
        self.input_sources_tree.item(iid, tags=("flash_open",) + original)
        try:
            self.bell()
        except tk.TclError:
            pass

        def _revert() -> None:
            if self.input_sources_tree.exists(iid):
                self.input_sources_tree.item(iid, tags=original)

        self.after(700, _revert)

    # ── Convert button handler ──────────────────────────────────────

    @safe_callback
    def _on_convert_source(self) -> None:
        """Convert the selected input source between xlsx and sqlite formats."""
        if not self.input_source_mgr or not self.current_project:
            return

        selected = self._get_selected_sources()
        if len(selected) != 1:
            return

        source_name, _status = selected[0]
        ext = Path(source_name).suffix.lower()

        if ext == ".xlsx":
            self._convert_xlsx_to_sqlite(source_name)
        elif ext == ".sqlite":
            self._convert_sqlite_to_xlsx(source_name)

    # ── Conversion: xlsx → sqlite ────────────────────────────────

    def _convert_xlsx_to_sqlite(
        self, source_name: str, confirm: bool = True,
        copied_to_input_sources: bool = False,
    ) -> None:
        """Convert an xlsx input source to sqlite format via subprocess.

        Args:
            source_name: Name of the xlsx file in ``input_sources/``.
            confirm: If True (default), ask the user to confirm before
                converting.  Set to False when the caller has already
                obtained confirmation (e.g. from the add-dialog).
            copied_to_input_sources: True when the file was just copied into
                ``input_sources/`` (the add-dialog copy option), so the log
                opens by stating that.
        """
        project_path = get_projects_dir() / self.current_project
        input_dir = project_path / "input_sources"
        xlsx_path = input_dir / source_name

        if not xlsx_path.exists():
            self._tell_file_missing(xlsx_path)
            return

        stem = Path(source_name).stem
        target_sqlite = input_dir / f"{stem}.sqlite"

        # Ask first: the conflict answer below replaces or renames a file, which a Cancel here must not do.
        if confirm and message_box.ask(
            self, "Convert to a database?",
            f"'{source_name}' becomes a database input source. The Excel file is moved to the 'converted' "
            "folder, so nothing is lost.",
            buttons=(("Convert", "convert"), ("Cancel", None)), docs=_DOCS_EXCEL,
        ) != "convert":
            return

        # Check if target already exists in input_sources/
        if not self._resolve_file_conflict(target_sqlite):
            return

        # Convert into a working file that lives OUTSIDE input_sources/ (the
        # only directory the input-source scan reads), then publish it to the
        # real name with an atomic rename once it is fully imported and
        # migrated.  Until then a refresh can never see — and therefore never
        # open — a half-written database underneath the migration.  Same
        # filesystem (both under the project) keeps the rename atomic.
        work_dir = project_path / "intermediate"
        work_dir.mkdir(parents=True, exist_ok=True)
        work_sqlite = work_dir / f"{stem}.convert.sqlite"
        work_sqlite.unlink(missing_ok=True)  # clear any leftover from a crash
        target_db_url = sqlite_url_string(work_sqlite)

        # Detect Excel format / version and initialize DB with the right template
        from flextool.process_inputs import (
            detect_excel_format, ExcelFormat, CURRENT_FLEXTOOL_DB_VERSION,
            MIN_SUPPORTED_SPECIFICATION_VERSION,
            read_specification_changelog_version,
            unsupported_specification_message,
        )
        from flextool.update_flextool.initialize_database import initialize_database
        from flextool.update_flextool.db_migration import migrate_database
        info = detect_excel_format(xlsx_path)

        # Reject specification Excels whose template layout predates the
        # importer before doing any work (clean message instead of a buried
        # subprocess failure).
        changelog_version: int | None = None
        if info.format == ExcelFormat.SPECIFICATION:
            changelog_version = read_specification_changelog_version(xlsx_path)
            if (
                changelog_version is not None
                and changelog_version < MIN_SUPPORTED_SPECIFICATION_VERSION
            ):
                message_box.tell(
                    self, "This Excel layout is too old to import",
                    unsupported_specification_message(changelog_version),
                    kind="error", docs=_DOCS_EXCEL,
                )
                return

        Path.cwd()  # subprocess cwd — user workspace, formerly the repo root
        needs_migration = False

        if info.format == ExcelFormat.SELF_DESCRIBING and (
            info.version is None or info.version >= CURRENT_FLEXTOOL_DB_VERSION
        ):
            # Current version — import directly against the current schema
            template = package_data_path("schemas/spinedb_schema.json")
        elif info.format == ExcelFormat.OLD_V2:
            # The old FlexTool 2.x importer targets a FROZEN schema version
            # (v56): it writes v56-era parameters that do not exist in the v25
            # base, so initialising from v25 would silently drop them (and
            # mis-derive every node as 'commodity').  Init from the frozen
            # import template; cmd_read_old_flextool migrates the result to the
            # current schema after writing.
            from flextool.process_inputs.write_old_flextool_to_db import (
                OLD_FLEXTOOL_IMPORT_SCHEMA,
            )
            template = package_data_path(OLD_FLEXTOOL_IMPORT_SCHEMA)
        else:
            # Older Excel (SPECIFICATION or older SELF_DESCRIBING):
            # init from v25 base, migrate to the Excel's version, import, then
            # migrate the rest of the way to current after import.
            template = package_data_path("schemas/pre_v26/flextool_template_v25.json")
            needs_migration = True

        if not template.exists():
            message_box.tell(
                self, "FlexTool's template file is missing",
                f"FlexTool could not find {template}. The installation may be incomplete: update or reinstall "
                "FlexTool.",
                kind="error", docs=_DOCS_TROUBLESHOOTING,
            )
            return

        # Narrate the plan so the log explains what is happening.
        plan_lines: list[str] = []
        if copied_to_input_sources:
            plan_lines.append(
                f"'{source_name}' copied to the input_sources folder."
            )
        if info.format == ExcelFormat.SPECIFICATION:
            detected = f"v{changelog_version}" if changelog_version is not None else "an older version"
            plan_lines += [
                f"Detected FlexTool specification (3.x) input, layout {detected}.",
                "Step 1: import to SQLite using the legacy (pre-v25) importer.",
                f"Step 2: migrate the database to the current version "
                f"({CURRENT_FLEXTOOL_DB_VERSION}).",
            ]
        elif info.format == ExcelFormat.OLD_V2:
            plan_lines += [
                "Detected FlexTool 2.x (.xlsm) input.",
                "Step 1: import to SQLite using the FlexTool 2.x importer.",
                f"Step 2: migrate the database to the current version "
                f"({CURRENT_FLEXTOOL_DB_VERSION}).",
            ]
        elif needs_migration:
            ver = f"v{info.version}" if info.version is not None else "an older version"
            plan_lines += [
                f"Detected self-describing input ({ver}).",
                "Step 1: import to SQLite.",
                f"Step 2: migrate the database to the current version "
                f"({CURRENT_FLEXTOOL_DB_VERSION}).",
            ]
        else:
            plan_lines += ["Detected current-version input; importing to SQLite."]
        intro = "\n".join(plan_lines)

        initialize_database(str(template), str(work_sqlite))

        if needs_migration and info.version is not None and info.version > 25:
            # Bring the empty schema up to the Excel's version so parameter
            # names match during import.  The final migration to current
            # happens after import via _run_conversion_subprocess.
            migrate_database(str(work_sqlite), up_to=info.version)

        # Build the appropriate subprocess command
        if info.format == ExcelFormat.SELF_DESCRIBING:
            cmd = [
                sys.executable, SAFE_PATH_FLAG, "-m",
                "flextool.cli.cmd_read_self_describing_tabular_input",
                str(xlsx_path),
                target_db_url,
                "--keep-entities",
            ]
        elif info.format == ExcelFormat.SPECIFICATION:
            cmd = [
                sys.executable, SAFE_PATH_FLAG, "-m",
                "flextool.cli.cmd_read_tabular_input",
                target_db_url,
                "--tabular-file-path",
                str(xlsx_path),
                "--migration-follows",
            ]
        elif info.format == ExcelFormat.OLD_V2:
            # The sensitivities must be written before the migration, inside
            # the same import, so the optional master workbook is asked now.
            from flextool.gui.dialogs.add_dialog import ask_old_flextool_master
            master_path = ask_old_flextool_master(
                self, xlsx_path.parent, self.winfo_width(),
                self.winfo_screenheight(),
            )
            if master_path is False:
                work_sqlite.unlink(missing_ok=True)
                return
            cmd = [
                sys.executable, SAFE_PATH_FLAG, "-m",
                "flextool.cli.cmd_read_old_flextool",
                str(xlsx_path),
                target_db_url,
            ]
            if master_path is not None:
                cmd += ["--master", str(master_path)]
        else:
            message_box.tell(
                self, "FlexTool does not recognise this Excel file",
                f"FlexTool cannot tell which kind of FlexTool Excel '{source_name}' is. It reads its own Excel "
                "files, FlexTool 3.x specification Excels and FlexTool 2.x .xlsm files.",
                kind="error", docs=_DOCS_EXCEL,
            )
            return

        # Build version note for the log window.  For specification Excels the
        # meaningful version is the changelog (layout) version, not info.version
        # (which is the fixed v25 schema they import against).
        version_note: str | None = None
        layout_version = (
            changelog_version if info.format == ExcelFormat.SPECIFICATION
            else info.version
        )
        if layout_version is not None and layout_version < CURRENT_FLEXTOOL_DB_VERSION:
            version_note = (
                f"Note: the source Excel '{source_name}' uses the older v{layout_version} "
                f"input layout; it has been moved to the 'converted' folder. The "
                f"imported database has been migrated to the current FlexTool version "
                f"(v{CURRENT_FLEXTOOL_DB_VERSION}). To get an Excel in the current "
                f"format, export this database back to xlsx."
            )

        self._run_conversion_subprocess(
            cmd, source_name, xlsx_path, work_sqlite,
            f"Convert: {source_name} \u2192 sqlite",
            migrate_db_path=str(work_sqlite) if needs_migration else None,
            version_note=version_note,
            publish_path=target_sqlite,
            intro=intro,
        )

    # ── Update xlsx version via round-trip ───────���──────────────

    def _update_xlsx_version(self, source_name: str) -> None:
        """Migrate an older xlsx to the current version in-place.

        Round-trips through a temporary SQLite database:
        old xlsx → temp sqlite (import + migrate) → updated xlsx.
        """
        from flextool.gui.execution_manager import JobType
        from flextool.process_inputs import (
            detect_excel_format, ExcelFormat, CURRENT_FLEXTOOL_DB_VERSION,
        )
        from flextool.update_flextool.initialize_database import initialize_database
        from flextool.update_flextool.db_migration import migrate_database

        project_path = get_projects_dir() / self.current_project
        input_dir = project_path / "input_sources"
        xlsx_path = input_dir / source_name

        if not xlsx_path.exists():
            self._tell_file_missing(xlsx_path)
            return

        info = detect_excel_format(xlsx_path)
        flextool_root = Path.cwd()  # subprocess cwd — user workspace, formerly the repo root

        # Create a temporary directory for the intermediate sqlite
        import tempfile
        tmp_dir = Path(tempfile.mkdtemp(prefix="flextool_update_"))
        tmp_sqlite = tmp_dir / "temp_import.sqlite"
        tmp_db_url = sqlite_url_string(tmp_sqlite)

        # Choose template and build import command (same logic as _convert)
        if info.format == ExcelFormat.SELF_DESCRIBING and (
            info.version is None or info.version >= CURRENT_FLEXTOOL_DB_VERSION
        ):
            # Already current — nothing to do
            try:
                tmp_dir.rmdir()
            except OSError:
                pass
            return
        elif info.format == ExcelFormat.SELF_DESCRIBING:
            template = package_data_path("schemas/pre_v26/flextool_template_v25.json")
            import_cmd = [
                sys.executable, SAFE_PATH_FLAG, "-m",
                "flextool.cli.cmd_read_self_describing_tabular_input",
                str(xlsx_path), tmp_db_url, "--keep-entities",
            ]
        else:
            # SPECIFICATION format
            template = package_data_path("schemas/pre_v26/flextool_template_v25.json")
            import_cmd = [
                sys.executable, SAFE_PATH_FLAG, "-m",
                "flextool.cli.cmd_read_tabular_input",
                tmp_db_url, "--tabular-file-path", str(xlsx_path),
                "--migration-follows",
            ]

        export_cmd = [
            sys.executable, SAFE_PATH_FLAG, "-m",
            "flextool.cli.cmd_export_to_tabular",
            tmp_db_url,
            str(xlsx_path),
            "--units-row",  # the GUI's workbooks show units; descriptions are in the notes
        ]

        # Initialize the temp database
        initialize_database(str(template), str(tmp_sqlite))

        # Pre-migrate to Excel's version for self-describing
        if (
            info.format == ExcelFormat.SELF_DESCRIBING
            and info.version is not None
            and 25 < info.version < CURRENT_FLEXTOOL_DB_VERSION
        ):
            migrate_database(str(tmp_sqlite), up_to=info.version)

        # Set up execution job
        self._ensure_execution_mgr()
        if self.execution_mgr is None:
            return

        job = self.execution_mgr.add_auxiliary_job(
            JobType.CONVERSION,
            f"Update: {source_name} \u2192 version {CURRENT_FLEXTOOL_DB_VERSION}",
            f"format_convert:{source_name}",
        )
        mgr = self.execution_mgr
        mgr.append_stdout(job.job_id, f"Updating {source_name} to version {CURRENT_FLEXTOOL_DB_VERSION}\n")
        mgr.append_stdout(job.job_id, "Step 1: Import into temporary database")
        mgr.append_stdout(job.job_id, " ".join(import_cmd))
        mgr.append_stdout(job.job_id, "")

        self._open_or_raise_execution_window()
        if self.execution_window is not None:
            self.execution_window.select_job(job.job_id)

        def _worker() -> None:
            import shutil as _shutil
            success = False
            try:
                env = child_env(PYTHONUNBUFFERED="1")

                # Step 1: import old Excel into temp sqlite
                proc = subprocess.Popen(
                    import_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1, cwd=str(flextool_root), env=env,
                )
                with mgr._lock:
                    job.process = proc
                for line in proc.stdout:  # type: ignore[union-attr]
                    mgr.append_stdout(job.job_id, line.rstrip("\n"))
                proc.wait()

                if proc.returncode != 0:
                    mgr.append_stdout(job.job_id, f"\nImport failed (exit code {proc.returncode}).")
                    return

                # Step 2: migrate temp sqlite to current version
                mgr.append_stdout(job.job_id, "\nStep 2: Migrating database to current version...")
                try:
                    from flextool.update_flextool.db_migration import migrate_database as _migrate
                    _migrate(str(tmp_sqlite), keep_copy=False)
                    mgr.append_stdout(job.job_id, "Database migration completed.")
                except Exception as mig_exc:
                    mgr.append_stdout(job.job_id, f"Database migration failed: {mig_exc}")
                    return

                # The workbook is rewritten in place: a migration that crosses the version keeping a copy keeps
                # the workbook as it was (FlexTool 4.7 can still read it).
                from flextool.update_flextool.migration_backup import (
                    KEPT_COPY_VERSION,
                    keeps_copy,
                    kept_workbook_path,
                )
                if (info.version is not None and keeps_copy(xlsx_path)
                        and info.version < KEPT_COPY_VERSION <= CURRENT_FLEXTOOL_DB_VERSION):
                    kept = kept_workbook_path(xlsx_path, info.version)
                    _shutil.copy2(xlsx_path, kept)
                    mgr.append_stdout(job.job_id, f"\nThe workbook before the update is kept as {kept.name}.")

                # Step 3: export back to Excel
                mgr.append_stdout(job.job_id, "\nStep 3: Exporting updated database to Excel...")
                mgr.append_stdout(job.job_id, " ".join(export_cmd))
                proc2 = subprocess.Popen(
                    export_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1, cwd=str(flextool_root), env=env,
                )
                with mgr._lock:
                    job.process = proc2
                for line in proc2.stdout:  # type: ignore[union-attr]
                    mgr.append_stdout(job.job_id, line.rstrip("\n"))
                proc2.wait()

                if proc2.returncode != 0:
                    mgr.append_stdout(job.job_id, f"\nExport failed (exit code {proc2.returncode}).")
                    return

                success = True
                mgr.append_stdout(
                    job.job_id,
                    f"\nSuccessfully updated {source_name} to version {CURRENT_FLEXTOOL_DB_VERSION}.",
                )
            except Exception as exc:
                logger.error("Version update failed: %s", exc, exc_info=True)
                mgr.append_stdout(job.job_id, f"\nError: {exc}")
            finally:
                # Clean up temp directory
                try:
                    _shutil.rmtree(tmp_dir, ignore_errors=True)
                except Exception:
                    pass

            mgr.finish_job(job.job_id, success)
            self.post_to_main(self._refresh_input_sources)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

    # ── Conversion: sqlite → xlsx ────────────────────────────────

    def _convert_sqlite_to_xlsx(self, source_name: str) -> None:
        """Convert a sqlite input source to xlsx format via subprocess."""
        project_path = get_projects_dir() / self.current_project
        input_dir = project_path / "input_sources"
        sqlite_path = input_dir / source_name

        if not sqlite_path.exists():
            self._tell_file_missing(sqlite_path)
            return

        stem = Path(source_name).stem
        target_xlsx = input_dir / f"{stem}.xlsx"

        # Ask first: the conflict answer below replaces or renames a file, which a Cancel here must not do.
        if message_box.ask(
            self, "Convert to Excel?",
            f"'{source_name}' becomes an Excel input source. The database is moved to the 'converted' folder, "
            "so nothing is lost.",
            buttons=(("Convert", "convert"), ("Cancel", None)), docs=_DOCS_EXCEL,
        ) != "convert":
            return

        if not self._resolve_file_conflict(target_xlsx):
            return

        db_url = sqlite_url_string(sqlite_path)
        cmd = [
            sys.executable, SAFE_PATH_FLAG, "-m",
            "flextool.cli.cmd_export_to_tabular",
            db_url,
            str(target_xlsx),
            "--units-row",  # the GUI's workbooks show units; descriptions are in the notes
        ]

        self._run_conversion_subprocess(
            cmd, source_name, sqlite_path, target_xlsx,
            f"Convert: {source_name} \u2192 xlsx",
        )

    # ── Conversion subprocess runner ─────────────────────────────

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

    def _run_conversion_subprocess(
        self,
        cmd: list[str],
        source_name: str,
        source_path: Path,
        target_path: Path,
        description: str,
        migrate_db_path: str | None = None,
        version_note: str | None = None,
        publish_path: Path | None = None,
        intro: str | None = None,
    ) -> None:
        """Run a conversion command as an auxiliary job in the execution window.

        After the subprocess completes, optionally runs database migration,
        then moves the source to converted/ and refreshes the input sources.
        """
        from flextool.gui.execution_manager import JobType

        self._ensure_execution_mgr()
        if self.execution_mgr is None:
            return

        job = self.execution_mgr.add_auxiliary_job(
            JobType.CONVERSION,
            description,
            f"format_convert:{source_name}",
        )

        flextool_root = get_projects_dir().parent
        cmd_str = " ".join(cmd)
        self.execution_mgr.append_stdout(job.job_id, f"Converting {description}\n")
        if intro:
            self.execution_mgr.append_stdout(job.job_id, intro)
            self.execution_mgr.append_stdout(job.job_id, "")
        self.execution_mgr.append_stdout(job.job_id, cmd_str)
        self.execution_mgr.append_stdout(job.job_id, "")

        self._open_or_raise_execution_window()
        if self.execution_window is not None:
            self.execution_window.select_job(job.job_id)

        mgr = self.execution_mgr  # capture for thread
        from flextool.update_flextool import (
            FLEXTOOL_DB_VERSION as CURRENT_FLEXTOOL_DB_VERSION,
        )

        def _worker() -> None:
            success = False
            try:
                env = child_env(PYTHONUNBUFFERED="1")
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1, cwd=str(flextool_root), env=env,
                )
                with mgr._lock:
                    job.process = proc

                for line in proc.stdout:  # type: ignore[union-attr]
                    mgr.append_stdout(job.job_id, line.rstrip("\n"))

                proc.wait()
                success = proc.returncode == 0
                failed_stage = None if success else "import"

                if success and migrate_db_path:
                    mgr.append_stdout(
                        job.job_id,
                        "\n=== Step 1 complete: data imported into the SQLite "
                        "database. ===\n"
                        "=== Step 2: migrating the database schema to the "
                        "current version. ===",
                    )

                    def _mig_progress(curr: int, target: int, nxt: int) -> None:
                        mgr.append_stdout(
                            job.job_id,
                            f"  schema migration: v{curr} → v{nxt} (target v{target})",
                        )

                    try:
                        from flextool.update_flextool.db_migration import migrate_database
                        migrate_database(migrate_db_path, progress_callback=_mig_progress, keep_copy=False)
                        mgr.append_stdout(
                            job.job_id,
                            f"Schema migration complete "
                            f"(database is now at v{CURRENT_FLEXTOOL_DB_VERSION}).",
                        )
                    except Exception as exc:
                        success = False
                        failed_stage = "migration"
                        mgr.append_stdout(job.job_id, f"Schema migration failed: {exc}")

                # Publish atomically: the fully-imported, fully-migrated
                # working file takes its real name only now.  Readers (the
                # input-source scan) therefore never observed a partial DB.
                final_path = target_path
                if success and publish_path is not None:
                    try:
                        os.replace(target_path, publish_path)
                        final_path = publish_path
                    except OSError as exc:
                        success = False
                        failed_stage = "publish"
                        mgr.append_stdout(
                            job.job_id,
                            f"Could not publish the converted database: {exc}",
                        )

                if success:
                    published_name = (
                        publish_path.name if publish_path is not None
                        else final_path.name
                    )
                    mgr.append_stdout(
                        job.job_id,
                        f"\nDone — '{source_name}' imported and migrated. "
                        f"Input source '{published_name}' is ready.",
                    )
                    if version_note:
                        mgr.append_stdout(job.job_id, f"\n{version_note}")
                elif failed_stage in ("migration", "publish"):
                    mgr.append_stdout(
                        job.job_id,
                        "\nConversion failed after import. If the database might "
                        "be open elsewhere (a Spine DB editor or another FlexTool "
                        "window), close it and convert again.",
                    )
                else:
                    mgr.append_stdout(
                        job.job_id,
                        f"\nConversion failed during import (exit code {proc.returncode}).",
                    )
            except Exception as exc:
                logger.error("Conversion subprocess failed: %s", exc, exc_info=True)
                mgr.append_stdout(job.job_id, f"\nError: {exc}")
                final_path = target_path

            mgr.finish_job(job.job_id, success)
            self.post_to_main(self._conversion_finished,
                              success, source_name, source_path, final_path)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

    def _run_cli_job(
        self,
        steps: list[list[str]],
        *,
        job_type,
        description: str,
        action_key: str,
        cwd: Path | None = None,
        intro: str | None = None,
        on_finish=None,
    ) -> None:
        """Run one or more subprocess steps as a single auxiliary Execution job.

        Steps run in order, with combined stdout/stderr streamed to the job
        log; the first non-zero exit aborts the rest. When the job ends,
        *on_finish* (if given) is invoked on the Tk main thread with the
        overall success flag. Generic counterpart to
        :meth:`_run_conversion_subprocess` for commands with no file-move
        bookkeeping (e.g. self-update, toolbox install).
        """
        self._ensure_execution_mgr()
        if self.execution_mgr is None:
            return

        job = self.execution_mgr.add_auxiliary_job(job_type, description, action_key)
        mgr = self.execution_mgr
        if intro:
            mgr.append_stdout(job.job_id, intro)

        self._open_or_raise_execution_window()
        if self.execution_window is not None:
            self.execution_window.select_job(job.job_id)

        cwd_str = str(cwd) if cwd is not None else None

        def _worker() -> None:
            success = True
            collected: list[str] = []
            try:
                # pip / git steps: the pip steps carry -P themselves; no PYTHONSAFEPATH here (removed if this
                # process has it), because pip runs the setup scripts of packages it builds, and those may need
                # their own folder on sys.path.
                env = pip_env(PYTHONUNBUFFERED="1")
                for step in steps:
                    mgr.append_stdout(job.job_id, "$ " + " ".join(step))
                    proc = subprocess.Popen(
                        step, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, bufsize=1, cwd=cwd_str, env=env,
                    )
                    with mgr._lock:
                        job.process = proc
                    for line in proc.stdout:  # type: ignore[union-attr]
                        text = line.rstrip("\n")
                        collected.append(text)
                        mgr.append_stdout(job.job_id, text)
                    proc.wait()
                    if proc.returncode != 0:
                        success = False
                        mgr.append_stdout(
                            job.job_id,
                            f"\nStep failed (exit code {proc.returncode}); stopping.",
                        )
                        break
            except Exception as exc:
                logger.error("CLI job '%s' failed: %s", action_key, exc, exc_info=True)
                mgr.append_stdout(job.job_id, f"\nError: {exc}")
                success = False

            mgr.finish_job(job.job_id, success)
            if on_finish is not None:
                self.post_to_main(on_finish, success, "\n".join(collected))

        threading.Thread(target=_worker, daemon=True).start()

    def _conversion_finished(
        self,
        success: bool,
        source_name: str,
        source_path: Path,
        target_path: Path,
    ) -> None:
        """Handle post-conversion tasks on the main thread."""
        if not success:
            if target_path.exists():
                try:
                    target_path.unlink()
                except OSError:
                    pass
            return

        project_path = get_projects_dir() / self.current_project
        converted_dir = project_path / "converted"
        moved = self._move_to_converted(source_path, converted_dir)

        if moved and source_name in self.project_settings.input_source_numbers:
            del self.project_settings.input_source_numbers[source_name]
            save_project_settings(project_path, self.project_settings)

        self._refresh_input_sources()

    # ── xlsx pre-conversion pipeline (before execution) ──────────

    def _start_xlsx_preconversion(self, scenarios: list[ScenarioInfo]) -> None:
        """Convert unique xlsx sources to intermediate sqlite, then dispatch jobs.

        Each source gets its own auxiliary job entry in the execution window.
        """
        project_path = get_projects_dir() / self.current_project
        intermediate_dir = project_path / "intermediate"
        intermediate_dir.mkdir(parents=True, exist_ok=True)

        # Always reconvert — the user may have edited the xlsx since last run.
        seen: set[str] = set()
        queue: list[tuple[str, Path]] = []
        for s in scenarios:
            if s.source_name not in seen:
                seen.add(s.source_name)
                self.execution_mgr._converted_xlsx.discard(s.source_name)
                xlsx_path = self.execution_mgr._resolve_source_path(s.source_name)
                queue.append((s.source_name, xlsx_path))

        self._xlsx_pending_scenarios = list(scenarios)

        if not queue:
            self._xlsx_preconversion_done(success=True)
            return

        self._xlsx_conversion_queue = queue
        self._xlsx_converting_sources = {name for name, _ in queue}
        self._update_available_scenario_tags()

        # Show progress in the execution window
        self._open_or_raise_execution_window()
        self._xlsx_convert_next()

    def _xlsx_convert_next(self) -> None:
        """Convert the next xlsx source in the queue."""
        from flextool.gui.execution_manager import JobType

        if not self._xlsx_conversion_queue:
            self._xlsx_preconversion_done(success=True)
            return

        source_name, xlsx_path = self._xlsx_conversion_queue.pop(0)
        project_path = get_projects_dir() / self.current_project
        stem = Path(source_name).stem
        db_path = project_path / "intermediate" / f"{stem}.sqlite"
        target_db_url = sqlite_url_string(db_path)

        if db_path.exists():
            _unlink_sqlite(db_path)

        # Detect format and build command
        from flextool.process_inputs import (
            detect_excel_format, ExcelFormat, CURRENT_FLEXTOOL_DB_VERSION,
        )
        from flextool.update_flextool.initialize_database import initialize_database
        from flextool.update_flextool.db_migration import migrate_database
        info = detect_excel_format(xlsx_path)
        flextool_root = Path.cwd()  # subprocess cwd — user workspace, formerly the repo root
        migrate_db_path: str | None = None

        if info.format == ExcelFormat.SELF_DESCRIBING and (
            info.version is None or info.version >= CURRENT_FLEXTOOL_DB_VERSION
        ):
            # Current version — import directly against the current schema
            template = package_data_path("schemas/spinedb_schema.json")
            cmd = [
                sys.executable, SAFE_PATH_FLAG, "-m",
                "flextool.cli.cmd_read_self_describing_tabular_input",
                str(xlsx_path), target_db_url, "--keep-entities",
            ]
        elif info.format == ExcelFormat.SELF_DESCRIBING:
            # Older self-describing: init from v25 base, pre-migrate to
            # the Excel's version, import, then migrate to current.
            template = package_data_path("schemas/pre_v26/flextool_template_v25.json")
            cmd = [
                sys.executable, SAFE_PATH_FLAG, "-m",
                "flextool.cli.cmd_read_self_describing_tabular_input",
                str(xlsx_path), target_db_url, "--keep-entities",
            ]
            migrate_db_path = str(db_path)
        else:
            template = package_data_path("schemas/pre_v26/flextool_template_v25.json")
            cmd = [
                sys.executable, SAFE_PATH_FLAG, "-m",
                "flextool.cli.cmd_read_tabular_input",
                target_db_url, "--tabular-file-path", str(xlsx_path),
                "--migration-follows",
            ]
            migrate_db_path = str(db_path)

        # Initialize database from template
        initialize_database(str(template), str(db_path))

        # For older self-describing Excel, bring the empty schema up to the
        # Excel's version so parameter names match during import.
        if (
            info.format == ExcelFormat.SELF_DESCRIBING
            and info.version is not None
            and 25 < info.version < CURRENT_FLEXTOOL_DB_VERSION
        ):
            migrate_database(str(db_path), up_to=info.version)

        # Create auxiliary job in the execution window
        job = self.execution_mgr.add_auxiliary_job(
            JobType.CONVERSION,
            f"Convert: {source_name}",
            f"conversion:{source_name}",
            insert_before_source=source_name,
        )

        self.execution_mgr.append_stdout(job.job_id, f"Converting {source_name} ...")
        self.execution_mgr.append_stdout(job.job_id, " ".join(cmd))
        self.execution_mgr.append_stdout(job.job_id, "")

        self._open_or_raise_execution_window()
        if self.execution_window is not None:
            self.execution_window.select_job(job.job_id)

        def _worker() -> None:
            success = False
            try:
                env = child_env(PYTHONUNBUFFERED="1")
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1, cwd=str(flextool_root), env=env,
                )
                with self.execution_mgr._lock:
                    job.process = proc

                for line in proc.stdout:  # type: ignore[union-attr]
                    self.execution_mgr.append_stdout(job.job_id, line.rstrip("\n"))

                proc.wait()
                success = proc.returncode == 0

                if success and migrate_db_path:
                    self.execution_mgr.append_stdout(job.job_id, "\nMigrating database...")
                    try:
                        from flextool.update_flextool.db_migration import migrate_database
                        migrate_database(migrate_db_path, keep_copy=False)
                        self.execution_mgr.append_stdout(job.job_id, "Migration completed.")
                    except Exception as exc:
                        self.execution_mgr.append_stdout(job.job_id, f"Migration failed: {exc}")
                        success = False

                status = "succeeded" if success else f"failed (exit code {proc.returncode})"
                self.execution_mgr.append_stdout(job.job_id, f"\n{source_name}: {status}")
            except Exception as exc:
                self.execution_mgr.append_stdout(job.job_id, f"\nError: {exc}")

            self.execution_mgr.finish_job(job.job_id, success)
            self.post_to_main(self._xlsx_one_source_finished, source_name, success)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

    def _xlsx_one_source_finished(self, source_name: str, success: bool) -> None:
        """Called on main thread when one xlsx source conversion finishes."""
        if success:
            self.execution_mgr._converted_xlsx.add(source_name)
            self._xlsx_converting_sources.discard(source_name)
            self._xlsx_convert_next()
        else:
            self._xlsx_preconversion_done(success=False)

    def _xlsx_preconversion_done(self, success: bool) -> None:
        """Called when all xlsx conversions are done (or one failed)."""
        self._xlsx_converting_sources.clear()
        self._xlsx_conversion_queue.clear()
        self._update_available_scenario_tags()

        scenarios = self._xlsx_pending_scenarios
        self._xlsx_pending_scenarios = []

        if success:
            if scenarios:
                added = self.execution_mgr.add_jobs(scenarios)
                self.execution_mgr.start()
                self._update_execution_menu_style()
                self._open_or_raise_execution_window()
                if added and self.execution_window is not None:
                    self.execution_window.select_job(added[-1].job_id)
        else:
            message_box.tell(
                self, "The conversion failed, so the scenarios were not run",
                "The Excel file could not be converted to a database. The Execution window shows what went wrong.",
                kind="error",
            )

    # ── File conflict resolution helpers ─────────────────────────

    def _ask_file_conflict(self, filepath: Path) -> str:
        """Ask user how to handle an existing file.

        Returns: "overwrite", "rename", or "cancel".
        """
        answer = message_box.ask(
            self, "A file with this name already exists",
            f"'{filepath.name}' is already in {filepath.parent}.",
            f"Replacing deletes that file; keeping renames it to {filepath.stem}.<hash>.backup{filepath.suffix}.",
            buttons=(("Replace it", "overwrite"), ("Keep it as a .backup copy", "rename"), ("Cancel", None)),
            default="rename",
        )
        return answer or "cancel"

    @staticmethod
    def _backup_with_hash(filepath: Path) -> Path:
        """Rename a file to include a content hash and .backup suffix.

        Example: foo.xlsx → foo.a1b2c3d4e5f6.backup.xlsx
        """
        content_hash = hashlib.sha256(filepath.read_bytes()).hexdigest()[:12]
        backup_name = f"{filepath.stem}.{content_hash}.backup{filepath.suffix}"
        backup_path = filepath.parent / backup_name
        filepath.rename(backup_path)
        return backup_path

    def _resolve_file_conflict(self, target_path: Path) -> bool:
        """Check if target exists and resolve the conflict.

        Returns True if resolved (file removed/renamed or didn't exist),
        False if user cancelled.
        """
        if not target_path.exists():
            return True
        action = self._ask_file_conflict(target_path)
        if action == "cancel":
            return False
        if action == "rename":
            self._backup_with_hash(target_path)
        elif action == "overwrite":
            target_path.unlink()
        return True

    def _move_to_converted(self, source_path: Path, converted_dir: Path) -> bool:
        """Move source file to converted/ folder, handling conflicts.

        Returns True if moved successfully, False otherwise.
        """
        converted_dir.mkdir(parents=True, exist_ok=True)
        dest = converted_dir / source_path.name

        if dest.exists():
            action = self._ask_file_conflict(dest)
            if action == "cancel":
                return False
            if action == "rename":
                self._backup_with_hash(dest)
            elif action == "overwrite":
                dest.unlink()

        try:
            shutil.move(str(source_path), str(dest))
            return True
        except OSError as exc:
            message_box.tell(
                self, "The original file was not moved",
                f"The conversion worked, but {source_path.name} could not be moved to the 'converted' folder "
                f"({exc}). Move it there yourself.",
                kind="warning",
            )
            return False

    # ── Delete button handler ───────────────────────────────────────

    @safe_callback
    def _on_delete_source(self) -> None:
        """Delete the selected (highlighted) input source file(s)."""
        if not self.input_source_mgr or not self.current_project:
            return

        selected = self._get_selected_sources()
        if not selected:
            return

        project_path = get_projects_dir() / self.current_project
        names = [name for name, _ in selected]
        external_names = [
            n for n in names if n in self.project_settings.external_refs
        ]
        local_names = [n for n in names if n not in self.project_settings.external_refs]

        # Split confirmation messages: external refs are just unlinked from
        # the project, local files are deleted from disk.
        paragraphs: list[str] = []
        if local_names:
            paragraphs += [
                f"These files are deleted from the input_sources folder of project {self.current_project}:",
                message_box.all_names(local_names),
            ]
        if external_names:
            paragraphs += [
                "These external files are removed from the project; the files themselves stay where they are:",
                message_box.all_names(external_names),
            ]
        if local_names:
            paragraphs.append("Deleting cannot be undone.")
            verb = "Delete"
        else:
            verb = "Remove"     # nothing is deleted: the external files are only unlinked
        if message_box.ask(
            self, f"{verb} this input source?" if len(names) == 1 else f"{verb} these input sources?",
            *paragraphs, buttons=((verb, "delete"), ("Cancel", None)), kind="danger",
        ) != "delete":
            return

        input_dir = project_path / "input_sources"
        for source_name in local_names:
            filepath = input_dir / source_name
            try:
                if filepath.exists():
                    filepath.unlink()
            except OSError as exc:
                message_box.tell(
                    self, "The input source was not deleted", str(exc),
                    "Close any program that uses the file and try again.",
                    kind="error",
                )
            if source_name in self.project_settings.input_source_numbers:
                del self.project_settings.input_source_numbers[source_name]

        for source_name in external_names:
            self.input_source_mgr.remove_external_ref(source_name)
            if source_name in self.project_settings.input_source_numbers:
                del self.project_settings.input_source_numbers[source_name]

        save_project_settings(project_path, self.project_settings)

        # Remove related entries from the execution list
        if self.execution_mgr is not None:
            for source_name in names:
                self.execution_mgr.remove_jobs_for_source(source_name)
            # Refresh the execution window if open
            if self.execution_window is not None and self.execution_window.winfo_exists():
                self.execution_window.schedule_refresh()

        self._refresh_input_sources()

        # Source removal can leave scenarios in settings.yaml whose only
        # backing was the removed source's scenario list. Sweep them now
        # so they don't haunt the UI on the next session.
        if self._prune_dangling_scenario_state():
            self._save_current_settings()
            self._refresh_executed_scenarios()

    # ── Ctrl-A select all ────────────────────────────────────────

    def _on_ctrl_a(self, event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Select all items in the focused Treeview, if any."""
        return self._select_all_in_focused_tree(event)

    def _on_key_a(self, event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Select all items in the focused Treeview on plain 'a' press.

        Only fires when focus is on a Treeview (not text entries).
        """
        widget = event.widget
        # Only handle 'a' when a Treeview has focus (skip entries, text widgets)
        w = widget
        while w is not None:
            if isinstance(w, ttk.Treeview):
                return self._select_all_in_focused_tree(event)
            if isinstance(w, (tk.Entry, ttk.Entry, tk.Text)):
                return None
            w = getattr(w, "master", None)
        return None

    def _on_select_all(self) -> None:
        """Select all items in whichever treeview last had focus."""
        # Try each tree — select all in the one that has focus, or the first non-empty one
        for tree in (self.input_sources_tree, self.available_tree, self.executed_tree):
            if str(tree.focus_get()) == str(tree) or tree.focus_get() is tree:
                children = tree.get_children()
                if children:
                    tree.selection_set(children)
                return
        # Fallback: select all in available_tree
        children = self.available_tree.get_children()
        if children:
            self.available_tree.selection_set(children)

    def _select_all_in_focused_tree(self, event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Select all items in the focused Treeview, if any."""
        widget = event.widget
        # Walk up to find the Treeview that contains the focused widget
        while widget is not None:
            if isinstance(widget, ttk.Treeview):
                children = widget.get_children()
                if children:
                    widget.selection_set(children)
                return "break"
            widget = getattr(widget, "master", None)
        return None

    # ── Space key handlers for checkbox toggling ──────────────────

    def _on_check_selected(self) -> None:
        """Toggle checkboxes for all selected (highlighted) items in available_tree.

        Applies the shared selection-based rule via ``CheckTreeController``:
        all checked -> uncheck all; else -> check all.
        """
        self._available_check_ctrl.toggle_selected()

    def _on_check_executed(self) -> None:
        """Check/uncheck *all* executed scenarios via the shared rule.

        Selects every row first so the controller's selection-aware rule
        applies to the whole list (matching the button label "all").
        """
        children = self.executed_tree.get_children()
        if not children:
            return
        self.executed_tree.selection_set(children)
        self._executed_check_ctrl.toggle_selected()

    def _on_key_e(self, event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Toggle checkboxes on selected executed scenarios on 'e' press."""
        widget = event.widget
        w = widget
        while w is not None:
            if isinstance(w, (tk.Entry, ttk.Entry, tk.Text)):
                return None
            w = getattr(w, "master", None)
        self._on_check_executed()
        return "break"

    def _on_key_v(self, event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Focus the available scenarios tree on 'v' press."""
        w = event.widget
        while w is not None:
            if isinstance(w, (tk.Entry, ttk.Entry, tk.Text)):
                return None
            w = getattr(w, "master", None)
        self._focus_tree(self.available_tree)
        return "break"

    def _on_key_x(self, event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Focus the executed scenarios tree on 'x' press."""
        w = event.widget
        while w is not None:
            if isinstance(w, (tk.Entry, ttk.Entry, tk.Text)):
                return None
            w = getattr(w, "master", None)
        self._focus_tree(self.executed_tree)
        return "break"

    def _on_tree_focus_in(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """When a treeview gets focus, clear selection in the other trees.

        Only clears when another tree had an active selection, so that
        clicking buttons or other non-tree widgets doesn't destroy state.
        """
        focused = event.widget
        if focused not in (self.input_sources_tree, self.available_tree, self.executed_tree):
            return
        for tree in (self.input_sources_tree, self.available_tree, self.executed_tree):
            if tree is not focused and tree.selection():
                tree.selection_remove(*tree.selection())

    def _on_main_focus_in(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Re-draw tree selections when the root window regains focus.

        ttk draws a Treeview's selection with dim colors while the root
        window is deactivated (Alt-Tab away, minimize). When the window
        re-activates, the rows don't automatically repaint until a widget
        is touched — opening the result viewer happens to do so, which is
        why the user reported blue coming back only when opening it.
        Nudging every tree's selection here forces an immediate repaint
        in the focused-style blue.
        """
        # Only respond to the root window's FocusIn, not bubbled events
        # from child widgets (which would cause redundant repaints).
        if event.widget is not self:
            return
        for tree in (self.input_sources_tree, self.available_tree, self.executed_tree):
            sel = tree.selection()
            if sel:
                # selection_set with the existing selection is a no-op
                # semantically but forces ttk to invalidate the row
                # display, which is the repaint we want.
                tree.selection_set(sel)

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
        from flextool.gui.ui_metrics import setup_fonts, get_metrics
        from tkinter import ttk
        body_pt = self.global_settings.font_size_pt or 10
        code_pt = self._resolve_code_pt(body_pt)
        setup_fonts(self, body_pt=body_pt, code_pt=code_pt)
        _m = get_metrics(self)
        ttk.Style().configure("Treeview", rowheight=_m.row_height)
        self._char_width = _m.cw
        self._line_height = _m.lh
        # _bold_font (SunValleyBodyStrongFont) is an sv_ttk pixel font, not
        # reconfigured by setup_fonts — headers track the body via the
        # startup scale_theme_fonts pass, not this slider.

    def _focus_tree(self, tree: ttk.Treeview) -> None:
        """Give keyboard focus to a treeview, ensuring arrow keys work."""
        tree.focus_set()
        children = tree.get_children()
        if not children:
            return
        # Use existing selection, or default to first item
        sel = tree.selection()
        item = sel[0] if sel else children[0]
        tree.selection_set(item)
        tree.focus(item)  # set internal focus item for arrow navigation
        tree.see(item)

    def _on_shift_arrow_up(self, event: tk.Event) -> str:  # type: ignore[type-arg]
        """Extend selection upward with Shift+Up."""
        tree = event.widget
        if not isinstance(tree, ttk.Treeview):
            return "break"
        focused = tree.focus()
        if not focused:
            return "break"
        prev_item = tree.prev(focused)
        if not prev_item:
            return "break"
        tree.selection_add(prev_item)
        tree.focus(prev_item)
        tree.see(prev_item)
        return "break"

    def _on_shift_arrow_down(self, event: tk.Event) -> str:  # type: ignore[type-arg]
        """Extend selection downward with Shift+Down."""
        tree = event.widget
        if not isinstance(tree, ttk.Treeview):
            return "break"
        focused = tree.focus()
        if not focused:
            return "break"
        next_item = tree.next(focused)
        if not next_item:
            return "break"
        tree.selection_add(next_item)
        tree.focus(next_item)
        tree.see(next_item)
        return "break"

    # ── Executed scenarios management ────────────────────────────

    def _refresh_executed_scenarios(self) -> None:
        """Scan for executed scenario results and repopulate the executed_tree.

        Preserves existing checkbox states so that auto-checked scenarios
        (from ``_refresh_and_autocheck_scenario``) are not unchecked.
        """
        # Remember which (source_number, scenario_name) pairs are currently checked
        previously_checked: set[tuple[int, str]] = set()
        for item in self.executed_tree.get_children():
            values = self.executed_tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                try:
                    previously_checked.add((int(values[1]), values[2]))
                except (ValueError, IndexError):
                    pass

        # Clear executed scenarios tree
        for item in self.executed_tree.get_children():
            self.executed_tree.delete(item)

        if not self.exec_scenario_mgr:
            return

        executed = self.exec_scenario_mgr.scan_executed()

        # On first load (no items were in tree), restore from saved settings
        if not previously_checked:
            from flextool.gui.scenario_key import parse_key
            for k in self.project_settings.checked_executed_scenarios:
                previously_checked.add(parse_key(k))

        current_source_numbers = set(
            self.project_settings.input_source_numbers.values()
        )
        self._executed_row_info = {}
        dropped_check = False
        for info in executed:
            key = (info.source_number, info.name)
            check_char = row_check_glyph(info, key in previously_checked)
            if key in previously_checked and not info.checkable:
                # Its latest run stopped succeeding: unchecked, so no checked list holds it.
                dropped_check = True
            view_text = "\u25b6"
            tags = ("orphan",) if info.source_number not in current_source_numbers else ()
            state_tag = row_state_tag(info)
            if state_tag is not None:
                tags = (*tags, state_tag)
            iid = self.executed_tree.insert(
                "",
                "end",
                values=(check_char, info.source_number, info.name, view_text, info.timestamp),
                tags=tags,
            )
            self._executed_row_info[iid] = info
        if dropped_check:
            self._save_checked_executed_scenarios()

        # Apply current sort mode
        if self._executed_sort_mode == "alpha":
            self._sort_tree_items(self.executed_tree, col_index=2, numeric=False)
        elif self._executed_sort_mode == "number":
            self._sort_tree_items(
                self.executed_tree, col_index=1, numeric=True, secondary_col=4,
            )
        else:  # timestamp
            self._sort_tree_items(self.executed_tree, col_index=4, numeric=False)

        self._update_output_status()
        self._rescan_unreadable_rows(executed)

    def _rescan_unreadable_rows(self, executed: list[ExecutedScenarioInfo]) -> None:
        """Scan the executed list again in 1.5 s when a row's run record could not be read (at most 3 times).

        The list is refreshed when a job ends, the moment a record is most often being finished in place; nothing
        else would refresh it, so its row would show "…" until another job ended.  The count starts again once
        every record reads.
        """
        if not any(info.run_state == run_record.UNREADABLE_STATE for info in executed):
            self._unreadable_rescans_left = UNREADABLE_RESCANS
            return
        if self._unreadable_rescan_id is not None or self._unreadable_rescans_left <= 0:
            return
        self._unreadable_rescans_left -= 1

        def rescan() -> None:
            self._unreadable_rescan_id = None
            self._refresh_executed_scenarios()

        self._unreadable_rescan_id = self.after(UNREADABLE_RESCAN_MS, rescan)

    def _on_executed_selection_changed(self, _event: tk.Event) -> None:  # type: ignore[type-arg]
        """Update output status indicators when executed_tree selection changes."""
        self._update_output_status()

    def _repopulate_available_tree(self, select_indices: list[int] | None = None) -> None:
        """Repopulate available_tree from the manager's scenario list and re-select items."""
        if not self.avail_scenario_mgr:
            return

        # Remember which scenario keys had checkboxes checked (by source_num|name)
        checked_keys: set[str] = set()
        children = self.available_tree.get_children()
        for item in children:
            values = self.available_tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                key = f"{values[1]}|{values[2]}"
                checked_keys.add(key)

        # Clear and repopulate
        for item in self.available_tree.get_children():
            self.available_tree.delete(item)

        # Build editing source number set for red background tagging
        editing_source_numbers: set[int] = set()
        for item in self.input_sources_tree.get_children():
            values = self.input_sources_tree.item(item, "values")
            if values and values[3] == STATUS_EDITING:
                try:
                    editing_source_numbers.add(int(values[2]))
                except (ValueError, IndexError):
                    pass
        self.available_tree.tag_configure("editing_source", background="#662222")

        scenarios = self.avail_scenario_mgr.scenarios
        for scenario in scenarios:
            key = f"{scenario.source_number}|{scenario.name}"
            check_char = CHECK_ON if key in checked_keys else CHECK_OFF
            tags: tuple[str, ...] = ()
            if scenario.source_number in editing_source_numbers:
                tags = ("editing_source",)
            self.available_tree.insert(
                "",
                "end",
                values=(check_char, scenario.source_number, scenario.name),
                tags=tags,
            )

        # Apply current sort mode
        if self._available_sort_mode == "alpha":
            self._sort_tree_items(self.available_tree, col_index=2, numeric=False)
        else:
            self._sort_tree_items(self.available_tree, col_index=1, numeric=True)

        # Re-select items at new positions
        if select_indices:
            new_children = self.available_tree.get_children()
            for idx in select_indices:
                if 0 <= idx < len(new_children):
                    self.available_tree.selection_add(new_children[idx])

        self._update_add_to_execution_style()

    def _save_scenario_order(self) -> None:
        """Persist the current scenario order to project settings."""
        if not self.avail_scenario_mgr or not self.current_project:
            return
        self.project_settings.scenario_order = self.avail_scenario_mgr.get_order()
        project_path = get_projects_dir() / self.current_project
        save_project_settings(project_path, self.project_settings)

    # ── Add to execution list handler ────────────────────────────

    def _on_add_selected_to_execution(self) -> None:
        """Add selected (highlighted) scenarios from available_tree to execution."""
        if not self.avail_scenario_mgr or not self.current_project:
            return
        scenario_by_key: dict[str, ScenarioInfo] = {
            f"{s.source_number}|{s.name}": s
            for s in self.avail_scenario_mgr.scenarios
        }
        selected: list[ScenarioInfo] = []
        for item in self.available_tree.selection():
            values = self.available_tree.item(item, "values")
            if values:
                key = f"{values[1]}|{values[2]}"
                if key in scenario_by_key:
                    selected.append(scenario_by_key[key])
        if selected:
            self._add_scenarios_to_execution(selected)

    @safe_callback
    def _on_add_to_execution(self) -> None:
        """Add checked scenarios from available_tree to the execution queue."""
        if not self.avail_scenario_mgr or not self.current_project:
            return
        checked = self.avail_scenario_mgr.get_checked_scenarios(self.available_tree)
        if checked:
            self._add_scenarios_to_execution(checked)

    def _add_scenarios_to_execution(self, scenarios: list[ScenarioInfo]) -> None:
        """Shared logic for adding scenarios to the execution queue."""
        if not self.avail_scenario_mgr or not self.current_project:
            return

        if self._xlsx_converting_sources:
            message_box.tell(
                self, "Wait for the conversion to finish",
                "An Excel conversion is running. Wait for it, or stop it in the Execution window, then add the "
                "scenarios again.",
            )
            return

        checked = scenarios
        if not checked:
            logger.info("No scenarios checked for execution")
            return

        # The engine refuses a database that is not at the current version:
        # migrate (with the usual consent dialogs) before the run starts.
        checked = self._migrate_sources_before_run(checked)
        if not checked:
            return

        # Check if any checked scenarios come from editing sources (Change 5)
        editing_source_numbers: set[int] = set()
        sources_by_name = (
            {s.name: s for s in self.input_source_mgr._sources}
            if self.input_source_mgr else {}
        )
        for item in self.input_sources_tree.get_children():
            values = self.input_sources_tree.item(item, "values")
            if not values:
                continue
            source_name = _source_name_from_iid(item)
            # Existing check: treeview status column shows editing
            if values[3] == STATUS_EDITING:
                try:
                    editing_source_numbers.add(int(values[2]))
                except (ValueError, IndexError):
                    pass
                continue
            # Enhanced check: sqlite sources with a running editor process
            if source_name.lower().endswith(".sqlite") and self.input_source_mgr:
                source = sources_by_name.get(source_name)
                if source is not None:
                    filepath = self.input_source_mgr.resolve_path(source)
                else:
                    filepath = self.input_source_mgr.input_dir / source_name
                if self.db_editor_mgr.has_uncommitted_changes(filepath):
                    try:
                        editing_source_numbers.add(int(values[2]))
                    except (ValueError, IndexError):
                        pass

        editing_scenarios = [
            s for s in checked if s.source_number in editing_source_numbers
        ]
        if editing_scenarios:
            if message_box.ask(
                self, "Run with uncommitted changes?",
                "These scenarios come from input sources that are open in the database editor and may have "
                "changes that are not committed:",
                message_box.name_list([s.name for s in editing_scenarios]),
                "A run uses only committed data.",
                buttons=(("Run anyway", "run"), ("Cancel", None)), kind="danger",
            ) != "run":
                return

        # A scenario name becomes its result folder names and a command argument: one that cannot be a plain
        # folder name does not run (flextool.safe_names).
        from flextool.safe_names import describe_name, output_name_problem
        unsafe = [(s, output_name_problem(s.name)) for s in checked]
        unsafe = [(s, why) for s, why in unsafe if why is not None]
        if unsafe:
            message_box.tell(
                self, "Rename these scenarios",
                "Their names cannot be used as folder names, so they do not run:",
                message_box.name_list([f"{describe_name(s.name)} {why}" for s, why in unsafe]),
                "Rename them in the input data.",
                kind="warning",
            )
            refused = {id(s) for s, _why in unsafe}
            checked = [s for s in checked if id(s) not in refused]
            if not checked:
                return

        # Filter out scenarios already in the execution queue (pending or running)
        self._ensure_execution_mgr()
        assert self.execution_mgr is not None

        already_queued: set[str] = set()
        for job in self.execution_mgr.get_jobs():
            if job.status in (JobStatus.PENDING, JobStatus.RUNNING):
                already_queued.add(job.scenario_name)

        duplicates = [s for s in checked if s.name in already_queued]
        new_scenarios = [s for s in checked if s.name not in already_queued]

        if duplicates and not new_scenarios:
            message_box.tell(
                self, "These scenarios are already running",
                "All selected scenarios are already waiting or running, so none were added:",
                message_box.name_list([s.name for s in duplicates]),
            )
            return

        if duplicates:
            message_box.tell(
                self, "Some scenarios were skipped",
                "These are already waiting or running:",
                message_box.name_list([s.name for s in duplicates]),
                "The others were added.",
            )

        if not new_scenarios:
            return

        self._pending_execution_scenarios = new_scenarios
        names = [s.name for s in new_scenarios]
        logger.info("Scenarios queued for execution: %s", names)

        # Partition into xlsx and sqlite scenarios
        xlsx_scenarios = [s for s in new_scenarios
                          if s.source_name.lower().endswith((".xlsx", ".xls", ".ods"))]
        sqlite_scenarios = [s for s in new_scenarios if s not in xlsx_scenarios]

        # Dispatch sqlite scenarios immediately
        if sqlite_scenarios:
            added = self.execution_mgr.add_jobs(sqlite_scenarios)
            self.execution_mgr.start()
            self._update_execution_menu_style()
            self._open_or_raise_execution_window()
            if added and self.execution_window is not None:
                self.execution_window.select_job(added[-1].job_id)

        # Handle xlsx scenarios through pre-conversion
        if xlsx_scenarios:
            self._start_xlsx_preconversion(xlsx_scenarios)

    def _sqlite_sources_not_current(self, scenarios: list[ScenarioInfo]) -> dict[str, str]:
        """The sqlite input sources of *scenarios* that are not current, each with the reason (read-only probe).

        Not current: a FlexTool data version other than this FlexTool's, an
        older SpineDB schema, or a version that cannot be read.
        """
        from flextool.gui.db_version_check import get_target_flextool_version
        from flextool.update_flextool.frozen import read_db_version_ro, schema_outdated_ro

        if self.input_source_mgr is None:
            return {}
        target = get_target_flextool_version()
        by_name = {s.name: s for s in self.input_source_mgr._sources}
        stale: dict[str, str] = {}
        for name in {s.source_name for s in scenarios}:
            if not name.lower().endswith(".sqlite"):
                continue
            source = by_name.get(name)
            if source is None:
                continue
            path = self.input_source_mgr.resolve_path(source)
            version = read_db_version_ro(path)
            if version is None:
                stale[name] = "could not read the FlexTool version"
            elif version != target:
                stale[name] = f"FlexTool data version {version}, this FlexTool needs {target}"
            elif schema_outdated_ro(path):
                stale[name] = "older SpineDB schema"
        return stale

    def _migrate_sources_before_run(self, scenarios: list[ScenarioInfo]) -> list[ScenarioInfo]:
        """Migrate the sqlite sources of *scenarios* that are not current; returns the scenarios that can run.

        A source changed after the last refresh (a file copied in, an external
        source whose migration was cancelled) is migrated here through the
        refresh, with its consent dialogs.  Scenarios of a source that is still
        not current (declined, frozen, failed, unreadable) are left out with a
        message.
        """
        stale = self._sqlite_sources_not_current(scenarios)
        if not stale:
            return scenarios
        self._refresh_input_sources()
        still = self._sqlite_sources_not_current(scenarios)
        if not still:
            return scenarios
        message_box.tell(
            self, "These scenarios were not run",
            "Their input sources are not up to date and were not upgraded:",
            message_box.name_list([f"{name} ({still[name]})" for name in sorted(still)]),
            "Upgrade them (for a frozen one: upgrade a copy), then run again.",
            kind="warning", docs=_DOCS_MIGRATION,
        )
        return [s for s in scenarios if s.source_name not in still]

    # ── Execution menu handler ───────────────────────────────────

    def _on_plot_menu(self) -> None:
        """Open the PlotDialog to configure plot settings."""
        if not self.current_project:
            message_box.tell(
                self, "Open a project first",
                "Choose a project in the Project list at the top, or create one with Projects….",
            )
            return
        project_path = get_projects_dir() / self.current_project
        PlotDialog(self, project_path, self.project_settings)

    def _on_execution_menu(self) -> None:
        """Open the ExecutionWindow (or raise it if already open)."""
        self._ensure_execution_mgr()
        self._open_or_raise_execution_window()

    def _on_view_results(self) -> None:
        """Open the ResultViewer, or update its scenarios if already open."""
        if not self.current_project:
            message_box.tell(
                self, "Open a project first",
                "Choose a project in the Project list at the top, or create one with Projects….",
            )
            return
        self._open_or_raise_result_viewer()

    def _open_or_raise_result_viewer(self) -> None:
        """Open a new ResultViewer or raise an existing one.

        Phase B contract: pressing the "Update view scenarios" / "Results
        viewer" button is the single source of truth for the viewer
        scenarios set.  We collect whatever is currently checked in the
        executed-scenarios tree, translate it to on-disk subdir names, and
        hand the resulting list to the viewer.  The viewer compares it
        against the scenarios recorded in
        ``output_parquet_comparison/_metadata.json`` and rebuilds the
        combined parquets only when the two sets differ — toggling
        scenarios *inside* the viewer never triggers a rebuild.
        """
        # Sync the persisted checked state with the live tree first so the
        # subdir derivation below sees the latest user edits.
        self._collect_checked_executed_scenarios()
        desired = self._main_window_checked_executed_subdirs()

        if (
            self._result_viewer is not None
            and self._result_viewer.winfo_exists()
        ):
            self._result_viewer._scenario_db_map = self._get_scenario_db_map()
            self._result_viewer.refresh_to_viewer_scenarios(desired)
            self._result_viewer.deiconify()
            self._result_viewer.lift()
            self._result_viewer.focus_force()
            self._update_view_results_btn()
            return

        project_path = get_projects_dir() / self.current_project
        self._result_viewer = ResultViewer(
            master=self,
            project_path=project_path,
            settings=self.project_settings,
            scenario_db_map=self._get_scenario_db_map(),
            desired_viewer_scenarios=desired,
        )
        self._update_view_results_btn()
        # When the viewer closes, revert button text
        self._result_viewer.bind("<Destroy>", lambda e: self._update_view_results_btn())

    def _main_window_checked_executed_subdirs(self) -> list[str]:
        """Return on-disk subdir names for currently-checked executed rows.

        Reads the executed scenarios tree, picks the rows whose check
        glyph is on, resolves each ``(source_number, scenario_name)`` pair
        through :func:`resolve_subdir_for_read`, and returns the list in
        tree order.  Used to derive the *desired viewer scenarios* set
        passed to :class:`ResultViewer` on cold-open or refresh.
        """
        from flextool.gui.scenario_key import resolve_subdir_for_read
        bare_owners = self.project_settings.bare_output_owners
        result: list[str] = []
        for item in self.executed_tree.get_children():
            values = self.executed_tree.item(item, "values")
            if not values or values[0] != CHECK_ON:
                continue
            try:
                src_num = int(values[1])
            except (ValueError, IndexError):
                continue
            scen_name = values[2]
            subdir = resolve_subdir_for_read(bare_owners, src_num, scen_name)
            result.append(subdir)
        return result

    def _update_view_results_btn(self) -> None:
        """Update the Results viewer button text and style based on viewer and scenario state."""
        viewer_open = (
            self._result_viewer is not None
            and self._result_viewer.winfo_exists()
        )
        if viewer_open:
            self.view_results_btn.configure(text="Update view scenarios")
        else:
            self.view_results_btn.configure(text="Results viewer…")

        # Blue accent when there are checked executed scenarios (results to show)
        has_checked = False
        for item in self.executed_tree.get_children():
            values = self.executed_tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                has_checked = True
                break
        if has_checked:
            self.view_results_btn.configure(style="Accent.TButton")
        else:
            self.view_results_btn.configure(style="TButton")

    def _get_scenario_db_map(self) -> dict[str, Path]:
        """Build a mapping of scenario subdirs to database paths.

        Keys are the on-disk subdir form ``<source_number>_<scenario_name>``
        so the map does not alias same-named scenarios from different input
        sources. For each input source:

        - .sqlite files are used directly (possibly outside the project, for
          external references)
        - .xlsx files use the converted .sqlite from intermediate/
        """
        from flextool.gui.scenario_key import resolve_subdir_for_read
        db_map: dict[str, Path] = {}
        if self.input_source_mgr is None:
            return db_map

        project_path = get_projects_dir() / self.current_project
        bare_owners = self.project_settings.bare_output_owners
        for source in self.input_source_mgr._sources:
            if source.file_type == "sqlite":
                db_path = self.input_source_mgr.resolve_path(source)
            else:
                stem = Path(source.name).stem
                db_path = project_path / "intermediate" / f"{stem}.sqlite"

            if db_path.is_file():
                for scenario in source.scenarios:
                    subdir = resolve_subdir_for_read(
                        bare_owners, source.number, scenario
                    )
                    db_map[subdir] = db_path

        return db_map

    # ── Execution helpers ────────────────────────────────────────

    def _ensure_execution_mgr(self) -> None:
        """Create the ExecutionManager if it does not exist yet."""
        if self.execution_mgr is not None:
            return
        if not self.current_project:
            return

        project_path = get_projects_dir() / self.current_project
        self.execution_mgr = ExecutionManager(
            project_path=project_path,
            settings=self.project_settings,
            on_status_change=self._on_job_status_change,
            on_all_finished=self._on_all_jobs_finished,
            global_settings=self.global_settings,
            # The GUI finished a job's run record after the job's status notify (a kill, a failure): show it.
            on_run_record_closed=lambda job: self.post_to_main(self._refresh_executed_scenarios),
        )
        # ExecutionManager seeds max_workers from ProjectSettings (with
        # the legacy GlobalSettings.max_workers as fallback) in its
        # constructor, so no extra apply step is needed here.

    @safe_callback
    def _open_calibrate_dialog(self) -> None:
        """Open (or raise) the non-modal 'Calibrate investments' dialog.

        Operates on the checked available scenarios. The button is gated on
        the checked count by ``_update_add_to_execution_style`` (mirroring the
        Add-to-execution button), so an empty selection cannot reach here; the
        empty guard below is defensive only.
        """
        if not self.avail_scenario_mgr or not self.current_project:
            return

        # Single instance: raise an already-open dialog instead of stacking.
        existing = getattr(self, "_calibrate_dialog", None)
        if existing is not None and existing.winfo_exists():
            existing.deiconify()
            existing.lift()
            existing.focus_force()
            return

        checked = self.avail_scenario_mgr.get_checked_scenarios(self.available_tree)
        if not checked:
            return
        # As a normal run: migrate the sources first, leave out the ones that stay not current.
        checked = self._migrate_sources_before_run(checked)
        if not checked:
            return

        self._ensure_execution_mgr()
        if self.execution_mgr is None:
            return
        mgr = self.execution_mgr
        project_path = get_projects_dir() / self.current_project

        def _is_xlsx(source_name: str) -> bool:
            return source_name.lower().endswith((".xlsx", ".xls", ".ods"))

        def _resolve_db_url(scenario: Any) -> str:
            # Mirrors ExecutionManager.add_jobs: xlsx sources run against the
            # regenerated intermediate sqlite, sqlite sources against the
            # resolved source path (honouring external refs).
            source_path = mgr._resolve_source_path(scenario.source_name)
            if scenario.is_xlsx:
                stem = Path(scenario.source_name).stem
                return sqlite_url_string(
                    project_path / "intermediate" / f"{stem}.sqlite"
                )
            return sqlite_url_string(source_path)

        # The dialog reads only ``name``, ``is_xlsx`` and ``source_number`` (the
        # calibration's check of the bare result folder) off each scenario, and
        # ``resolve_db_url`` reads ``source_name``; wrap each ScenarioInfo so it
        # exposes exactly those.
        scenarios = [
            SimpleNamespace(
                name=info.name,
                is_xlsx=_is_xlsx(info.source_name),
                source_name=info.source_name,
                source_number=info.source_number,
            )
            for info in checked
        ]

        dialog = CalibrateDialog(
            self,
            scenarios=scenarios,
            project_path=project_path,
            settings=self.project_settings,
            execution_mgr=mgr,
            python_exe=sys.executable,
            resolve_db_url=_resolve_db_url,
            save_settings=lambda: save_project_settings(
                project_path, self.project_settings
            ),
            show_execution_window=self._open_or_raise_execution_window,
        )
        # Keep a reference so the Toplevel is not garbage-collected while open,
        # and so a second click raises this instance instead of stacking.
        self._calibrate_dialog = dialog

    def _open_or_raise_execution_window(self) -> None:
        """Open a new ExecutionWindow or raise an existing one."""
        if (
            self.execution_window is not None
            and self.execution_window.winfo_exists()
        ):
            self.execution_window.deiconify()
            self.execution_window.lift()
            self.execution_window.focus_force()
            self._update_execution_menu_style()
            return

        if self.execution_mgr is None:
            return

        self.execution_window = ExecutionWindow(
            self, self.execution_mgr, global_settings=self.global_settings,
        )
        self._update_execution_menu_style()
        # When the window closes, revert button accent
        self.execution_window.bind(
            "<Destroy>", lambda e: self._update_execution_menu_style(),
        )

    def _on_job_status_change(self, job: ExecutionJob) -> None:
        """Callback from ExecutionManager when a job's status changes.

        Invoked from worker threads, so the GUI work is marshalled onto the
        main thread (tkinter — including ``after`` — is not thread-safe).
        """
        self.post_to_main(self._apply_job_status_change, job)

    def _apply_job_status_change(self, job: ExecutionJob) -> None:
        """Apply a job status change; runs on the main thread."""
        if job.status == JobStatus.RUNNING:
            # Once per job, when its engine has written its run record ("running"): the executed list shows
            # the run in progress (and stops offering the folder's earlier results).
            if job.run_record_folder is not None and job.job_id not in self._executed_refreshed_jobs:
                self._executed_refreshed_jobs.add(job.job_id)
                self._refresh_executed_scenarios()
        elif job.status == JobStatus.SUCCESS:
            self._refresh_and_autocheck_scenario(
                job.scenario_name, job.finish_timestamp,
            )
        elif job.status in (JobStatus.FAILED, JobStatus.KILLED):
            self._refresh_executed_scenarios()
            # A scenario that died from a native crash may be an incompatible
            # solver wheel — re-probe and offer the fix. force, because the
            # cached fingerprint may say "passed" if the environment changed.
            # from_crash so that if the solver stack probes clean, we tell the
            # user the crash was elsewhere (env / network drive), not silently.
            if getattr(job, "native_fault", False):
                self.global_settings.polars_check_fingerprint = ""
                self._check_polars_async(force=True, from_crash=True)

        # Update execution menu button highlight (Change 3)
        self._update_execution_menu_style()

        # Notify the execution window (if open)
        if (
            self.execution_window is not None
            and self.execution_window.winfo_exists()
        ):
            self.execution_window.schedule_refresh()

    def _on_all_jobs_finished(self) -> None:
        """Callback when all execution jobs have completed.

        Called from the scheduler thread -- marshal GUI updates to the main
        thread.
        """
        self.post_to_main(self._refresh_executed_scenarios)
        self.post_to_main(self._update_output_status)
        self.post_to_main(self._update_execution_menu_style)

    # ── Delete results handler ───────────────────────────────────

    @safe_callback
    def _on_delete_results(self) -> None:
        """Delete output files for selected (highlighted) scenarios in executed_tree."""
        if not self.exec_scenario_mgr or not self.current_project:
            return

        # Gather (source_number, scenario_name) pairs from the executed tree
        selected_ids: list[tuple[int, str]] = []
        for item in self.executed_tree.selection():
            values = self.executed_tree.item(item, "values")
            if not values:
                continue
            try:
                selected_ids.append((int(values[1]), values[2]))
            except (ValueError, IndexError):
                continue

        if not selected_ids:
            return

        if message_box.ask(
            self, "Delete these results?",
            "All output files of these scenarios are deleted (parquet, plots, Excel, CSV):",
            message_box.all_names([name for _, name in selected_ids]),
            "This cannot be undone.",
            buttons=(("Delete", "delete"), ("Cancel", None)), kind="danger",
        ) != "delete":
            return

        self.exec_scenario_mgr.delete_results(selected_ids)
        # Ownership of bare names may have been released → persist.
        self._save_current_settings()
        # Sweep dangling scenario references from settings.yaml. The
        # delete may have removed the last on-disk backing for scenarios
        # whose source has also already been removed.
        if self._prune_dangling_scenario_state():
            self._save_current_settings()
        self._refresh_executed_scenarios()

    # ── Output status indicator updates ──────────────────────────

    def _update_output_status(self) -> None:
        """Update the output status labels based on checked executed scenarios."""
        if not self.exec_scenario_mgr:
            self._reset_output_status()
            self._update_output_frame_style()
            return

        # Gather checked (source_number, scenario_name) pairs from the executed tree
        checked_ids = self._get_checked_executed_ids()

        if not checked_ids:
            self._reset_output_status()
            self._update_output_frame_style()
            self._update_view_results_btn()
            return

        # Check per-scenario outputs (keyed by compound key)
        from flextool.gui.scenario_key import format_key
        outputs = self.exec_scenario_mgr.check_outputs(checked_ids)
        checked_keys = [format_key(sn, name) for sn, name in checked_ids]

        # Aggregate: all checked scenarios have the output?
        all_have_plots = all(outputs[k]["has_plots"] for k in checked_keys)
        all_have_excel = all(outputs[k]["has_excel"] for k in checked_keys)
        all_have_csvs = all(outputs[k]["has_csvs"] for k in checked_keys)

        # Check comparison outputs (comparison outputs are project-wide, not per-scenario)
        comp = self.exec_scenario_mgr.check_comparison_outputs([n for _, n in checked_ids])

        # For comparison outputs, verify that the currently checked compound
        # keys match the ones used to generate the last comparison.
        checked_set = set(checked_keys)
        comp_plots_match = comp["has_comp_plots"] and (
            checked_set == set(self.project_settings.comp_plots_scenarios)
        )
        comp_excel_match = comp["has_comp_excel"] and (
            checked_set == set(self.project_settings.comp_excel_scenarios)
        )

        status_map = {
            "scen_plots": all_have_plots,
            "scen_excel": all_have_excel,
            "scen_csvs":  all_have_csvs,
            "comp_plots": comp_plots_match,
            # The SpineDB is a project-wide accumulating database (one
            # alternative per executed scenario) with no per-set regen
            # event to match against, so its status is simple existence.
            "comp_spinedb": comp["has_comp_spinedb"],
            "comp_excel": comp_excel_match,
        }

        # Status text on the button doubles as the indicator: \u2713 when the
        # output exists, \u2298 on a recorded failure, blank otherwise. The
        # button itself is clickable to (re-)generate.
        for key, has_output in status_map.items():
            if has_output:
                self._output_spinners[key].configure(text=_GEN_EXISTS)
                if key in self.output_action_btns:
                    self.output_action_btns[key].configure(style="Output.TButton")
            elif key in self._output_action_failed:
                self._output_spinners[key].configure(text=_GEN_FAILED)
                if key in self.output_action_btns:
                    self.output_action_btns[key].configure(style="Output.Grey.TButton")
            else:
                self._output_spinners[key].configure(text=_GEN_PENDING)
                if key in self.output_action_btns:
                    self.output_action_btns[key].configure(style="Output.Grey.TButton")

        self._update_output_frame_style()
        self._update_view_results_btn()

    def _reset_output_status(self) -> None:
        """Reset all output status indicators to the default blank state."""
        for key in self._output_display_names:
            self._output_spinners[key].configure(text=_GEN_PENDING)
            if key in self.output_action_btns:
                self.output_action_btns[key].configure(style="Output.Grey.TButton")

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

        # Input guard for the free-text time-limit field below.  A plain
        # Entry widget — not a Spinbox: it spans too wide a range
        # (1 s … 10^9 s) for spin arrows to be useful.
        def _validate_nonneg_number(proposed: str) -> bool:
            # Allow empty / bare-dot mid-edit; otherwise require a
            # parseable, non-negative number.  Rejects "-" and any
            # negative value as you type, so the field can never hold a
            # negative value.
            if proposed in ("", "."):
                return True
            try:
                return float(proposed) >= 0.0
            except ValueError:
                return False

        _vcmd = (dlg.register(_validate_nonneg_number), "%P")

        # Time limit
        ttk.Label(body, text="Time limit (s):").grid(
            row=row, column=0, sticky="w", padx=(0, 8), pady=4,
        )
        tl_entry = ttk.Entry(
            body, width=14, textvariable=d_stl,
            validate="key", validatecommand=_vcmd,
        )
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
                pass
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
        dlg.update_idletasks()
        # Centre on the main window.
        try:
            px = self.winfo_rootx()
            py = self.winfo_rooty()
            pw = self.winfo_width()
            ph = self.winfo_height()
            dw = dlg.winfo_reqwidth()
            dh = dlg.winfo_reqheight()
            dlg.geometry(f"+{px + (pw - dw) // 2}+{py + (ph - dh) // 2}")
        except tk.TclError:
            pass
        # The grab once the dialog is viewable (a window manager maps it later than update_idletasks returns).
        ModalGrab(dlg, focus=lambda: dlg).start()

    # ── Output generation button handlers ─────────────────────────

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

        # available_keys: (source_number, scenario_name) for every
        # scenario surfaced by any loaded input source.
        available_keys: set[tuple[int, str]] = set()
        if self.input_source_mgr is not None:
            for source in self.input_source_mgr._sources:
                if source.status != "ok":
                    continue
                for scen_name in source.scenarios:
                    available_keys.add((source.number, scen_name))

        # executed_subdirs: direct children of output_parquet/, skipping
        # underscore-prefixed manifest entries.
        executed_subdirs: set[str] = set()
        project_path = get_projects_dir() / self.current_project
        parquet_root = project_paths.parquet_dir(project_path)
        if parquet_root.is_dir():
            for entry in parquet_root.iterdir():
                if entry.is_dir() and not entry.name.startswith("_"):
                    executed_subdirs.add(entry.name)

        return prune_dangling_scenario_state(
            self.project_settings, available_keys, executed_subdirs
        )

    def _get_checked_executed_names(self) -> list[str]:
        """Return scenario names that are checked in the executed_tree."""
        checked: list[str] = []
        for item in self.executed_tree.get_children():
            values = self.executed_tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                checked.append(values[2])  # scenario_name column
        return checked

    def _get_checked_executed_ids(self) -> list[tuple[int, str]]:
        """Return (source_number, scenario_name) pairs for each checked executed row."""
        checked: list[tuple[int, str]] = []
        for item in self.executed_tree.get_children():
            values = self.executed_tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                try:
                    checked.append((int(values[1]), values[2]))
                except (ValueError, IndexError):
                    continue
        return checked

    def _ensure_output_action_mgr(self) -> OutputActionManager | None:
        """Return the OutputActionManager, creating it if needed."""
        if self.output_action_mgr is not None:
            # Ensure execution_mgr reference is up-to-date (it may have
            # been None when the OutputActionManager was first created
            # during project load, before any scenarios were queued).
            if self.output_action_mgr._execution_mgr is None:
                self._ensure_execution_mgr()
                self.output_action_mgr._execution_mgr = self.execution_mgr
            return self.output_action_mgr
        if not self.current_project:
            return None
        project_path = get_projects_dir() / self.current_project
        self._ensure_execution_mgr()
        self.output_action_mgr = OutputActionManager(
            project_path=project_path,
            settings=self.project_settings,
            execution_mgr=self.execution_mgr,
            on_complete=self._on_output_action_complete,
        )
        return self.output_action_mgr

    def _start_output_action(self, key: str) -> list[tuple[int, str]] | None:
        """Common setup for output action buttons.

        Returns the checked (source_number, scenario_name) pairs, or None
        if there are none or the action manager is not available.
        """
        ids = self._get_checked_executed_ids()
        if not ids:
            message_box.tell(
                self, "Select executed scenarios first",
                "Tick scenarios in the Executed scenarios list, then try again.",
            )
            return None
        mgr = self._ensure_output_action_mgr()
        if mgr is None:
            return None
        self._output_action_failed.discard(key)
        self.output_status_labels[key].configure(state="disabled")
        self._start_spinner(key)
        # Show progress in the execution window
        self._open_or_raise_execution_window()
        return ids

    @safe_callback
    def _on_gen_scen_plots(self) -> None:
        """Generate plots for checked executed scenarios."""
        ids = self._start_output_action("scen_plots")
        if ids and self.output_action_mgr:
            self.output_action_mgr.run_scenario_plots(ids)

    @safe_callback
    def _on_gen_scen_excel(self) -> None:
        """Generate Excel files for checked executed scenarios."""
        ids = self._start_output_action("scen_excel")
        if ids and self.output_action_mgr:
            self.output_action_mgr.run_scenario_excel(ids)

    @safe_callback
    def _on_gen_scen_csvs(self) -> None:
        """Generate CSV files for checked executed scenarios."""
        ids = self._start_output_action("scen_csvs")
        if ids and self.output_action_mgr:
            self.output_action_mgr.run_scenario_csvs(ids)

    @safe_callback
    def _on_gen_comp_plots(self) -> None:
        """Generate comparison plots for checked executed scenarios."""
        from flextool.gui.scenario_key import format_key
        ids = self._start_output_action("comp_plots")
        if ids and self.output_action_mgr:
            self.project_settings.comp_plots_scenarios = [
                format_key(sn, name) for sn, name in ids
            ]
            self._save_current_settings()
            self.output_action_mgr.run_comparison_plots(ids)

    @safe_callback
    def _on_gen_comp_excel(self) -> None:
        """Generate comparison Excel for checked executed scenarios."""
        from flextool.gui.scenario_key import format_key
        ids = self._start_output_action("comp_excel")
        if ids and self.output_action_mgr:
            self.project_settings.comp_excel_scenarios = [
                format_key(sn, name) for sn, name in ids
            ]
            self._save_current_settings()
            self.output_action_mgr.run_comparison_excel(ids)

    @safe_callback
    def _on_gen_comp_spinedb(self) -> None:
        """Explain that the SpineDB cannot be regenerated on demand.

        Unlike the other outputs, the SpineDB results database is built by
        the writer from the live solve namespaces (``s`` / ``par``); it is
        skipped on the parquet-replay path the other regen actions use.
        So there is no manual generate — the user enables Auto-gen and
        (re-)runs the scenarios.
        """
        message_box.tell(
            self, "Run the scenarios again to make the results database",
            "The GUI writes results.sqlite while the scenarios run; this button cannot make it from saved "
            "results. Tick its Auto-gen box and run the scenarios again.",
        )

    # ── Spinner animation for output actions ─────────────────────

    def _start_spinner(self, key: str) -> None:
        """Start an animated hourglass spinner next to the output action button."""
        label = self._output_spinners.get(key)
        if label is None:
            return
        self._animate_spinner(key, 0)

    def _stop_spinner(self, key: str) -> None:
        """Stop the animated hourglass spinner."""
        timer_id = self._spinner_timer_ids.pop(key, None)
        if timer_id is not None:
            try:
                self.after_cancel(timer_id)
            except Exception:
                pass
        label = self._output_spinners.get(key)
        if label is not None:
            label.configure(text=_GEN_PENDING)

    def _animate_spinner(self, key: str, frame_idx: int) -> None:
        """Update the spinner label to the next animation frame."""
        label = self._output_spinners.get(key)
        if label is None or not self.winfo_exists():
            return
        char = _SPINNER_FRAMES[frame_idx % len(_SPINNER_FRAMES)]
        label.configure(text=char)
        next_idx = (frame_idx + 1) % len(_SPINNER_FRAMES)
        self._spinner_timer_ids[key] = self.after(
            500, self._animate_spinner, key, next_idx
        )

    def _on_output_action_complete(self, action_name: str, success: bool) -> None:
        """Callback from OutputActionManager when an action finishes.

        Called from a worker thread -- marshal GUI updates to the main thread.
        """
        self.post_to_main(self._handle_output_action_done, action_name, success)

    def _handle_output_action_done(self, action_name: str, success: bool) -> None:
        """Re-enable the action button and refresh output status (runs on main thread)."""
        self._stop_spinner(action_name)
        if not success:
            self._output_action_failed.add(action_name)
        if action_name in self._output_spinners:
            if success:
                self._output_spinners[action_name].configure(text=_GEN_EXISTS)
            else:
                self._output_spinners[action_name].configure(text=_GEN_FAILED)
        if action_name in self.output_status_labels:
            self.output_status_labels[action_name].configure(state="normal")
        self._update_output_status()
        if not success:
            logger.warning("Output action '%s' finished with errors", action_name)

    # ── Show / Open button handlers ───────────────────────────────

    @safe_callback
    def _on_show_scen_plots(self) -> None:
        """Open the output_plots folder."""
        if not self.current_project:
            return
        project_path = get_projects_dir() / self.current_project
        plots_dir = project_paths.plots_dir(project_path)
        if plots_dir.is_dir():
            try:
                open_folder(plots_dir)
            except OSError as exc:
                logger.warning("Could not open plots folder: %s", exc)

    @safe_callback
    def _on_show_scen_excel(self) -> None:
        """Open the output_excel folder."""
        if not self.current_project:
            return
        project_path = get_projects_dir() / self.current_project
        excel_dir = project_paths.excel_dir(project_path)
        if excel_dir.is_dir():
            try:
                open_folder(excel_dir)
            except OSError as exc:
                logger.warning("Could not open Excel folder: %s", exc)

    @safe_callback
    def _on_show_scen_csvs(self) -> None:
        """Open the CSV folder for the checked executed scenarios."""
        if not self.current_project:
            return
        ids = self._get_checked_executed_ids()
        if not ids:
            return
        from flextool.gui.scenario_key import resolve_subdir_for_read
        project_path = get_projects_dir() / self.current_project
        if len(ids) == 1:
            subdir = resolve_subdir_for_read(
                self.project_settings.bare_output_owners, *ids[0]
            )
            csv_dir = project_paths.csv_dir(project_path) / subdir
        else:
            csv_dir = project_paths.csv_dir(project_path)
        if csv_dir.is_dir():
            try:
                open_folder(csv_dir)
            except OSError as exc:
                logger.warning("Could not open CSV folder: %s", exc)

    @safe_callback
    def _on_show_comp_plots(self) -> None:
        """Open the output_plot_comparisons folder."""
        if not self.current_project:
            return
        project_path = get_projects_dir() / self.current_project
        comp_dir = project_paths.plot_comparisons_dir(project_path)
        if comp_dir.is_dir():
            try:
                open_folder(comp_dir)
            except OSError as exc:
                logger.warning("Could not open comparison plots folder: %s", exc)

    @safe_callback
    def _on_show_comp_excel(self) -> None:
        """Open the first .xlsx from output_plot_comparisons/."""
        if not self.current_project:
            return
        mgr = self._ensure_output_action_mgr()
        if mgr is None:
            return
        xlsx = mgr.find_comparison_excel()
        if xlsx is not None:
            try:
                open_file_in_default_app(xlsx)
            except OSError as exc:
                logger.warning("Could not open comparison Excel: %s", exc)

    @safe_callback
    def _on_show_comp_spinedb(self) -> None:
        """Open the project-wide results.sqlite SpineDB.

        Prefer the Spine DB Editor when Spine Toolbox is installed in the
        environment running FlexTool (launched as
        ``python -m spinetoolbox.spine_db_editor.main``). If it is not,
        explain that Spine Toolbox can be added via 'Update FlexTool' and
        offer to open the file with the system's default .sqlite application
        instead.
        """
        if not self.current_project:
            return
        project_path = get_projects_dir() / self.current_project
        results_db = project_paths.results_db(project_path)
        if not results_db.is_file():
            message_box.tell(
                self, "Run the scenarios again to make the results database",
                f"{results_db.name} does not exist yet. Tick its Auto-gen box and run the scenarios again.",
            )
            return

        source_name = results_db.name
        if self.db_editor_mgr.is_editor_running(source_name):
            # Already open in a Spine DB Editor we launched — don't spawn a
            # duplicate window (there is no row button here to flash).
            message_box.tell(
                self, "The results database is already open",
                f"{source_name} is already open in the Spine DB Editor.",
            )
            return
        db_url = sqlite_url_string(results_db)
        proc = self.db_editor_mgr.open_database(db_url, source_name)
        if proc is None:
            # Spine Toolbox not installed here: inform the user, point at
            # 'Update FlexTool', and offer the system default .sqlite app
            # as a fallback. askyesnocancel: Yes=Update, No=default app,
            # Cancel=do nothing.
            choice = self._ask_install_toolbox(
                f"Install Spine Toolbox to open {source_name}",
                f"The Spine DB Editor, which opens {source_name}",
            )
            if choice == "update":
                self._on_update_flextool(preselect_toolbox=True)
            elif choice == "other":
                try:
                    open_file_in_default_app(results_db)
                except OSError as exc:
                    logger.warning("Could not open results SpineDB: %s", exc)
            return
        # The Spine DB editor was launched, but an incomplete Spine
        # Toolbox install can still crash it on startup. Check shortly after
        # launch and explain the failure instead of leaving a silent no-op.
        self.after(2000, self._check_db_editor_launch, proc, source_name)

    # ── View scenario plots (from executed_tree view column) ──────

    def _view_scenario_plots(self, scenario_name: str, source_number: int | None = None) -> None:
        """Open the ResultViewer in single mode focused on *scenario_name*.

        When *source_number* is given, matches on ``(source_number, scenario_name)``
        so same-named scenarios from different sources don't alias.

        If the scenario is already part of the viewer set (its row is
        checked in executed_tree), this is a pure single-view: the
        viewer opens / raises without triggering a comparison rebuild.
        If it isn't checked yet, we auto-check it and go through the
        rebuild path so the new scenario shows up everywhere.
        """
        if not self.current_project:
            return
        target_item: str | None = None
        for item in self.executed_tree.get_children():
            values = self.executed_tree.item(item, "values")
            if not values:
                continue
            if values[2] != scenario_name:
                continue
            if source_number is not None:
                try:
                    if int(values[1]) != source_number:
                        continue
                except (ValueError, IndexError):
                    continue
            target_item = item
            break

        if target_item is not None and not self._executed_row_checkable(target_item):
            self._open_run_log(target_item)
            return
        was_already_checked = (
            target_item is not None
            and self.executed_tree.item(target_item, "values")[0] == CHECK_ON
        )
        if target_item is not None and not was_already_checked:
            self.executed_tree.set(target_item, "check", CHECK_ON)
            self._save_checked_executed_scenarios()

        if was_already_checked:
            self._open_result_viewer_no_rebuild()
        else:
            self._open_or_raise_result_viewer()

        if self._result_viewer is not None and self._result_viewer.winfo_exists():
            self._result_viewer.show_scenario_in_single_mode(scenario_name)

    def _open_result_viewer_no_rebuild(self) -> None:
        """Open or raise the ResultViewer without triggering a rebuild.

        Used by the View action: the user is asking for a single-mode
        view of one scenario, so we mustn't kick off the comparison
        combine just because metadata.json may be out of sync. The
        explicit "Update view scenarios" button is still the way to
        pull main-window check changes into the comparison set.
        """
        if (
            self._result_viewer is not None
            and self._result_viewer.winfo_exists()
        ):
            self._result_viewer.deiconify()
            self._result_viewer.lift()
            self._result_viewer.focus_force()
            self._update_view_results_btn()
            return

        project_path = get_projects_dir() / self.current_project
        self._result_viewer = ResultViewer(
            master=self,
            project_path=project_path,
            settings=self.project_settings,
            scenario_db_map=self._get_scenario_db_map(),
            desired_viewer_scenarios=None,
        )
        self._update_view_results_btn()
        self._result_viewer.bind("<Destroy>", lambda e: self._update_view_results_btn())

    # ── Checkbox state persistence helpers ────────────────────────

    def _collect_checked_input_sources(self) -> None:
        """Read checked source names from the tree into project settings."""
        checked: list[str] = []
        for item in self.input_sources_tree.get_children():
            values = self.input_sources_tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                checked.append(_source_name_from_iid(item))
        self.project_settings.checked_input_sources = checked

    def _save_checked_input_sources(self) -> None:
        """Persist checked input source names to settings."""
        self._collect_checked_input_sources()
        if self.current_project:
            project_path = get_projects_dir() / self.current_project
            save_project_settings(project_path, self.project_settings)

    def _collect_checked_available_scenarios(self) -> None:
        """Read checked available scenario keys from the tree into project settings."""
        checked: list[str] = []
        for item in self.available_tree.get_children():
            values = self.available_tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                key = f"{values[1]}|{values[2]}"
                checked.append(key)
        self.project_settings.checked_available_scenarios = checked

    def _save_checked_available_scenarios(self) -> None:
        """Persist checked available scenario keys to settings."""
        self._collect_checked_available_scenarios()
        if self.current_project:
            project_path = get_projects_dir() / self.current_project
            save_project_settings(project_path, self.project_settings)

    def _collect_checked_executed_scenarios(self) -> None:
        """Read checked executed scenario keys from the tree into project settings."""
        from flextool.gui.scenario_key import format_key
        checked: list[str] = []
        for item in self.executed_tree.get_children():
            values = self.executed_tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                try:
                    src_num = int(values[1])
                except (ValueError, IndexError):
                    continue
                checked.append(format_key(src_num, values[2]))
        self.project_settings.checked_executed_scenarios = checked

    def _save_checked_executed_scenarios(self) -> None:
        """Persist checked executed scenario names to settings."""
        self._collect_checked_executed_scenarios()
        if self.current_project:
            project_path = get_projects_dir() / self.current_project
            save_project_settings(project_path, self.project_settings)
