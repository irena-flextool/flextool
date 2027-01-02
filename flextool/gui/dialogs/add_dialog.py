from __future__ import annotations

import logging
import os
import sys
import threading
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import ttk

from flextool import project_paths, source_files
from flextool._child_python import SAFE_PATH_FLAG
from flextool._resources import package_data_path
from flextool.gui.dialogs import message_box
from flextool.gui.dialogs._modal_base import ModalGrab, retire_on_destroy
from flextool.gui.dialogs.file_picker import FilePickerDialog
from flextool.gui.project_utils import get_projects_dir
from flextool.safe_names import typed_name_problem
from flextool.source_kinds import NODAL, XLSM, XLSX, is_nodal_file, kind_of, kind_of_file, listed_kinds, patterns, source_filetypes, suffixes_text, unsaved_text, wal_of
from flextool.sqlite_url import sqlite_url_string

logger = logging.getLogger(__name__)

# Default name for the alternative created during old FlexTool import
_OLD_FLEX_ALTERNATIVE = "base"

_DOCS_CONVERT_FT2 = "flextool_gui_interface.md#convert-a-flextool-20-model"
_DOCS_SOURCES = "flextool_gui_interface.md#input-sources"
_DOCS_EXCEL = "excel_interface.md"
_DOCS_TROUBLESHOOTING = "install_gui.md#troubleshooting"


def _older_version_text(filename: str, version: int | None, current_version: int) -> str:
    """"'F' is version V; this FlexTool uses version C." (an unknown version: "an older input layout")."""
    old = f"is version {version}" if version is not None else "uses an older input layout"
    return f"'{filename}' {old}; this FlexTool uses version {current_version}."


def _tell_ft2_file(parent: tk.Misc, filename: str) -> None:
    """#65: a FlexTool 2.0 workbook chosen for copy or reference."""
    message_box.tell(
        parent, "Use Convert for FlexTool 2.0 files",
        f"'{filename}' is a FlexTool 2.0 file. Add it with 'Convert from FlexTool 2.0 input file' instead.",
        kind="warning", docs=_DOCS_CONVERT_FT2,
    )


def _tell_old_export(parent: tk.Misc, filename: str) -> None:
    """A workbook of the old-format export chosen for copy or reference: FlexTool cannot read it back."""
    from flextool.process_inputs import old_export_message

    message_box.tell(parent, "FlexTool cannot read this Excel file", old_export_message(filename), kind="warning",
                     docs=_DOCS_SOURCES)


def _tell_unknown_excel(parent: tk.Misc, filename: str) -> None:
    """#66: an Excel file that detect_excel_format cannot place (it does not open, or has no FlexTool version)."""
    message_box.tell(
        parent, "Choose a FlexTool input file",
        f"'{filename}' does not look like a FlexTool input file: it does not open, or it has no FlexTool version "
        "information. Check that you chose the right file.",
        kind="warning", docs=_DOCS_SOURCES,
    )


def _ask_replace(parent: tk.Misc, dest: Path, when: str = "Replacing it deletes the old one.") -> bool:
    """#67: True when the user agrees to replace the file *dest* in input_sources."""
    if dest.is_symlink():
        when = f"It is a link to {os.path.realpath(dest)}, which stays as it is: the new file takes the place of the link."
    return message_box.ask(
        parent, "Replace the existing file?",
        f"'{dest.name}' is already in this project's input sources. {when}",
        buttons=(("Replace", "replace"), ("Cancel", None)), kind="danger",
    ) == "replace"


def added_text(names: list[str], one: str, several: str) -> str:
    """The line that says which files were just added: *one* takes the one name, *several* comes before the list of
    names."""
    return one.format(names[0]) if len(names) == 1 else f"{several} {', '.join(names)}"


def _listed_or_tell(parent: tk.Misc, filename: str) -> bool:
    """True when an input source named *filename* would be listed; otherwise say why it would not (a backup's name,
    ``project_paths.is_backup``, or a test version's mark, ``project_paths.is_test_copy``) and return False."""
    path = Path(filename)
    if project_paths.is_listed(path):
        return True
    if project_paths.is_backup(path):
        why = f"'{filename}' is named as a backup ('.bak' before the extension), and FlexTool does not list backups"
    else:
        why = (f"'{filename}' has the mark of a copy made by a FlexTool test version ('.v<number>test.' in the name), "
               "and FlexTool does not list such files")
    message_box.tell(
        parent, "Choose another file name",
        f"{why} as input sources.",
        "Give the file a name without that mark and add it again.",
        kind="warning",
    )
    return False


def _supported_or_tell(parent: tk.Misc, path: Path) -> bool:
    """True when *path* is of a kind that the project lists (``source_kinds``);
    otherwise say which ones and return False (a ``.xlsm`` that is not a FlexTool 2.x file, say, which would
    otherwise sit in the project unlisted)."""
    if kind_of(path).listed:
        return True
    if is_nodal_file(path):
        message_box.tell(parent, "Give the file another name", f"'{path.name}' is a nodal-db file. In a project its name ends "
                         f"with {NODAL.suffixes[0]}: rename it and add it again.", kind="warning", docs=_DOCS_SOURCES)
        return False
    message_box.tell(
        parent, "FlexTool does not read this file",
        f"'{path.name}' is not a FlexTool input source: FlexTool reads {suffixes_text(listed_kinds())} files.",
        "Save it as a .xlsx workbook and add that.",
        kind="warning", docs=_DOCS_SOURCES,
    )
    return False


def _complete_or_tell(parent: tk.Misc, path: Path) -> bool:
    """True when a copy of *path* has all of it. A nodal-db file that a program is writing has a part of its contents beside it
    (``source_kinds.wal_of``), so it is not copied now; say so and return False."""
    from flextool.gui import input_facts

    if not is_nodal_file(path):
        return True
    wal = wal_of(path)
    if not wal.exists() and not input_facts.locked(path, input_facts.PROBE_WAIT_S):
        return True
    reason = f"{path.name} is open in another program. Close it there."
    if wal.exists():
        reason = unsaved_text(path)
        try:
            input_facts.scenarios(path)
        except Exception as exc:  # noqa: BLE001 - only what the loader says of the second file matters here
            if wal.name in str(exc):  # (changes that do not belong to this file)
                reason = str(exc)
    message_box.tell(parent, "The file cannot be copied now", reason, "Then add it again.", kind="warning")
    return False


def _typed_name_or_tell(parent: tk.Misc, filename: str) -> bool:
    """True when *filename*, typed for a file in the project's input sources, can be one file name there
    (``safe_names.typed_name_problem``: no folder part, ``..``, leading ``.``, nor what Windows refuses);
    otherwise say why and return False."""
    reason = typed_name_problem(filename, "file name")
    if reason is None:
        return True
    message_box.tell(parent, "Choose another file name", reason, kind="warning")
    return False


def _check_new_name(parent: tk.Misc, name: str, dest: Path) -> bool:
    """#72 / #73: True when *name* is given, is a file name (:func:`_typed_name_or_tell`), would be listed and
    *dest* is free."""
    if not name:
        message_box.tell(parent, "Type a file name", "Type a name for the new file, then try again.", kind="warning")
        return False
    # The typed name with the extension (``dest.name`` of ``input_sources/../x.sqlite`` would be ``x.sqlite``).
    if not _typed_name_or_tell(parent, name + dest.suffix) or not _listed_or_tell(parent, dest.name):
        return False
    if os.path.lexists(dest):
        message_box.tell(
            parent, "Choose another file name", f"'{dest.name}' is already in this project's input sources.",
            kind="warning",
        )
        return False
    return True


def _tell_template_missing(parent: tk.Misc, path: Path) -> None:
    """#74 (as #41)."""
    message_box.tell(
        parent, "FlexTool's template file is missing",
        f"FlexTool could not find {path}. The installation may be incomplete: update or reinstall FlexTool.",
        kind="error", docs=_DOCS_TROUBLESHOOTING,
    )


def _tell_create_failed(parent: tk.Misc, exc: Exception) -> None:
    """#75 / #76: the new empty input file was not created (the error is logged with its traceback)."""
    if isinstance(exc, ImportError):
        message_box.tell(
            parent, "A package FlexTool needs is missing", str(exc),
            "The installation may be incomplete: update or reinstall FlexTool.",
            kind="error", docs=_DOCS_TROUBLESHOOTING,
        )
        return
    logger.warning("Could not create the input file: %s", exc, exc_info=True)
    message_box.tell(
        parent, "The file was not created", str(exc), "The full error is in the FlexTool log.", kind="error",
    )


def ask_old_flextool_master(
    parent: tk.Misc, initial_dir: Path, width: int, screen_height: int,
) -> Path | None | bool:
    """Ask for the optional FlexTool 2.0 master workbook of a conversion.

    Returns the chosen path, ``None`` for no sensitivities, or ``False`` when
    the user cancelled (the conversion should not start).
    """
    while True:
        answer = message_box.ask(
            parent, "Import the sensitivities too?",
            "FlexTool 2.0 keeps the sensitivities in the master workbook, the one with the 'Sensitivity "
            "definitions' sheet. FlexTool can import them as alternatives and scenarios; you choose the master "
            "workbook next.",
            buttons=(("Import them", "import"), ("Skip them", "skip"), ("Cancel", None)),
            docs=_DOCS_CONVERT_FT2,
        )
        if answer is None:
            return False
        if answer == "skip":
            return None
        picker = FilePickerDialog(
            parent,
            title="Select FlexTool 2.0 master workbook (with sensitivity definitions)",
            initialdir=str(initial_dir),
            filetypes=[
                ("Old FlexTool Excel", patterns([XLSM, XLSX])),
                ("All files", "*"),
            ],
            multiple=False,
            width=width,
            height=int(screen_height * 0.75),
        )
        if picker.result:
            return Path(picker.result)
        # No file chosen: ask again (Import / Skip / Cancel), so a cancelled
        # picker never aborts the conversion without a word.


def _ask_migration_choice(
    parent: tk.Misc,
    filename: str,
    version: int | None,
    current_version: int,
) -> str:
    """#64: ask how to handle an older Excel file that is being copied into the project.  An ``.ods`` is only
    converted: FlexTool writes no ``.ods``, so it cannot be updated in place.

    Returns:
        ``"sqlite"`` to convert to Spine DB, ``"excel"`` to migrate and
        keep as Excel, or ``"cancel"`` to do nothing (Cancel, Escape and the window button).
    """
    if kind_of(filename).rewritten:
        how = ("Convert it to a database (recommended: the database editor can open it), or update the Excel file. "
               "This changes the copy in the project; the file you chose stays as it is.")
        buttons = (("Convert to database", "sqlite"), ("Update Excel", "excel"), ("Cancel", None))
    else:
        how = ("Convert it to a database: the database editor can open it. This changes the copy in the project; "
               "the file you chose stays as it is.")
        buttons = (("Convert to database", "sqlite"), ("Cancel", None))
    answer = message_box.ask(
        parent, "Upgrade this Excel file",
        _older_version_text(filename, version, current_version),
        how,
        buttons=buttons,
        docs=_DOCS_EXCEL,
    )
    return answer if answer is not None else "cancel"


class AddDialog(tk.Toplevel):
    """Modal dialog for adding input source files to a project.

    After the dialog closes, ``self.result`` is ``True`` if any files were
    added (so the caller knows to refresh the input sources list).
    """

    def __init__(
        self, parent: tk.Misc, project_path: Path,
        execution_mgr=None, input_source_mgr=None,
        convert_callback=None, update_xlsx_callback=None,
    ) -> None:
        super().__init__(parent)
        retire_on_destroy(self)  # its Tk variables, on the Tk thread
        self.title("Add input sources")
        self.result: bool = False
        self.old_convert_started: bool = False  # True if old FlexTool conversion was started
        self.files_to_convert: list[str] = []  # Excel files converted to sqlite (for the "Done" notice)
        self.files_to_update_xlsx: list[str] = []  # Excel files round-tripped in place (for the "Done" notice)
        self._project_path = project_path
        self._input_dir = project_path / "input_sources"
        self._input_dir.mkdir(parents=True, exist_ok=True)
        self._execution_mgr = execution_mgr
        self._input_source_mgr = input_source_mgr
        # Callbacks that start a migration job immediately (streamed to the
        # Execution window) as soon as the user picks how to handle a file,
        # instead of deferring until the dialog is closed.
        self._convert_callback = convert_callback
        self._update_xlsx_callback = update_xlsx_callback

        # Root directories for templates
        self._flextool_root = get_projects_dir().parent

        # ── Modal behaviour ─────────────────────────────────────────
        self.transient(parent)
        self._grab = ModalGrab(self)    # the grab once the dialog is viewable
        self._grab.start()

        # No fixed size — the dialog takes only the space its widgets need.
        # The old fixed cw*77 x lh*45 box left most of it empty and grew huge
        # once cw/lh scaled up under DPI. resizable(False) keeps the fit.
        self.resizable(False, False)

        self._build_widgets()

        # Close via window-manager "X"
        self.protocol("WM_DELETE_WINDOW", self._on_back)

        # Size to natural content and centre on the parent, inside the screen.
        from flextool.gui.ui_metrics import fit_to_screen
        fit_to_screen(self, near=parent)

        # Block until closed
        parent.wait_window(self)

    # ── Widget construction ─────────────────────────────────────────

    def _build_widgets(self) -> None:
        from flextool.gui.ui_metrics import blend_rgb, derived_font, get_metrics, rgb_hex
        lh = get_metrics(self).lh

        # Section titles in bold, one point smaller than the body text.  The dialog is modal, so the UI font size cannot
        # change while it is open and a font made here stays right.
        size = int(tkfont.nametofont("TkDefaultFont", root=self).cget("size"))
        point_px = max(1, round(float(self.tk.call("tk", "scaling"))))     # one point, in pixels
        self._title_font = derived_font(
            self, "TkDefaultFont", weight="bold",
            size=max(size - 1, 6) if size > 0 else min(size + point_px, -6),
        )
        style = ttk.Style()
        style.configure("AddDialog.TLabelframe.Label", font=self._title_font)

        # The separator lines halfway between the theme's background and text colours: ttk.Separator and the
        # LabelFrame borders are barely visible in the dark theme.
        background = self.winfo_rgb(style.lookup("TFrame", "background") or self.cget("background"))
        foreground = self.winfo_rgb(style.lookup("TLabel", "foreground") or "black")
        line_colour = blend_rgb(background, rgb_hex(foreground), 0.5)

        sections = 0

        def section(title: str) -> ttk.LabelFrame:
            """A titled section, the same space around each and a separator line between two."""
            nonlocal sections
            if sections:
                tk.Frame(self, height=2, background=line_colour).pack(fill="x", padx=10, pady=(lh // 2, 0))
            sections += 1
            frame = ttk.LabelFrame(self, text=title, padding=8, style="AddDialog.TLabelframe")
            frame.pack(fill="x", padx=10, pady=(lh // 2, 0))
            return frame

        def copy_section(title: str, button: str, command) -> tk.StringVar:
            """A copy section: a New name field for the copy of one file and the button that chooses the files."""
            frame = section(title)
            row = ttk.Frame(frame)
            row.pack(fill="x", pady=(0, 5))
            ttk.Label(row, text="New name:").pack(side="left")
            name_var = tk.StringVar(value="")
            ttk.Entry(row, textvariable=name_var, width=25).pack(side="left", padx=(5, 5))
            ttk.Label(row, text="(empty keeps the file's name)").pack(side="left")
            ttk.Button(frame, text=button, command=command).pack(fill="x")
            return name_var

        # ── Copy to project section ─────────────────────────────────
        self._copy_name_var = copy_section(
            "Copy existing FlexTool input file to the project", "Choose and copy files...",
            self._on_choose_and_copy,
        )

        # ── Add external reference section ──────────────────────────
        ext_frame = section("Add outside input file to the project (reference only, not copied)")

        choose_ext_btn = ttk.Button(
            ext_frame,
            text="Choose external files...",
            command=self._on_choose_external,
        )
        choose_ext_btn.pack(fill="x")

        # ── Add empty FlexTool input Excel section ──────────────────
        xlsx_frame = section("Add empty FlexTool input Excel")

        xlsx_row = ttk.Frame(xlsx_frame)
        xlsx_row.pack(fill="x")

        ttk.Label(xlsx_row, text="Name:").pack(side="left")
        self._xlsx_name_var = tk.StringVar(value="input")
        xlsx_entry = ttk.Entry(
            xlsx_row, textvariable=self._xlsx_name_var, width=25
        )
        xlsx_entry.pack(side="left", padx=(5, 5))
        ttk.Label(xlsx_row, text=".xlsx").pack(side="left")

        xlsx_add_btn = ttk.Button(
            xlsx_row, text="Add", command=self._on_add_xlsx
        )
        xlsx_add_btn.pack(side="right")

        # ── Add empty FlexTool input database section ───────────────
        sqlite_frame = section("Add empty FlexTool input database")

        sqlite_row = ttk.Frame(sqlite_frame)
        sqlite_row.pack(fill="x")

        ttk.Label(sqlite_row, text="Name:").pack(side="left")
        self._sqlite_name_var = tk.StringVar(value="input")
        sqlite_entry = ttk.Entry(
            sqlite_row, textvariable=self._sqlite_name_var, width=25
        )
        sqlite_entry.pack(side="left", padx=(5, 5))
        ttk.Label(sqlite_row, text=".sqlite").pack(side="left")

        sqlite_add_btn = ttk.Button(
            sqlite_row, text="Add", command=self._on_add_sqlite
        )
        sqlite_add_btn.pack(side="right")

        # ── Convert from old FlexTool section ─────────────────────────
        old_frame = section("Convert from FlexTool 2.0 input file")

        convert_row = ttk.Frame(old_frame)
        convert_row.pack(fill="x")
        convert_btn = ttk.Button(
            convert_row,
            text="Convert input data file (and its sensitivities)...",
            command=self._on_convert_old_flextool,
        )
        convert_btn.pack(side="left")

        # ── Copy from FlexTool's templates ──────────────────────────
        self._template_name_var = copy_section(
            "Copy from FlexTool template", "Choose and copy templates...", self._on_copy_template,
        )

        # ── Close button (very bottom), and the line that says what was just added ─────
        close_frame = ttk.Frame(self)
        close_frame.pack(fill="x", side="bottom", padx=10, pady=(15, 10))

        close_btn = ttk.Button(
            close_frame, text="Close", command=self._on_back
        )
        close_btn.pack(side="right")
        self._status_label = ttk.Label(close_frame, text="", justify="left",
                                       wraplength=get_metrics(self).cw * 60)
        self._status_label.pack(side="left", fill="x", expand=True, padx=(0, 10))

    def _say(self, text: str) -> None:
        """Show *text* (what was just added) on the line at the bottom of the dialog: a confirmation is not a box to
        close."""
        self._status_label.configure(text=text)

    # ── Event handlers ──────────────────────────────────────────────

    def _on_copy_template(self) -> None:
        """Copy files from FlexTool's ``templates`` folder (in the folder FlexTool was started from)."""
        templates = self._flextool_root / "templates"
        if not templates.is_dir():
            _tell_template_missing(self, templates)
            return
        self._choose_and_copy(templates, self._template_name_var)

    def _on_choose_and_copy(self) -> None:
        """Copy files chosen anywhere, starting from the folder FlexTool was started from."""
        initial_dir = self._flextool_root
        if not initial_dir.is_dir():
            initial_dir = Path.home()
        self._choose_and_copy(initial_dir, self._copy_name_var)

    def _choose_and_copy(self, initial_dir: Path, name_var: tk.StringVar) -> None:
        """Open a file chooser at *initial_dir* and copy the chosen files at once; a name in *name_var* names the
        copy of one chosen file."""

        # Determine dialog size from the main window
        try:
            root = self.winfo_toplevel()
            main_window_width = root.winfo_width()
            screen_height = root.winfo_screenheight()
        except Exception:
            main_window_width = 700
            screen_height = 800

        picker = FilePickerDialog(
            self,
            title="Select input source files",
            initialdir=str(initial_dir),
            filetypes=source_filetypes(),
            multiple=True,
            width=main_window_width,
            height=int(screen_height * 0.75),
        )
        filepaths = picker.result
        if not filepaths:
            return
        copy_name = name_var.get().strip()
        if copy_name and len(filepaths) > 1:
            message_box.tell(
                self, "Choose one file",
                f"The name '{copy_name}' is for one file, and {len(filepaths)} files were chosen.",
                "Choose one file, or empty the New name field to copy the files under their own names.",
                kind="warning",
            )
            return

        copied_names = self._copy_files([Path(fp) for fp in filepaths], copy_name)

        # Files undergoing conversion are excluded from the "Done"
        # notification — they will appear after conversion finishes.
        migrating = set(self.files_to_convert) | set(self.files_to_update_xlsx)
        ready_names = [n for n in copied_names if n not in migrating]
        if copied_names:
            # The name was used: the next copy starts with an empty field (an old name would be prepended to).
            name_var.set("")
        if ready_names:
            self._say(added_text(
                ready_names, "'{}' is copied into the project's input sources.",
                "These files are copied into the project's input sources:",
            ))

    def _copy_files(self, filepaths: list[Path], copy_name: str = "") -> list[str]:
        """Check *filepaths* and copy them into the project's input sources, asking before a file there is replaced
        and how to upgrade an older workbook; *copy_name* names the copy of one file.  Returns the names copied (the
        caller tells the user); what was not copied is told here."""
        from flextool.process_inputs import (
            detect_excel_format, ExcelFormat, CURRENT_FLEXTOOL_DB_VERSION,
        )

        errors: list[str] = []
        copied_names: list[str] = []
        for fp in filepaths:
            # Validate Excel files before copying
            needs_migration = False
            migration_choice: str | None = None
            if kind_of_file(fp).workbook:
                info = detect_excel_format(fp)

                if info.format == ExcelFormat.OLD_V2:
                    _tell_ft2_file(self, fp.name)
                    continue

                # Check whether the file needs migration
                needs_migration = (
                    info.format == ExcelFormat.SPECIFICATION
                    or (
                        info.format == ExcelFormat.SELF_DESCRIBING
                        and info.version is not None
                        and info.version < CURRENT_FLEXTOOL_DB_VERSION
                    )
                )

                if info.format == ExcelFormat.UNKNOWN:
                    _tell_unknown_excel(self, fp.name)
                    continue
                if info.format == ExcelFormat.OLD_EXPORT:
                    _tell_old_export(self, fp.name)
                    continue

                # For older files, ask how to handle migration before copying
                if needs_migration:
                    migration_choice = _ask_migration_choice(
                        self,
                        fp.name,
                        info.version,
                        CURRENT_FLEXTOOL_DB_VERSION,
                    )
                    if migration_choice == "cancel":
                        continue

            if not _supported_or_tell(self, fp):
                continue

            # A typed name keeps the file's own extension; a typed copy of that extension is not doubled.
            name = fp.name
            if copy_name:
                stem = copy_name[: -len(fp.suffix)] if copy_name.lower().endswith(fp.suffix.lower()) else copy_name
                name = stem + fp.suffix
                if not _typed_name_or_tell(self, name):
                    continue
            if not _listed_or_tell(self, name):
                continue
            dest = self._input_dir / name
            if os.path.lexists(dest) and not _ask_replace(self, dest):
                continue
            if not _complete_or_tell(self, fp):
                continue
            try:
                source_files.copy_file(fp, dest)
                copied_names.append(name)
            except OSError as exc:
                errors.append(f"{fp.name}: {exc}")
                logger.error("Failed to copy %s: %s", fp, exc)
                continue

            # Start the migration job immediately so the user does not have to
            # close the dialog first; progress streams to the Execution window.
            if migration_choice == "sqlite":
                self.files_to_convert.append(name)
                self._run_migration_callback(self._convert_callback, name)
            elif migration_choice == "excel":
                self.files_to_update_xlsx.append(name)
                self._run_migration_callback(self._update_xlsx_callback, name)

        if errors:
            message_box.tell(
                self, "Some files were not added",
                "FlexTool could not copy these files into the project:", message_box.name_list(errors),
                "Check that they exist and are not open in another program.",
                kind="error",
            )

        # When no migration callbacks are wired (e.g. in tests), the queued
        # files are migrated by the main window's input-source refresh right
        # after this dialog closes instead.

        if copied_names:
            self.result = True
        return copied_names

    def _run_migration_callback(self, callback, name: str) -> None:
        """Invoke a migration-start callback (``_convert_xlsx_to_sqlite`` / ``_update_xlsx_version``).

        It starts a background job and returns promptly.  The message boxes and file pickers it may open take
        the grab over this dialog and give it back when they close (``ModalGrab``'s stack).
        """
        if callback is not None:
            callback(name)

    def _on_choose_external(self) -> None:
        """Register external files as input source references (no copy); a file in FlexTool's ``templates`` folder is
        copied instead, so that editing the source never changes the shipped file."""
        if self._input_source_mgr is None:
            message_box.tell(
                self, "Open a project first",
                "Choose a project in the Project list at the top, or create one with Projects….",
            )
            return

        initial_dir = self._flextool_root
        if not initial_dir.is_dir():
            initial_dir = Path.home()

        try:
            root = self.winfo_toplevel()
            main_window_width = root.winfo_width()
            screen_height = root.winfo_screenheight()
        except Exception:
            main_window_width = 700
            screen_height = 800

        picker = FilePickerDialog(
            self,
            title="Select external input source files",
            initialdir=str(initial_dir),
            filetypes=source_filetypes(),
            multiple=True,
            width=main_window_width,
            height=int(screen_height * 0.75),
        )
        filepaths = picker.result
        if not filepaths:
            return

        from flextool.process_inputs import (
            detect_excel_format, ExcelFormat, CURRENT_FLEXTOOL_DB_VERSION,
        )

        # Resolved paths: a symbolic link, a relative path or another letter case on Windows is the same folder.
        templates_dir = (self._flextool_root / "templates").resolve()
        templates: list[Path] = []
        outside: list[Path] = []
        for fp in map(Path, filepaths):
            (templates if fp.resolve().is_relative_to(templates_dir) else outside).append(fp)

        # The line at the bottom of the dialog says both: the templates copied and the files referenced.
        said: list[str] = []
        copied_names = self._copy_files(templates)
        if copied_names:
            said.append(added_text(
                copied_names,
                "'{}' is copied into the project's input sources, not referenced, so that your edits do not change "
                "FlexTool's own template.",
                "These files are copied into the project's input sources, not referenced, so that your edits do not "
                "change FlexTool's own templates:",
            ))

        errors: list[str] = []
        added_names: list[str] = []
        for fp in outside:
            if kind_of_file(fp).workbook:
                info = detect_excel_format(fp)
                if info.format == ExcelFormat.OLD_V2:
                    _tell_ft2_file(self, fp.name)
                    continue
                if info.format == ExcelFormat.UNKNOWN:
                    _tell_unknown_excel(self, fp.name)
                    continue
                if info.format == ExcelFormat.OLD_EXPORT:
                    _tell_old_export(self, fp.name)
                    continue
                needs_migration = (
                    info.format == ExcelFormat.SPECIFICATION
                    or (
                        info.format == ExcelFormat.SELF_DESCRIBING
                        and info.version is not None
                        and info.version < CURRENT_FLEXTOOL_DB_VERSION
                    )
                )
                # #71: only an external Excel file is never updated; an external .sqlite gets the
                # migration consent dialog at the next refresh.
                if needs_migration and message_box.ask(
                    self, "Add an outdated Excel file?",
                    _older_version_text(fp.name, info.version, CURRENT_FLEXTOOL_DB_VERSION)
                    + " FlexTool does not update an Excel file outside the project, so its scenarios may not run.",
                    "To have it updated, add a copy to the project instead.",
                    buttons=(("Add anyway", "add"), ("Cancel", None)), kind="danger", docs=_DOCS_EXCEL,
                ) != "add":
                    continue

            if not _supported_or_tell(self, fp):
                continue

            try:
                name, _rel = self._input_source_mgr.add_external_ref(fp)
                added_names.append(name)
            except ValueError as exc:
                errors.append(str(exc))
            except Exception as exc:
                errors.append(f"{fp.name}: {exc}")
                logger.error("Failed to add external ref %s: %s", fp, exc)

        if errors:
            message_box.tell(
                self, "Some files were not added",
                "FlexTool could not add these files:", message_box.name_list(errors), kind="error",
            )

        if added_names:
            self.result = True
            said.append(added_text(
                added_names,
                "'{}' is now in the input sources as an external reference; the file stays where it is.",
                "These files are now in the input sources as external references; they stay where they are:",
            ))
        if said:
            self._say("\n".join(said))

    def _on_add_xlsx(self) -> None:
        """Create an empty FlexTool Excel from the JSON master template, with the extensions the user chooses."""
        name = self._xlsx_name_var.get().strip()
        filename = f"{name}.xlsx"
        dest = self._input_dir / filename
        if not _check_new_name(self, name, dest):
            return

        json_template = (
            package_data_path("schemas/spinedb_schema.json")
        )
        if not json_template.exists():
            _tell_template_missing(self, json_template)
            return

        import tempfile

        from flextool.gui.dialogs.extensions_dialog import ask_new_database_extensions

        extensions = ask_new_database_extensions(self, filename)
        if extensions is None:
            return
        tmp_sqlite = None
        try:
            from flextool.update_flextool.initialize_database import (
                initialize_database,
            )
            from flextool.export_to_tabular.export_to_excel import export_to_excel
            from flextool.export_to_tabular.sheet_config import load_settings
            from flextool.gui.dialogs.group_picker import GroupPickerDialog
            from flextool.input_data import load_input

            # Create a temporary sqlite from the JSON template
            with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as tmp:
                tmp_sqlite = Path(tmp.name)
            initialize_database(str(json_template), str(tmp_sqlite), extensions=extensions)

            # Read parameter groups + required list, then ask the user
            db_url = sqlite_url_string(tmp_sqlite)
            source = load_input(db_url, alternatives="all", parameters="names", classes=[]).whole.details
            settings = load_settings()
            groups = [
                {"name": name, **group._asdict()}
                for name, group in source.parameter_groups.items()
            ]
            required = settings.get("required_groups", []) or []

            picker = GroupPickerDialog(self, groups, required)
            if picker.result is None:
                # Cancelled — abort silently, no output created
                return

            include_groups = (
                None if picker.result == "all" else list(picker.result)
            )
            # The GUI's workbooks show each parameter's unit; the full description is in the note on its name.
            export_to_excel(db_url, str(dest), include_groups=include_groups, units_row=True)
        except ImportError as exc:
            _tell_create_failed(self, exc)
            return
        except Exception as exc:
            _tell_create_failed(self, exc)
            if dest.exists():
                dest.unlink(missing_ok=True)
            return
        finally:
            if tmp_sqlite is not None and tmp_sqlite.exists():
                tmp_sqlite.unlink(missing_ok=True)

        self.result = True
        self._say(f"'{filename}' is now in the input sources.")

    def _on_add_sqlite(self) -> None:
        """Create a new Spine database from the master template, with the extensions the user chooses."""
        name = self._sqlite_name_var.get().strip()
        filename = f"{name}.sqlite"
        dest = self._input_dir / filename
        if not _check_new_name(self, name, dest):
            return

        json_template = (
            package_data_path("schemas/spinedb_schema.json")
        )
        if not json_template.exists():
            _tell_template_missing(self, json_template)
            return

        from flextool.gui.dialogs.extensions_dialog import ask_new_database_extensions

        extensions = ask_new_database_extensions(self, filename)
        if extensions is None:
            return
        try:
            from flextool.update_flextool.initialize_database import (
                initialize_database,
            )

            initialize_database(str(json_template), str(dest), extensions=extensions)
        except Exception as exc:  # ImportError included: _tell_create_failed tells it apart
            _tell_create_failed(self, exc)
            return

        self.result = True
        self._say(f"'{filename}' is now in the input sources.")

    def _on_convert_old_flextool(self) -> None:
        """Convert a FlexTool 2.0 input data file (and optionally the
        sensitivities of its master workbook) to a Spine DB.

        The whole import runs in ``cmd_read_old_flextool``: a new database at
        the frozen import schema, the base data, the sensitivities (when a
        master workbook is given), migration to the current version and the
        end report of what could not be translated.  The sensitivities must
        be written before the migration, so the master is asked for here.

        The conversion runs as an auxiliary job in the ExecutionManager.
        The dialog closes immediately and progress is shown in the
        execution window.
        """
        initial_dir = self._flextool_root

        try:
            root = self.winfo_toplevel()
            main_window_width = root.winfo_width()
            screen_height = root.winfo_screenheight()
        except Exception:
            main_window_width = 700
            screen_height = 800

        picker = FilePickerDialog(
            self,
            title="Select FlexTool 2.0 input data file",
            initialdir=str(initial_dir),
            filetypes=[
                ("Old FlexTool Excel", patterns([XLSM, XLSX])),
                ("All files", "*"),
            ],
            multiple=False,
            width=main_window_width,
            height=int(screen_height * 0.75),
        )
        filepath = picker.result
        if not filepath:
            return
        filepath = Path(filepath)

        master_path = ask_old_flextool_master(
            self, filepath.parent, main_window_width, screen_height,
        )
        if master_path is False:
            return

        dest_name = filepath.stem + ".sqlite"
        if not _listed_or_tell(self, dest_name):
            return
        dest = self._input_dir / dest_name

        if os.path.lexists(dest) and not _ask_replace(
            self, dest, "The converted database replaces it when the conversion has succeeded.",
        ):
            return

        # Import into a working file OUTSIDE input_sources/ (the only folder
        # the input-source scan reads) and move it in only when the import,
        # which includes the migration, has succeeded.  A refresh during the
        # import (another job finishing, the Refresh button) can then never
        # find the database at the import version and migrate it under the
        # importer.  Same filesystem (both under the project): the move is
        # an atomic rename, which also replaces an existing destination.
        work_dir = self._project_path / "intermediate"
        work_dir.mkdir(parents=True, exist_ok=True)
        work = work_dir / f"{filepath.stem}.ft2import.sqlite"
        work.unlink(missing_ok=True)  # leftover of a crashed import
        old_sources: set[str] = set()
        if self._input_source_mgr is not None:
            old_sources = {s.key for s in self._input_source_mgr._sources}

        db_url = sqlite_url_string(work)
        cmd = [
            sys.executable, SAFE_PATH_FLAG, "-m",
            "flextool.cli.cmd_read_old_flextool",
            str(filepath),
            db_url,
        ]
        if master_path is not None:
            cmd += ["--master", str(master_path)]

        if self._execution_mgr is not None:
            # Run as auxiliary job — close dialog, show in execution window
            from flextool.gui.execution_manager import JobType

            job = self._execution_mgr.add_auxiliary_job(
                JobType.OLD_CONVERT,
                f"Convert FlexTool 2.0: {filepath.name}",
                f"old_convert:{filepath.name}",
            )
            self._execution_mgr.append_stdout(
                job.job_id, f"Converting '{filepath.name}' \u2192 '{dest_name}'"
            )
            self._execution_mgr.append_stdout(job.job_id, " ".join(cmd))
            self._execution_mgr.append_stdout(job.job_id, "")

            main_window = self.master
            mgr = self._execution_mgr  # capture for threads

            main_window._show_job(job.job_id)

            def _worker() -> None:
                rc = 1
                try:
                    rc = mgr.stream_child(job, cmd, cwd=self._flextool_root)
                    if rc != 0:
                        mgr.append_stdout(
                            job.job_id,
                            f"\nConversion failed (exit code {rc}).",
                        )
                    else:
                        source_files.put_in_place(work, dest)
                        mgr.append_stdout(
                            job.job_id, f"Input source '{dest_name}' is ready.")
                except Exception as exc:
                    rc = 1
                    logger.error("Old FlexTool conversion failed: %s", exc, exc_info=True)
                    mgr.append_stdout(job.job_id, f"\nError: {exc}")
                work.unlink(missing_ok=True)

                mgr.finish_job(job.job_id, rc == 0)
                if rc == 0:
                    def _show_new_source() -> None:
                        # Tick the new source and its scenarios (the dialog
                        # closed before the database existed).
                        main_window._refresh_input_sources()
                        main_window._autocheck_new_sources(old_sources)
                    main_window.post_to_main(_show_new_source)   # a worker thread never touches Tk

            threading.Thread(target=_worker, daemon=True).start()

            self.result = True
            self.old_convert_started = True
        else:
            # Fallback: no execution manager — run synchronously with busy cursor
            self.config(cursor="watch")
            self.update()
            try:
                from flextool.process_inputs.write_old_flextool_to_db import (
                    import_old_flextool_xlsm,
                )

                report = import_old_flextool_xlsm(
                    str(filepath), db_url,
                    alternative_name=_OLD_FLEX_ALTERNATIVE,
                    master=str(master_path) if master_path is not None else None,
                )
                source_files.put_in_place(work, dest)
            except Exception as exc:
                logger.error("Old FlexTool conversion failed: %s", exc, exc_info=True)
                message_box.tell(
                    self, "The conversion did not work", str(exc), "The full error is in the FlexTool log.",
                    kind="error", docs=_DOCS_CONVERT_FT2,
                )
                return
            finally:
                work.unlink(missing_ok=True)
                self.config(cursor="")

            logger.info("%s", report.format())
            self.result = True
            failed = (f" {len(report.failed)} values could not be written."
                      if report.failed else "")
            message_box.tell(
                self, "Converted: check the import report",
                f"'{filepath.name}' is now '{dest_name}' in the input sources. {len(report.unmapped)} FlexTool 2 "
                f"inputs were not carried over or work differently in FlexTool 4.{failed}",
                "The import report in the FlexTool log (flextool_gui.log in the projects folder) says what to do "
                "for each.",
                docs=_DOCS_CONVERT_FT2,
            )

    def _on_back(self) -> None:
        """Close the dialog."""
        self._grab.release()
        self.destroy()
