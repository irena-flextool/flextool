"""Input-source actions: add, refresh (with database migrations), edit and delete.

A mixin of :class:`flextool.gui.main_window.MainWindow`.
"""
from __future__ import annotations

import glob
import threading
from datetime import datetime
from pathlib import Path

from flextool import project_paths
from flextool._child_python import command_line
from flextool.gui.project_utils import get_projects_dir
from flextool.gui.settings_io import save_project_settings
from flextool.gui.db_version_check import check_and_upgrade_database
from flextool.gui.message_sources import UpgradeResult
from flextool.gui.dialogs.migration_consent_dialog import ask_external_migration_consent, ask_frozen_migration_choice
from flextool.gui.dialogs.migration_progress_dialog import MigrationProgressDialog
from flextool.gui.dialogs import message_box
from flextool.gui.error_handling import safe_callback
from flextool.gui.platform_utils import open_file_in_default_app
from flextool.source_kinds import KINDS, only_read_text, suffixes_text, wal_of
from flextool.sqlite_url import sqlite_url_string
from flextool.gui.check_tree import CHECK_OFF, CHECK_ON
from flextool.gui.data_models import InputSourceInfo
from flextool.gui.main_window._helpers import (
    STATUS_EDITING,
    STATUS_EMPTY,
    STATUS_ERR,
    STATUS_FROZEN,
    STATUS_FROZEN_OLD,
    STATUS_OK,
    STATUS_RETIRED,
    _DOCS_MIGRATION,
    _DOCS_TOOLBOX,
    _GHOST_IID_PREFIX,
    _INSTALL_TOOLBOX,
    _is_ghost_iid,
    logger,
)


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


def status_glyph(source: InputSourceInfo) -> str:
    """The status column of a live input-source row, as its latest refresh found it."""
    if source.status == "ok":
        return STATUS_FROZEN if source.frozen_label is not None else STATUS_OK
    if source.status == "frozen_old":
        return STATUS_FROZEN_OLD
    if source.status == "editing":
        return STATUS_EDITING
    if source.status == "empty":
        return STATUS_EMPTY
    return STATUS_ERR


class SourceActionsMixin:
    """The main window's input-source actions."""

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
            old_sources = {s.key for s in self.input_source_mgr._sources}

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
            self._show_job()

    def _autocheck_new_sources(self, old_sources: set[str]) -> None:
        """Check (tick) the input sources whose keys are not in *old_sources* and their available scenarios."""
        # 1. Check the new input sources in the input_sources_tree
        new_source_numbers: set[int] = set()
        for item in self.input_sources_tree.get_children():
            if _is_ghost_iid(item):
                continue  # never tick a retired ghost row
            values = self.input_sources_tree.item(item, "values")
            if values and item not in old_sources:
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

        # 5. Persist the updated check states; the run button counts them
        self._save_checked_available_scenarios()
        self._update_add_to_execution_style()

    def _on_refresh_sources(self) -> None:
        """Refresh input sources by re-scanning the directory; the status line says when ("Refreshed hh:mm:ss")."""
        if not self.input_source_mgr:
            return
        self._refresh_input_sources(trigger="refresh")
        self._show_status(f"Refreshed {datetime.now():%H:%M:%S}")

    def _run_db_migrations_with_ui(self) -> tuple[list[str], list[str]]:
        """Plan, gather consent for, and run pending DB migrations with UI.

        Returns ``(failure lines, copy errors)``: the lines of the "upgrade failed" box (``failure_lines``) and the
        errors of external files that could not be copied into the project.  Each upgraded file gets a
        ``database_upgraded`` event in the message list (the list shows them all in one message); the files that could not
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
            self._show_job(job_id)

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
            except Exception as exc:  # noqa: BLE001 - the job fails and its log says why
                logger.exception("The database migration stopped")
                outcome["failed"] = True
                _emit(f"\nThe migration stopped: {type(exc).__name__}: {exc}")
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
        (the latest migration plan found them; they are left as they are).  The window keeps what it warned about,
        so a project switch does not warn again."""
        from flextool.update_flextool.data_version import newer_version_message
        from flextool.gui.dialogs import message_box

        newer = self.input_source_mgr.newer_to_warn(self._newer_warned)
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

            # Restore checkbox: if we have saved state, only check those in saved list;
            # otherwise default to CHECK_ON (first load / no saved state)
            if has_saved_state:
                check_char = CHECK_ON if source.key in saved_checked else CHECK_OFF
            else:
                check_char = CHECK_ON

            display_name, status_char, tags = self._source_row(source)
            # The row is the source's key (its path): an internal and an external file may share a name.
            self.input_sources_tree.insert(
                "",
                "end",
                iid=source.key,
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

    def _source_row(self, source: InputSourceInfo) -> tuple[str, str, tuple[str, ...]]:
        """The name, the status and the tags of the row of a live source, as it was read last."""
        if source.status in ("error", "old", "newer"):
            tags: tuple[str, ...] = ("error",)
        elif source.status == "frozen_old":
            tags = ("retired",)
        elif source.status == "empty":
            tags = ("empty",)
        elif source.external_rel_path:
            tags = ("external",)
        else:
            tags = ()
        name = source.name + source.version_mark
        if source.external_rel_path:
            name += f"  \u2192  {source.external_rel_path}"
        edited = source.status == "ok" and self._open_in_database_editor(source)
        return name, STATUS_EDITING if edited else status_glyph(source), tags

    def _open_in_database_editor(self, source) -> bool:
        """Whether the sqlite *source* is open in a database editor FlexTool knows of (launched, or found when the
        project opened)."""
        if source.kind.editor != "database editor":
            return False
        return self.db_editor_mgr.is_editor_running(self.input_source_mgr.resolve_path(source))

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

    # ── Edit button handler ─────────────────────────────────────────

    @safe_callback
    def _on_edit_source(self) -> None:
        """Open the selected (highlighted) input source for editing."""
        if not self.input_source_mgr or not self.current_project:
            return

        selected = self._get_selected_sources()
        if len(selected) != 1:
            return

        source, _status = selected[0]
        filepath = self.input_source_mgr.resolve_path(source)
        source_name = source.name

        if not filepath.exists():
            self._tell_file_missing(filepath)
            return

        if source.kind.only_read:
            message_box.tell(self, "This file cannot be edited", only_read_text(filepath))
            return
        editor = source.kind.editor
        if editor == "system":
            if self.input_source_mgr._check_lock(filepath):
                self._flash_input_source_open(source.key)
                return
            try:
                open_file_in_default_app(filepath)
                self.input_source_mgr.mark_as_editing(filepath)
            except OSError as exc:
                self._tell_open_failed(exc)
                return
        elif editor == "database editor":
            if self.db_editor_mgr.is_editor_running(filepath):
                self._flash_input_source_open(source.key)
                return
            if self._pip_runs():
                return
            db_url = sqlite_url_string(filepath)
            proc = self.db_editor_mgr.open_database(db_url, filepath)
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
                    self._on_update_flextool()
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
                2000, self._check_db_editor_launch, proc, source_name, filepath
            )
        else:
            ext = filepath.suffix.lower()
            kind_of_file = f"'{ext}' files" if ext else "files without an extension"
            message_box.tell(
                self, "This file type cannot be edited here",
                f"FlexTool opens {suffixes_text(k for k in KINDS if k.editor)} input sources, not {kind_of_file}.",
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
        from flextool.update_flextool import addons

        todo, command = addons.toolbox_missing()
        # Without a command the add-on cannot be installed here (the bundle): nothing to open Update FlexTool for.
        buttons = _INSTALL_TOOLBOX if command else _INSTALL_TOOLBOX[1:]
        return message_box.ask(
            self, title if command else "Open the database in Spine Toolbox",
            f"{editor}, is part of Spine Toolbox, and Spine Toolbox is not installed in FlexTool's Python "
            "environment.",
            todo, *([command] if command else []),
            buttons=buttons, default=buttons[0][1], docs=_DOCS_TOOLBOX,
        )

    def _check_db_editor_launch(self, proc, source_name: str, db_path: Path) -> None:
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

            job = self.execution_mgr.record_finished_job(
                JobType.DB_EDITOR,
                f"Spine DB Editor: {source_name}",
                f"db_editor:{db_path}",
                [f"The Spine DB Editor exited immediately (code {proc.returncode}) when opening '{source_name}'.\n",
                 *(details or "(no output captured)").splitlines()],
                success=False,
                source_path=db_path,
            )
            self._open_or_raise_execution_window()
            if self.execution_window is not None:
                self.execution_window.select_job(job.job_id)

        from flextool.update_flextool import addons

        if message_box.ask(
            self, "Repair Spine Toolbox to open the database",
            f"The Spine DB Editor did not start, so '{source_name}' did not open. Spine Toolbox is probably "
            "missing or only partly installed; the Execution window shows the error.",
            "In Update FlexTool… remove Spine Toolbox (clear its box, Apply) and then install it again. By hand, this "
            "command brings the packages that are missing:",
            command_line(addons.install_command(addons.addon("toolbox"))),
            buttons=(("Open Update FlexTool", "update"), ("Cancel", None)), docs=_DOCS_TOOLBOX,
        ) == "update":
            self._on_update_flextool()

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
        # By the row's source, never by name: an internal file and an external reference may share a name.
        local = [source for source, _ in selected if not source.external_rel_path]
        external = [source for source, _ in selected if source.external_rel_path]
        local_names = [source.name for source in local]
        external_names = [source.name for source in external]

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
                message_box.all_names([f"{source.name} ({source.external_rel_path})" for source in external]),
            ]
        if local_names:
            paragraphs.append("Deleting cannot be undone.")
            verb = "Delete"
        else:
            verb = "Remove"     # nothing is deleted: the external files are only unlinked
        if message_box.ask(
            self, f"{verb} this input source?" if len(selected) == 1 else f"{verb} these input sources?",
            *paragraphs, buttons=((verb, "delete"), ("Cancel", None)), kind="danger",
        ) != "delete":
            return

        removed_paths = [self.input_source_mgr.resolve_path(source) for source, _ in selected]
        for source in local:
            filepath = self.input_source_mgr.resolve_path(source)
            try:
                if filepath.exists():
                    filepath.unlink()
                if source.kind.only_read:
                    wal_of(filepath).unlink(missing_ok=True)
            except OSError as exc:
                message_box.tell(
                    self, "The input source was not deleted", str(exc),
                    "Close any program that uses the file and try again.",
                    kind="error",
                )

        for source in external:
            self.input_source_mgr.remove_external_ref(source.name)

        save_project_settings(project_path, self.project_settings)

        # Remove related entries from the execution list
        if self.execution_mgr is not None:
            for path in removed_paths:
                self.execution_mgr.remove_jobs_for_source(path)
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
