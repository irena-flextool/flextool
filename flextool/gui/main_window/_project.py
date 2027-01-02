"""Projects: the project dropdown and dialog, switching and resetting, window layout, closing, the lock-file timer.

A mixin of :class:`flextool.gui.main_window.MainWindow`.
"""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import ttk, simpledialog

from flextool.gui.project_utils import get_projects_dir, list_projects, project_name_problem, rename_project
from flextool.gui.settings_io import (
    load_project_settings,
    save_global_settings,
    save_project_settings,
    solver_defaults_notice,
)
from flextool.gui.assistant.strings import PROJECT_STILL_FINISHING as ASSISTANT_STILL_FINISHING
from flextool.gui.dialogs.project_dialog import PROJECT_EDITOR_OPEN, PROJECT_JOBS_RUNNING
from flextool.gui.input_sources import InputSourceManager
from flextool.gui.scenario_lists import AvailableScenarioManager, ExecutedScenarioManager
from flextool.gui.execution_manager import KILL_REASON_PROJECT_DELETED, KILL_REASON_PROJECT_SWITCHED
from flextool.gui.dialogs import message_box
from flextool.gui.main_window._source_actions import status_glyph
from flextool.gui.main_window._helpers import (
    LOCK_CHECK_MS,
    STATUS_EDITING,
    _DOCS_EXECUTION,
    _STOP_AND_CLOSE,
    _STOP_AND_SWITCH,
    logger,
)


def _closing_note(window: tk.Tk, text: str) -> tk.Toplevel | None:
    """Hide *window* (the main window) and show a small note saying what closing waits for (``None`` if Tk
    refuses)."""
    try:
        window.withdraw()
        note = tk.Toplevel(window)
        note.title("FlexTool")
        note.protocol("WM_DELETE_WINDOW", lambda: None)  # closing is already under way
        ttk.Label(note, text=text, padding=16).pack()
        note.update()
        return note
    except tk.TclError:
        return None


class ProjectMixin:
    """The main window's project handling, window layout and close."""

    # ── Project combo events ─────────────────────────────────────────

    def _refresh_project_combo(self) -> None:
        """Repopulate the project dropdown with current project list."""
        projects = list_projects()
        self.project_combo["values"] = projects
        if self.current_project and self.current_project in projects:
            self.project_combo.set(self.current_project)
        elif not self.current_project:
            self.project_combo.set("")

    def _place_project_combo(self) -> None:
        """Start the project drop-down after the "Project:" label's text (they share column 0); again after a font
        size change, which makes the label wider."""
        self.project_combo.grid_configure(padx=(max(60, self._project_label.winfo_reqwidth() + 5), 5))

    def _fit_project_combo_height(self) -> None:
        """The project dropdown's ``postcommand``: as many rows as fit on the monitor (``fit_combobox_height``)."""
        from flextool.gui.ui_metrics import fit_combobox_height
        fit_combobox_height(self.project_combo)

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

        if self._project_jobs_running(self.current_project):
            message_box.tell(self, "Wait for the runs to finish", PROJECT_JOBS_RUNNING)
            return
        if self._project_editor_open(self.current_project):
            message_box.tell(self, "Close the database editor first", PROJECT_EDITOR_OPEN)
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
        reason = project_name_problem(new_name)
        if reason is not None:
            message_box.tell(self, "Choose another project name", reason, kind="warning")
            return

        # The AI assistant's chat window closes first and its workers get a
        # moment to finish; one still running a tool call refuses the rename.
        if not self._before_project_change(self.current_project):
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

        self._project_renamed(self.current_project, new_name)
        # Update global settings if the renamed project was the recent one
        if self.global_settings.recent_project == self.current_project:
            self.global_settings.recent_project = new_name
            save_global_settings(get_projects_dir(), self.global_settings)

        self._switch_project(new_name)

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
            before_project_change=self._before_project_change,
            jobs_running=self._project_jobs_running,
            editor_open=self._project_editor_open,
            on_renamed=self._project_renamed,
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

    def _before_project_change(self, name: str) -> bool:
        """Project *name* is about to be renamed or deleted: the AI assistant is asked (``False`` refuses the
        change); when allowed and *name* is the open project, its result viewer and Calibrate dialog close (saving
        into the folder while it is still there)."""
        if not self._assistant.before_project_change(name):
            return False
        if name == self.current_project:
            self._close_result_viewer()
            self._close_calibrate_dialog()
        return True

    def _close_result_viewer(self) -> None:
        """Close the result viewer through its close path (settings saved while the project folder exists, its
        Tcl hooks released)."""
        viewer, self._result_viewer = self._result_viewer, None
        if viewer is not None and viewer.winfo_exists():
            viewer.close()

    def _close_calibrate_dialog(self) -> None:
        """Close the Calibrate dialog of the open project: it would launch jobs into that project.  Its settings are
        flushed while the project folder exists."""
        dialog, self._calibrate_dialog = self._calibrate_dialog, None
        if dialog is None or not dialog.winfo_exists():
            return
        if self.current_project and (get_projects_dir() / self.current_project).is_dir():
            dialog._on_close()
        else:
            dialog.destroy()

    def _retire_execution_mgr(self, reason: str) -> None:
        """Stop the open project's jobs and drop its execution manager and output-action manager (the manager's
        watchdog stops; nothing keeps the old manager once its workers end)."""
        mgr, self.execution_mgr = self.execution_mgr, None
        self._forget_output_actions()
        if mgr is not None:
            try:
                mgr.retire(reason)
            except Exception:
                logger.warning("Failed to stop the execution jobs of the project", exc_info=True)

    def _clear_xlsx_preconversion(self) -> None:
        """Forget a running Excel pre-conversion (its worker belongs to the manager being dropped)."""
        self._xlsx_converting_sources.clear()
        self._xlsx_conversion_queue.clear()
        self._xlsx_pending_scenarios.clear()

    def _project_editor_open(self, name: str) -> bool:
        """Whether a database in project *name*'s folder is open in the database editor (a session this window
        launched or found): a rename would leave that editor on a path that is gone."""
        return bool(self.db_editor_mgr.running_under(get_projects_dir() / name))

    def _project_renamed(self, old: str, new: str) -> None:
        """Project *old* is now *new*: the databases of its folder already warned about as newer than this
        FlexTool stay warned under their new paths (one warning per database in a session)."""
        projects = get_projects_dir().resolve()
        old_root, new_root = projects / old, projects / new
        moved = {(path, version) for path, version in self._newer_warned if path.is_relative_to(old_root)}
        self._newer_warned -= moved
        self._newer_warned |= {(new_root / path.relative_to(old_root), version) for path, version in moved}

    def _project_jobs_running(self, name: str) -> bool:
        """Whether project *name* has running or pending execution jobs (only the open project can)."""
        return (name == self.current_project and self.execution_mgr is not None
                and self.execution_mgr.has_pending_or_running())

    def _reset_to_no_project(self) -> None:
        """Tear down per-project state after the open project is deleted."""
        # Close child windows tied to the deleted project.
        self._assistant.close_for_project()
        self._retire_execution_mgr(KILL_REASON_PROJECT_DELETED)
        self._clear_xlsx_preconversion()
        if self.execution_window is not None and self.execution_window.winfo_exists():
            self.execution_window.destroy()
        self.execution_window = None
        self._close_result_viewer()
        self._close_calibrate_dialog()

        # Nothing of the deleted project stays in the window: its lists, managers, lock check and message list.
        if self._lock_check_timer_id is not None:
            try:
                self.after_cancel(self._lock_check_timer_id)
            except tk.TclError:
                pass
            self._lock_check_timer_id = None
        self._clear_all_lists()
        self._show_project_lists(False)
        self.input_source_mgr = None
        self.avail_scenario_mgr = None
        self.exec_scenario_mgr = None
        if getattr(self, "_messages", None) is not None:
            self._messages.close_project()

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

        # The AI assistant window and the result viewer write their sizes at close, so they close before the saved
        # sizes are cleared.
        self._assistant.close_window()
        self._close_result_viewer()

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
        self.global_settings.assistant_window_geometry = {}
        try:
            save_global_settings(get_projects_dir(), self.global_settings)
        except Exception:
            logger.warning(
                "Failed to save global settings after layout reset",
                exc_info=True,
            )

        # Close any open child windows so defaults take effect next open
        if self.execution_window is not None and self.execution_window.winfo_exists():
            self.execution_window.destroy()
        self.execution_window = None

        message_box.tell(self, "Window layout reset", "The windows open at their default size next time.")

    # ── Project switching ────────────────────────────────────────────

    def _switch_project(self, name: str) -> None:
        """Switch to the project with the given *name*."""
        # Close execution window and manager from the previous project
        if self.execution_mgr is not None and self.execution_mgr.has_pending_or_running():
            result = message_box.ask(
                self, "Stop the running jobs?",
                "Jobs of this project are still running or waiting. Switching project stops all of them.",
                *self._pip_stop_warning(),
                buttons=_STOP_AND_SWITCH, kind="danger", docs=_DOCS_EXECUTION,
            )
            if result is None:
                # Reset the combo back – it already shows the new name
                self.project_combo.set(self.current_project or "")
                return

        # The previous project's jobs stop and its manager goes; an Excel pre-conversion it ran is forgotten.
        self._retire_execution_mgr(KILL_REASON_PROJECT_SWITCHED)
        self._clear_xlsx_preconversion()
        # The AI assistant's chat window belongs to the previous project.
        self._assistant.close_for_project()
        if self.execution_window is not None and self.execution_window.winfo_exists():
            self.execution_window.destroy()
        self.execution_window = None
        self._close_result_viewer()
        self._close_calibrate_dialog()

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
        from flextool._solver_config_source import note_project_set_up_here
        # Item 240 B3: a project whose solver_config/ holds nothing but FlexTool's defaults, with no received file
        # waiting for review, is noted as set up here, so option files put there later are trusted.
        note_project_set_up_here(project_path)
        solver_defaults_reset = False

        def _on_solver_defaults_reset() -> None:
            nonlocal solver_defaults_reset
            solver_defaults_reset = True

        unreadable: dict[str, str | None] = {}

        def _on_unreadable(reason: str, kept_copy: Path | None) -> None:
            # Logged by the loader; listed as a message below (the project's message list does not exist yet).
            from flextool.project_paths import settings_file

            unreadable.update(file=settings_file(project_path).name, reason=reason,
                              kept_copy=kept_copy.name if kept_copy is not None else None)

        self.project_settings = load_project_settings(
            project_path, on_solver_defaults_reset=_on_solver_defaults_reset, on_unreadable=_on_unreadable,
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
        self.output_action_mgr = self._new_output_action_mgr()

        # Sync auto-generate checkboxes with loaded settings
        self._load_auto_gen_vars()

        # A new message list for this project (nothing seen yet).
        if getattr(self, "_messages", None) is not None:
            from flextool.gui.message_sources import project_sources

            self._messages.open_project(name, sources=project_sources(self, project_path, name),
                                        folder=project_path)
            if (solver_defaults_reset or unreadable) and self._messages.center is not None:
                from datetime import datetime

                from flextool.gui.messages import project_key

                now = datetime.now().isoformat(timespec="seconds")
                if solver_defaults_reset:
                    self._messages.center.post_event(
                        "solver_defaults_updated", project_key(project_path), f"Project {name}", run=now,
                    )
                if unreadable:
                    self._messages.center.post_event(
                        "settings_unreadable", project_key(project_path), f"Project {name}", run=now,
                        facts=unreadable,
                    )

        self._clear_all_lists()
        self._show_project_lists(True)
        # Editors left open over a FlexTool restart (or started by the user) count as open ones.
        self.db_editor_mgr.redetect(self._project_databases())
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

    def _show_project_lists(self, shown: bool) -> None:
        """Show the input-source and scenario lists (*shown*: a project is open), or cover each with a placeholder
        that says to open a project; Add and Refresh work only with a project."""
        covers = getattr(self, "_list_covers", None)
        if covers is None:
            covers = []
            for i, frame in enumerate(self._list_frames):
                text = ("No project is open. Choose one in the Project list at the top, or create one with "
                        "Projects\u2026") if i == 0 else ""
                covers.append(ttk.Label(frame, text=text, anchor="nw", justify="left",
                                        wraplength=self._char_width * 30,
                                        padding=(self._char_width, self._line_height // 2)))
            self._list_covers = covers
        for cover in covers:
            if shown:
                cover.place_forget()
            else:
                cover.place(relx=0, rely=0, relwidth=1, relheight=1)
                cover.lift()
        state = ["!disabled"] if shown else ["disabled"]
        self.add_source_btn.state(state)
        self.refresh_btn.state(state)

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
        note = _closing_note(self, "Stopping the runs and finishing their run records\u2026")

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

    def _wait_for_runtime_files(self) -> None:
        """Let a start-up seeding still running (``_start_runtime_files``) finish before the process ends: a
        database cut off half-written would stay broken (every later start finds it and keeps it)."""
        done = self._runtime_files_done
        if done.is_set():
            return
        note = _closing_note(self, "Finishing the set-up of FlexTool's files in this folder\u2026")
        while not done.wait(0.1):
            if note is not None:
                try:
                    note.update()
                except tk.TclError:
                    pass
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
                *self._pip_stop_warning(),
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
        self._clear_xlsx_preconversion()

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
            self._close_result_viewer()
        except Exception:
            logger.exception("Error closing the result viewer")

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
                        + self._keys_not_listed_now(self.project_settings.scenario_order)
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
            save_global_settings(get_projects_dir(), self.global_settings)
        except Exception:
            logger.exception("Error saving main-window geometry during close")

        self._wait_for_runtime_files()
        try:
            self.destroy()
        except Exception:
            pass

    # ── Periodic lock file checking ───────────────────────────────────

    def _project_databases(self) -> list[Path]:
        """The sqlite input sources of the open project (as :meth:`InputSourceManager.resolve_path` gives them)."""
        mgr = self.input_source_mgr
        if mgr is None:
            return []
        return [mgr.resolve_path(source) for source in mgr.scan_input_sources()
                if source.kind.editor == "database editor"]

    def _start_lock_check_timer(self) -> None:
        """Start (or restart) the periodic lock file check timer."""
        if self._lock_check_timer_id is not None:
            self.after_cancel(self._lock_check_timer_id)
        self._lock_check_timer_id = self.after(LOCK_CHECK_MS, self._check_lock_files)

    def _check_lock_files(self) -> None:
        """Periodically check lock file status for existing input sources.

        Updates the status indicator column in the input sources Treeview
        without doing a full directory re-scan.  A source that the latest refresh could not read, because another
        program had it open or locked, is read here as soon as its file is free: until then it stays ▶.
        """
        if self.input_source_mgr is None:
            self._lock_check_timer_id = None
            return

        changed = False
        read = False

        for item in self.input_sources_tree.get_children():
            values = self.input_sources_tree.item(item, "values")
            source = self._source_for_iid(item)
            if not values or source is None:
                continue
            old_status_char = values[3]
            filepath = self.input_source_mgr.resolve_path(source)

            if not filepath.exists():
                continue

            # A lock file, or a workbook being pre-converted
            is_locked = self.input_source_mgr._check_lock(filepath) or filepath in self._xlsx_converting_sources
            if source.status == "editing":
                if is_locked or not self.input_source_mgr.read_again(source):
                    is_locked = True  # still not known
                else:
                    name, old_status_char, tags = self._source_row(source)
                    self.input_sources_tree.item(
                        item, values=(values[0], name, values[2], old_status_char), tags=tags)
                    read = True
            # (sqlite) a database editor FlexTool knows of
            is_locked = is_locked or self._open_in_database_editor(source)
            if is_locked and old_status_char != STATUS_EDITING:
                self.input_sources_tree.set(item, "status", STATUS_EDITING)
                changed = True
            elif not is_locked and old_status_char == STATUS_EDITING:
                # Lock released: the status as it was read last
                self.input_sources_tree.set(item, "status", status_glyph(source))
                changed = True

        if read:
            self._update_available_scenarios()
            self._update_input_button_states()
            self._messages_recompute()
        elif changed:
            self._update_input_button_states()
            # Update editing source background in available scenarios
            self._update_available_scenario_tags()

        # Re-schedule
        self._lock_check_timer_id = self.after(LOCK_CHECK_MS, self._check_lock_files)

    # ── Button enable/disable during operations ───────────────────────

